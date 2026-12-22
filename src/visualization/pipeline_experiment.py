"""Full-pipeline experiment on the held-out test subjects.

Compares, on the same probes and with Person 4's verification protocol
(subject split seed 42, one clean genuine reference and one impostor finger
per probe, impostor seed 123):

  A          damaged probe, no processing
  B          fixed pipeline (3x3 median + CLAHE) inside the damage mask
  C-oracle   AdaptiveRestorer with the dataset's true damage labels
  C-model    AdaptiveRestorer with the classifier's predicted labels

C-model keeps the dataset's damage and exclusion masks, so the difference
from C-oracle isolates the effect of wrong labels. The app's own rule for an
unlocalized prediction (scratch/partial missing excludes the whole image) is
reported separately as ``unlocalized_full_exclusion``.

For every method: PSNR/SSIM against the clean source inside the damage mask,
matching coverage, and genuine/impostor scores with the classical and the
logistic matcher. Verification metrics use only pairs scored by every method.

Run from the repository root (needs requirements-training.txt for the classifier)::

    python -m src.visualization.pipeline_experiment \\
        --manifest data/prepared/manifest.csv \\
        --classifier path/to/damage_classifier.pt \\
        --matcher models/logistic.json --out results/pipeline

Without ``--classifier`` the C-model rows are left out. Outputs are local
(``results/`` is git-ignored).
"""
from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from src.classification import read_manifest, split_by_subject
from src.common.contracts import (DamageType, RestorationRequest,
                                  RestorationResult, Severity)
from src.features import FingerprintFeatureExtractor
from src.matching import ClassicalMatcher, evaluate_matches
from src.matching.final_evaluation import CLASSICAL_THRESHOLD
from src.matching.ml_matcher import MLMatcher
from src.matching.protocol import reference_pairs, verified_records
from src.quality import metrics
from src.restoration.adaptive_restorer import AdaptiveRestorer
from src.visualization.experiments import (DAMAGE_ORDER, SEVERITY_ORDER, _safe,
                                           method_a, method_b, write_csv)

METHODS = ("A", "B", "C-oracle", "C-model")
_RESTORER = AdaptiveRestorer()
Classifier = Callable[[np.ndarray], tuple[DamageType, Severity]]


def load_classifier(weights: Path) -> Classifier:
    """Wrap Person 2's TorchDamageClassifier as image -> (type, severity)."""
    from src.classification.inference import TorchDamageClassifier

    model = TorchDamageClassifier(Path(weights), image_size=128, device="cpu")

    def predict(image: np.ndarray) -> tuple[DamageType, Severity]:
        p = model.predict(image)
        return p.damage_type, p.severity

    return predict


def relabel(request: RestorationRequest, damage_type: DamageType,
            severity: Severity) -> RestorationRequest:
    """Same image and masks, other labels (a clean label drops the damage mask)."""
    damage = None if damage_type == DamageType.CLEAN else request.damage_mask
    return RestorationRequest(request.image, damage_type, severity, damage,
                              request.exclusion_mask)


def run_methods(request: RestorationRequest,
                predicted: tuple[DamageType, Severity] | None) -> dict[str, RestorationResult]:
    out = {"A": method_a(request), "B": method_b(request),
           "C-oracle": _RESTORER.restore(request)}
    if predicted is not None:
        out["C-model"] = _RESTORER.restore(relabel(request, *predicted))
    return out


def fidelity(clean: np.ndarray, results: dict[str, RestorationResult],
             damage: np.ndarray | None) -> dict[str, tuple[float, float]]:
    """PSNR/SSIM inside the damage mask, on a region shared by all methods."""
    if damage is None:
        return {m: (math.nan, math.nan) for m in results}
    excluded = np.logical_or.reduce([r.exclusion_mask for r in results.values()])
    region = damage & ~excluded
    if not region.any():
        return {m: (math.nan, math.nan) for m in results}
    return {m: (_safe(metrics.psnr, clean, r.restored, region),
                _safe(metrics.ssim, clean, r.restored, region))
            for m, r in results.items()}


def collect(manifest: Path, classifier: Classifier | None = None,
            progress: bool = False) -> tuple[list[dict], dict[str, list]]:
    """Per-probe rows and per-method protocol samples for the test subjects."""
    records = read_manifest(Path(manifest))
    _, _, test = split_by_subject(records)
    test_paths = {r.path for r in test}
    extractor = FingerprintFeatureExtractor()
    samples: dict[str, list] = defaultdict(list)
    rows: list[dict] = []
    clean_images: dict[tuple, np.ndarray] = {}
    entries = [e for e in verified_records(records) if e[0].path in test_paths]
    for i, (record, finger, request) in enumerate(entries, 1):
        identity = (record.subject_id, finger)
        if record.damage_type == DamageType.CLEAN:
            clean_images[identity] = request.image
            feats = extractor.extract(_RESTORER.restore(request)).before.extraction
            for m in METHODS:
                samples[m].append((identity, record.damage_type, feats, feats))
            continue
        predicted = classifier(request.image) if classifier else None
        results = run_methods(request, predicted)
        fid = fidelity(clean_images[identity], results, request.damage_mask)
        for m, res in results.items():
            pair = extractor.extract(res)
            samples[m].append((identity, record.damage_type, pair.before.extraction,
                               pair.after.extraction))
            unsafe = predicted is not None and predicted[0] in (
                DamageType.SCRATCH, DamageType.PARTIAL_MISSING)
            rows.append({
                "image_id": record.path.stem, "subject_id": record.subject_id,
                "damage_type": record.damage_type.value, "severity": record.severity.value,
                "method": m,
                "label_type": (predicted[0] if m == "C-model" else record.damage_type).value,
                "label_severity": (predicted[1] if m == "C-model" else record.severity).value,
                "label_correct": (predicted is not None and predicted[0] == record.damage_type)
                if m == "C-model" else True,
                "unlocalized_full_exclusion": unsafe if m == "C-model" else False,
                "psnr": fid[m][0], "ssim": fid[m][1],
                "coverage": float((~res.exclusion_mask).mean()),
            })
        if progress and i % 100 == 0:
            print(f"  {i}/{len(entries)}", flush=True)
    return rows, samples


def match_trials(samples: list, scorer) -> list[tuple[bool, str, object]]:
    """(same_finger, damage_type, MatchResult) for the method's processed probe."""
    out = []
    for (identity, kind, _, after), genuine, impostor in reference_pairs(samples):
        out.append((True, kind.value, scorer.match(after, genuine[2])))
        out.append((False, kind.value, scorer.match(after, impostor[2])))
    return out


def verification(samples: dict[str, list], scorers: dict[str, tuple[object, float]]
                 ) -> tuple[list[dict], list[dict], dict]:
    """Summary and per-damage tables on pairs scored by every method."""
    summary, by_damage = [], []
    methods = [m for m in METHODS if m in samples]
    for name, (scorer, threshold) in scorers.items():
        trials = {m: match_trials(samples[m], scorer) for m in methods}
        n = len(trials[methods[0]])
        common = [k for k in range(n) if all(not trials[m][k][2].skipped for m in methods)]
        for m in methods:
            t = trials[m]
            ev = evaluate_matches(((t[k][0], t[k][2]) for k in common), threshold=threshold)
            summary.append({
                "matcher": name, "method": m, "threshold": threshold,
                "attempts": n, "skipped": sum(r[2].skipped for r in t),
                "common_pairs": len(common), "genuine": ev.genuine, "impostor": ev.impostor,
                "false_accepts": ev.false_accepts, "false_rejects": ev.false_rejects,
                "far": ev.false_accepts / ev.impostor if ev.impostor else math.nan,
                "frr": ev.false_rejects / ev.genuine if ev.genuine else math.nan,
                "eer": ev.eer if ev.eer is not None else math.nan,
                "auc": ev.auc if ev.auc is not None else math.nan,
            })
            groups = defaultdict(list)
            for k in common:
                same, kind, res = t[k]
                if same:
                    groups[kind].append(res.similarity)
            for kind in DAMAGE_ORDER:
                sims = groups.get(kind, [])
                skipped = sum(1 for same, kd, r in t if same and kd == kind and r.skipped)
                by_damage.append({
                    "matcher": name, "damage_type": kind, "method": m,
                    "genuine_pairs": len(sims), "genuine_skipped": skipped,
                    "mean_similarity": float(np.mean(sims)) if sims else math.nan,
                    "frr": float(np.mean([s < threshold for s in sims])) if sims else math.nan,
                })
    return summary, by_damage, {}


def fidelity_table(rows: Sequence[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["damage_type"], r["severity"], r["method"])].append(r)
    out = []
    order = lambda k: (DAMAGE_ORDER.index(k[0]), SEVERITY_ORDER.index(k[1]), METHODS.index(k[2]))
    for key in sorted(groups, key=order):
        g = groups[key]
        vals = lambda c: [x[c] for x in g if not math.isnan(x[c])]
        out.append({
            "damage_type": key[0], "severity": key[1], "method": key[2], "n": len(g),
            "psnr_mean": float(np.mean(vals("psnr"))) if vals("psnr") else math.nan,
            "ssim_mean": float(np.mean(vals("ssim"))) if vals("ssim") else math.nan,
            "coverage_mean": float(np.mean([x["coverage"] for x in g])),
            "label_accuracy": float(np.mean([x["label_correct"] for x in g])),
            "unlocalized_full_exclusion": float(np.mean([x["unlocalized_full_exclusion"] for x in g])),
        })
    return out


def plot_by_damage(by_damage: Sequence[dict], value: str, matcher: str, ylabel: str):
    from matplotlib.figure import Figure

    rows = [r for r in by_damage if r["matcher"] == matcher]
    methods = [m for m in METHODS if any(r["method"] == m for r in rows)]
    colors = {"A": "#9aa5b1", "B": "#f2a541", "C-oracle": "#2f6fde", "C-model": "#3aa76d"}
    fig = Figure(figsize=(8.5, 3.8), layout="constrained")
    ax = fig.subplots()
    x = np.arange(len(DAMAGE_ORDER))
    w = 0.8 / len(methods)
    for j, m in enumerate(methods):
        vals = [next((r[value] for r in rows if r["method"] == m and r["damage_type"] == t),
                     np.nan) for t in DAMAGE_ORDER]
        ax.bar(x + (j - (len(methods) - 1) / 2) * w, vals, w, label=m, color=colors[m])
    ax.set_xticks(x, [t.replace("_", " ") for t in DAMAGE_ORDER])
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} by damage type ({matcher} matcher, test subjects)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def run(manifest: Path, out: Path, classifier: Classifier | None = None,
        matcher_path: Path | None = None, progress: bool = True) -> dict[str, list]:
    t0 = time.perf_counter()
    rows, samples = collect(manifest, classifier, progress)
    scorers = {"classical": (ClassicalMatcher(), CLASSICAL_THRESHOLD)}
    if matcher_path is not None:
        model = MLMatcher.load(Path(matcher_path))
        scorers["logistic"] = (model, model.threshold)
    summary, by_damage, _ = verification(samples, scorers)
    fid = fidelity_table(rows)
    out = Path(out)
    write_csv(rows, out / "pipeline_raw.csv")
    write_csv(fid, out / "pipeline_fidelity.csv")
    write_csv(summary, out / "pipeline_verification.csv")
    write_csv(by_damage, out / "pipeline_matching_by_damage.csv")
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for name in scorers:
        plot_by_damage(by_damage, "frr", name, "False rejection rate").savefig(
            figs / f"frr_by_damage_{name}.png", dpi=200)
        plot_by_damage(by_damage, "mean_similarity", name, "Genuine similarity").savefig(
            figs / f"similarity_by_damage_{name}.png", dpi=200)
    if progress:
        print(f"done in {time.perf_counter() - t0:.0f}s, results in {out}/")
    return {"rows": rows, "fidelity": fid, "summary": summary, "by_damage": by_damage}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--manifest", default="data/prepared/manifest.csv")
    p.add_argument("--classifier", default=None, help="damage_classifier.pt (optional)")
    p.add_argument("--matcher", default="models/logistic.json", help="logistic.json (optional)")
    p.add_argument("--out", default="results/pipeline")
    args = p.parse_args(argv)
    classifier = load_classifier(Path(args.classifier)) if args.classifier else None
    matcher = Path(args.matcher) if args.matcher and Path(args.matcher).exists() else None
    run(Path(args.manifest), Path(args.out), classifier, matcher)


if __name__ == "__main__":
    main()
