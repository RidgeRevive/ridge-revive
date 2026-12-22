"""Method A / B / C restoration experiments on the labelled synthetic dataset.

Method A  damaged image, no processing (baseline).
Method B  one fixed pipeline for every image: 3x3 median filter, then CLAHE.
          It gets the same damage mask as C and writes only inside it, so the
          only difference from C is that the technique is not chosen per damage.
Method C  ``AdaptiveRestorer`` with the damage type and severity of the sample.
          Until the classifier is ready these are the dataset's ground-truth
          labels ("oracle" labels); swap in predicted labels with ``label_fn``.

Fidelity (PSNR, SSIM) is measured against the clean reference inside the
damage mask only: outside it the dataset images equal their clean source, so
whole-image numbers would mostly measure untouched pixels. All methods of one
sample are scored on the same region (damage mask minus every exclusion any
method produced). Scratch and partial-missing damage is excluded from matching
by contract, so for those types the region is empty and only coverage applies.

Run from the repository root::

    python -m src.visualization.experiments --data path/to/prepared --out experiments/results

Outputs land in ``--out`` (ignored by git): raw.csv, summary.csv,
comparison.csv and figures/*.png.
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure

from src.common.contracts import (DamageType, RestorationRequest,
                                  RestorationResult, Severity)
from src.preprocessing.contrast import apply_clahe
from src.quality import metrics
from src.quality.score import assess
from src.restoration.adaptive_restorer import AdaptiveRestorer
from src.restoration.filters import median_filter

METHODS = ("A", "B", "C")
METHOD_LABELS = {
    "A": "A: damaged (no processing)",
    "B": "B: fixed pipeline (median + CLAHE)",
    "C": "C: adaptive restoration",
}
DAMAGE_ORDER = ("blur", "noise", "low_contrast", "scratch", "partial_missing")
SEVERITY_ORDER = ("mild", "moderate", "severe")
PSNR_CAP = 100.0  # identical pixels give inf; capped so means stay finite
FIDELITY_TYPES = ("blur", "noise", "low_contrast")  # region survives exclusion
# Quality report fields also computed inside the damaged region.
LOCAL_METRICS = ("score", "sharpness", "contrast", "noise_sigma", "ridge_clarity")

Method = Callable[[RestorationRequest], RestorationResult]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Sample:
    image_id: str
    subject_id: str
    damage_type: str
    severity: str
    image_path: Path
    clean_path: Path
    damage_mask_path: Path | None
    exclusion_mask_path: Path | None


def load_manifest(root: str | Path, include_clean: bool = False) -> list[Sample]:
    """Read ``manifest.csv`` and pair every damaged image with its clean source."""
    root = Path(root)
    with open(root / "manifest.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    by_path = {r["path"] for r in rows}
    samples = []
    for r in rows:
        dtype, sev = r["damage_type"], r["severity"]
        if dtype == "clean" and not include_clean:
            continue
        clean = r["path"].replace(f"__{dtype}__{sev}.png", "__clean__none.png")
        if clean not in by_path:
            raise FileNotFoundError(f"No clean reference for {r['path']}")
        samples.append(Sample(
            image_id=Path(r["path"]).stem,
            subject_id=r["subject_id"],
            damage_type=dtype,
            severity=sev,
            image_path=root / r["path"],
            clean_path=root / clean,
            damage_mask_path=root / r["damage_mask_path"] if r["damage_mask_path"] else None,
            exclusion_mask_path=root / r["exclusion_mask_path"] if r["exclusion_mask_path"] else None,
        ))
    return samples


def _read(path: Path, mask: bool = False) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img != 0 if mask else img


def build_request(sample: Sample, image: np.ndarray,
                  damage_type: str | None = None,
                  severity: str | None = None) -> RestorationRequest:
    damage = _read(sample.damage_mask_path, True) if sample.damage_mask_path else None
    excluded = (_read(sample.exclusion_mask_path, True) if sample.exclusion_mask_path
                else np.zeros(image.shape, bool))
    return RestorationRequest(
        image=image,
        damage_type=DamageType(damage_type or sample.damage_type),
        severity=Severity(severity or sample.severity),
        damage_mask=damage,
        exclusion_mask=excluded,
    )


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------

def method_a(request: RestorationRequest) -> RestorationResult:
    """Baseline: return the damaged image unchanged."""
    return RestorationResult(request, request.image, np.zeros(request.image.shape, bool))


def method_b(request: RestorationRequest) -> RestorationResult:
    """Fixed pipeline: 3x3 median, then CLAHE, written inside the damage mask."""
    image, excluded = request.image, request.exclusion_mask
    filtered, grown = median_filter(image, excluded, kernel_size=3)
    enhanced = apply_clahe(filtered, grown)
    target = (request.damage_mask if request.damage_mask is not None
              else np.ones(image.shape, bool))
    out = np.where(target, enhanced, image).astype(np.uint8)
    return RestorationResult(request, out, grown & target)


_RESTORER = AdaptiveRestorer()


def method_c(request: RestorationRequest) -> RestorationResult:
    """Adaptive restoration driven by the request's damage label."""
    return _RESTORER.restore(request)


DEFAULT_METHODS: dict[str, Method] = {"A": method_a, "B": method_b, "C": method_c}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _safe(fn, *args) -> float:
    """Metric value, PSNR_CAP for inf, NaN when the region is too small."""
    try:
        value = fn(*args)
    except ValueError:
        return math.nan
    return PSNR_CAP if math.isinf(value) else float(value)


def evaluate_sample(sample: Sample, methods: dict[str, Method] = DEFAULT_METHODS,
                    label_fn: Callable[[np.ndarray], tuple[str, str]] | None = None,
                    ) -> list[dict]:
    """Run every method on one sample and score them on a shared region."""
    damaged = _read(sample.image_path)
    clean = _read(sample.clean_path)
    labels = label_fn(damaged) if label_fn else (sample.damage_type, sample.severity)
    request = build_request(sample, damaged, *labels)
    damage = (request.damage_mask if request.damage_mask is not None
              else np.ones(damaged.shape, bool))

    results, seconds = {}, {}
    for name, method in methods.items():
        t0 = time.perf_counter()
        results[name] = method(request)
        seconds[name] = time.perf_counter() - t0

    any_excluded = np.logical_or.reduce([r.exclusion_mask for r in results.values()])
    region = damage & ~any_excluded
    # The quality score of every method (A is "before") uses one verified area:
    # pixels no method excluded. With no such pixel no score is produced.
    shared = ~any_excluded

    rows = []
    for name, res in results.items():
        out = res.restored
        report = assess(out, shared) if shared.any() else None
        # Same score restricted to the damaged pixels (also shared by every
        # method), where restoration actually changes the image.
        local = assess(out, region) if region.any() else None
        local_values = {f"{k}_damage": (getattr(local, k) if local and local.scored else math.nan)
                        for k in LOCAL_METRICS}
        rows.append({
            "image_id": sample.image_id,
            "subject_id": sample.subject_id,
            "damage_type": sample.damage_type,
            "severity": sample.severity,
            "label_type": labels[0],
            "label_severity": labels[1],
            "method": name,
            "region_px": int(region.sum()),
            "psnr": _safe(metrics.psnr, clean, out, region) if region.any() else math.nan,
            "ssim": _safe(metrics.ssim, clean, out, region) if region.any() else math.nan,
            "score": report.score if report and report.scored else math.nan,
            **local_values,
            "coverage": float(shared.mean()),
            "method_coverage": float((~res.exclusion_mask).mean()),
            "changed_frac": float((out != damaged)[damage].mean()) if damage.any() else 0.0,
            "seconds": round(seconds[name], 5),
        })
    return rows


def _evaluate_one(sample: Sample) -> list[dict]:
    return evaluate_sample(sample)


def run_experiment(samples: Sequence[Sample], methods: dict[str, Method] | None = None,
                   workers: int = 1, progress: bool = False) -> list[dict]:
    """Evaluate all samples. ``workers > 1`` uses processes (default methods only)."""
    rows: list[dict] = []
    if workers > 1 and methods is None:
        with Pool(workers) as pool:
            for i, part in enumerate(pool.imap(_evaluate_one, samples, chunksize=16), 1):
                rows.extend(part)
                if progress and i % 500 == 0:
                    print(f"  {i}/{len(samples)}", flush=True)
        return rows
    for i, s in enumerate(samples, 1):
        rows.extend(evaluate_sample(s, methods or DEFAULT_METHODS))
        if progress and i % 500 == 0:
            print(f"  {i}/{len(samples)}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _stats(values: Iterable[float]) -> tuple[int, float, float]:
    v = np.array([x for x in values if not math.isnan(x)], dtype=float)
    if v.size == 0:
        return 0, math.nan, math.nan
    return int(v.size), float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0


def summarize(rows: Sequence[dict],
              metric_names: Sequence[str] = ("psnr", "ssim", "score", "score_damage",
                                             "ridge_clarity_damage", "contrast_damage",
                                             "sharpness_damage", "noise_sigma_damage",
                                             "coverage", "method_coverage")) -> list[dict]:
    """Mean, std and valid count per damage type, severity and method."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["damage_type"], r["severity"], r["method"])].append(r)
    out = []
    for (t, s, m), grp in sorted(groups.items(), key=lambda kv: _order(kv[0])):
        row = {"damage_type": t, "severity": s, "method": m, "n": len(grp)}
        for name in metric_names:
            n, mean, std = _stats(r[name] for r in grp)
            row[f"{name}_mean"], row[f"{name}_std"], row[f"{name}_n"] = mean, std, n
        out.append(row)
    return out


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test p-value (ties dropped)."""
    n = wins + losses
    if n == 0:
        return math.nan
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare_methods(rows: Sequence[dict], a: str = "C", b: str = "B",
                    metric_names: Sequence[str] = ("psnr", "ssim")) -> list[dict]:
    """Paired comparison of two methods on the same images.

    For each damage type and severity: mean difference ``a - b``, share of
    images where ``a`` is better, and an exact sign-test p-value.
    """
    paired = defaultdict(dict)
    for r in rows:
        paired[(r["damage_type"], r["severity"], r["image_id"])][r["method"]] = r
    out = []
    groups = defaultdict(list)
    for (t, s, _), by_m in paired.items():
        if a in by_m and b in by_m:
            groups[(t, s)].append(by_m)
    for (t, s), pairs in sorted(groups.items(), key=lambda kv: _order(kv[0])):
        row = {"damage_type": t, "severity": s, "comparison": f"{a} vs {b}"}
        for name in metric_names:
            diffs = [p[a][name] - p[b][name] for p in pairs
                     if not (math.isnan(p[a][name]) or math.isnan(p[b][name]))]
            wins = sum(d > 1e-12 for d in diffs)
            losses = sum(d < -1e-12 for d in diffs)
            row[f"{name}_n"] = len(diffs)
            row[f"{name}_mean_diff"] = float(np.mean(diffs)) if diffs else math.nan
            row[f"{name}_win_rate"] = wins / len(diffs) if diffs else math.nan
            row[f"{name}_p"] = sign_test(wins, losses)
        out.append(row)
    return out


def _order(key: tuple) -> tuple:
    t, s = key[0], key[1]
    rest = key[2:]
    return (DAMAGE_ORDER.index(t) if t in DAMAGE_ORDER else 99,
            SEVERITY_ORDER.index(s) if s in SEVERITY_ORDER else 99, *rest)


def write_csv(rows: Sequence[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return path
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    return path


def read_csv(path: str | Path) -> list[dict]:
    """Read raw.csv back with numeric columns as floats (for re-plotting)."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("psnr", "ssim", "score", "coverage", "method_coverage", "changed_frac", "seconds",
                  *(f"{m}_damage" for m in LOCAL_METRICS)):
            if k in r:
                r[k] = float(r[k]) if r[k] not in ("", "nan") else math.nan
    return rows


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

_COLORS = {"A": "#9aa5b1", "B": "#f2a541", "C": "#2f6fde"}
_YLABEL = {"psnr": "PSNR in damaged region (dB)", "ssim": "SSIM in damaged region",
           "score": "Quality score (0-100), shared verified area",
           "score_damage": "Quality score (0-100) in damaged region",
           "coverage": "Verified area shared by all methods",
           "method_coverage": "Matching coverage (method's own verified area)"}


def plot_by_severity(summary: Sequence[dict], metric: str = "psnr",
                     damage_types: Sequence[str] = FIDELITY_TYPES) -> Figure:
    """One panel per damage type: metric vs severity, one line per method."""
    fig = Figure(figsize=(4.2 * len(damage_types), 3.6), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(damage_types), sharey=metric != "psnr"))
    x = np.arange(len(SEVERITY_ORDER))
    for ax, t in zip(axes, damage_types):
        for m in METHODS:
            pts = {r["severity"]: r for r in summary
                   if r["damage_type"] == t and r["method"] == m}
            means = [pts[s][f"{metric}_mean"] if s in pts else np.nan for s in SEVERITY_ORDER]
            stds = [pts[s][f"{metric}_std"] if s in pts else np.nan for s in SEVERITY_ORDER]
            ax.errorbar(x + (METHODS.index(m) - 1) * 0.06, means, yerr=stds,
                        marker="o", capsize=3, color=_COLORS[m], label=METHOD_LABELS[m])
        ax.set_xticks(x, SEVERITY_ORDER)
        ax.set_title(t.replace("_", " "))
        ax.set_ylabel(_YLABEL.get(metric, metric))
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8, loc="best")
    return fig


def plot_by_type(rows: Sequence[dict], metric: str = "psnr",
                 damage_types: Sequence[str] = FIDELITY_TYPES) -> Figure:
    """Grouped bars: mean over all severities per damage type and method."""
    fig = Figure(figsize=(1.9 * len(damage_types) + 2.5, 3.8), layout="constrained")
    ax = fig.subplots()
    x = np.arange(len(damage_types))
    w = 0.26
    for j, m in enumerate(METHODS):
        stats = [_stats(r[metric] for r in rows if r["damage_type"] == t and r["method"] == m)
                 for t in damage_types]
        ax.bar(x + (j - 1) * w, [s[1] for s in stats], w, yerr=[s[2] for s in stats],
               capsize=3, color=_COLORS[m], label=METHOD_LABELS[m])
    ax.set_xticks(x, [t.replace("_", " ") for t in damage_types])
    ax.set_ylabel(_YLABEL.get(metric, metric))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_examples(samples: Sequence[Sample], methods: dict[str, Method] = DEFAULT_METHODS,
                  ) -> Figure:
    """Rows of clean | damaged (A) | B | C, with the damage outline on A."""
    cols = ["clean", *methods]
    fig = Figure(figsize=(2.1 * len(cols), 2.3 * len(samples)), layout="constrained")
    axes = np.atleast_2d(fig.subplots(len(samples), len(cols)))
    for i, (row, s) in enumerate(zip(axes, samples)):
        damaged, clean = _read(s.image_path), _read(s.clean_path)
        req = build_request(s, damaged)
        images = {"clean": clean, **{m: fn(req).restored for m, fn in methods.items()}}
        for ax, c in zip(row, cols):
            ax.imshow(images[c], cmap="gray", vmin=0, vmax=255)
            if c == "A" and req.damage_mask is not None:
                ax.contour(req.damage_mask, levels=[0.5], colors="#e4572e", linewidths=0.8)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title("clean" if c == "clean" else METHOD_LABELS[c].split(":")[0],
                             fontsize=10)
        row[0].set_ylabel(f"{s.damage_type}\n{s.severity}", fontsize=9)
    return fig


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True, help="folder with manifest.csv, images/, masks/")
    p.add_argument("--out", default="experiments/results")
    p.add_argument("--limit", type=int, default=None, help="first N damaged samples only")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args(argv)

    out = Path(args.out)
    samples = load_manifest(args.data)[: args.limit]
    print(f"{len(samples)} damaged samples, methods {', '.join(METHODS)}")
    t0 = time.perf_counter()
    rows = run_experiment(samples, workers=args.workers, progress=True)
    print(f"done in {time.perf_counter() - t0:.0f}s")

    summary = summarize(rows)
    higher_is_better = ("psnr", "ssim", "score", "score_damage")
    comparison = [row for a, b in (("C", "B"), ("C", "A"), ("B", "A"))
                  for row in compare_methods(rows, a, b, higher_is_better)]
    write_csv(rows, out / "raw.csv")
    write_csv(summary, out / "summary.csv")
    write_csv(comparison, out / "comparison.csv")

    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for metric in ("psnr", "ssim"):
        plot_by_severity(summary, metric).savefig(figs / f"{metric}_by_severity.png", dpi=200)
        plot_by_type(rows, metric).savefig(figs / f"{metric}_by_type.png", dpi=200)
    plot_by_type(rows, "method_coverage", DAMAGE_ORDER).savefig(figs / "coverage_by_type.png", dpi=200)
    plot_by_type(rows, "score", DAMAGE_ORDER).savefig(figs / "score_by_type.png", dpi=200)
    first = {}
    for s in samples:
        if s.severity == "moderate":
            first.setdefault(s.damage_type, s)
    examples = [first[t] for t in DAMAGE_ORDER if t in first]
    if examples:
        plot_examples(examples).savefig(figs / "examples_moderate.png", dpi=200)
    print(f"results in {out}/")


if __name__ == "__main__":
    main()
