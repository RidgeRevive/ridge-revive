"""Check the classifier's confidence gate with the real checkpoint.

1. Threshold selection on the validation subjects only: sweep candidate
   values and plain argmax. Prefer no gate on ties, then the lower threshold.
2. Report on the test subjects, plain argmax versus the gate: damage
   accuracy, how many predictions were gated, how many needed review, and
   whether any low-confidence prediction was turned into ``clean``.
3. End to end on the test subjects with Person 4's protocol: prediction ->
   optionally localized request -> AdaptiveRestorer -> logistic matcher against the
   clean genuine reference and one impostor finger. Reports probes that
   cannot be matched, genuine rejections (unmatched counted as rejected) and
   false accepts.

Run from the repository root::

    python scripts/check_confidence_gate.py \\
        --classifier models/damage_classifier.pt --matcher models/logistic.json --localizer models/damage_localizer.pt

Needs requirements-training.txt (PyTorch) and data/prepared/.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification import load_grayscale, read_manifest, split_by_subject  # noqa: E402
from src.common.contracts import DamageType  # noqa: E402

CANDIDATES = (0.5, 0.6, 0.7, 0.8, 0.9)


def label_stats(predict: Callable, records, gate_off: Callable | None = None) -> dict:
    """Damage accuracy and gate bookkeeping for one classifier on records."""
    correct = gated = review = to_clean = 0
    for r in records:
        image = load_grayscale(r.path)
        p = predict(image)
        correct += p.damage_type == r.damage_type
        review += p.needs_review
        if gate_off is not None:
            plain = gate_off(image)
            if plain.damage_type != p.damage_type:
                gated += 1
                to_clean += p.damage_type == DamageType.CLEAN
    return {"n": len(records), "accuracy": correct / len(records), "gated": gated,
            "needs_review": review, "gated_to_clean": to_clean}


def select_threshold(make: Callable[[float | None], Callable], validation,
                     candidates: Sequence[float] = CANDIDATES) -> tuple[float | None, list]:
    options = [None, *sorted(set(candidates))]
    rows = [(tau, label_stats(make(tau), validation)["accuracy"]) for tau in options]
    best = max(rows, key=lambda t: t[1])[0]
    return best, rows


def end_to_end(predict: Callable, all_records, subset, matcher) -> dict:
    """Unmatched probes, genuine rejections and false accepts on ``subset``.

    ``verified_records`` replays generation over the whole manifest, so it
    gets ``all_records``; only probes and references in ``subset`` are used.
    """
    from src.features import FingerprintFeatureExtractor
    from src.matching.protocol import reference_pairs, verified_records
    from src.restoration.adaptive_restorer import AdaptiveRestorer

    paths = {r.path for r in subset}
    extractor, restorer = FingerprintFeatureExtractor(), AdaptiveRestorer()
    samples = []
    for record, finger, request in verified_records(all_records):
        if record.path not in paths:
            continue
        identity = (record.subject_id, finger)
        if record.damage_type == DamageType.CLEAN:
            features = extractor.extract(restorer.restore(request)).before.extraction
            samples.append((identity, record.damage_type, features, features))
            continue
        prediction = predict(request.image)
        result = restorer.restore(prediction.to_request(request.image))
        samples.append((identity, record.damage_type, None, extractor.extract(result).after.extraction))
    unmatched = rejected = genuine = false_accepts = impostors = 0
    unmatched_by = Counter()
    for (_, kind, _, after), gen, imp in reference_pairs(samples):
        g, i = matcher.match(after, gen[2]), matcher.match(after, imp[2])
        genuine += 1
        if g.skipped:
            unmatched += 1
            rejected += 1
            unmatched_by[kind.value] += 1
        elif not matcher.accepts(g):
            rejected += 1
        if not i.skipped:
            impostors += 1
            false_accepts += bool(matcher.accepts(i))
    return {"probes": genuine, "unmatched": unmatched, "genuine_rejection": rejected / genuine,
            "false_accepts": false_accepts, "scored_impostors": impostors,
            "unmatched_by_type": dict(unmatched_by)}


def rule(tau):
    return "plain argmax" if tau is None else f"gate {tau:.2f}"


def main(argv: Sequence[str] | None = None) -> dict:
    from src.classification import TorchDamageClassifier, TorchDamageLocalizer
    from src.matching.ml_matcher import MLMatcher

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--classifier", type=Path, default=Path("models/damage_classifier.pt"))
    p.add_argument("--matcher", type=Path, default=Path("models/logistic.json"))
    p.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.csv"))
    p.add_argument("--localizer", type=Path, help="Optional U-Net checkpoint for matching")
    args = p.parse_args(argv)
    records = read_manifest(args.manifest)
    _, validation, test = split_by_subject(records)
    matcher = MLMatcher.load(args.matcher)
    loc = TorchDamageLocalizer(args.localizer) if args.localizer else None
    print("Localization:", args.localizer or "off")

    # Gate decisions precede localization. Masks cannot change label accuracy.
    def labels(tau):
        return TorchDamageClassifier(args.classifier, unsafe_confidence=tau).predict

    selected, sweep = select_threshold(labels, validation)
    print("Validation accuracy:", ", ".join(f"{rule(t)} {a:.5f}" for t, a in sweep))
    print("Selected:", rule(selected))
    best_gate = max(sweep[1:], key=lambda item: item[1])[0]
    report = {"threshold": selected, "sweep": sweep, "test": {}}
    plain = labels(None)
    # Include the former 0.70 default for comparison only, never for selection.
    for tau in dict.fromkeys((None, best_gate, 0.7)):
        stats = label_stats(labels(tau), test, gate_off=plain if tau is not None else None)
        predict = TorchDamageClassifier(args.classifier, localizer=loc, unsafe_confidence=tau).predict
        metrics = end_to_end(predict, records, test, matcher)
        report["test"][rule(tau)] = {**stats, **metrics}
        print(rule(tau), report["test"][rule(tau)])
    return report


if __name__ == "__main__":
    main()
