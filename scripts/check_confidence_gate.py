"""Check the classifier's confidence gate with the real checkpoint.

1. Threshold selection on the validation subjects only: sweep candidate
   values of ``unsafe_confidence`` and keep the one with the highest damage
   accuracy (ties: the lower value).
2. Report on the test subjects, plain argmax versus the gate: damage
   accuracy, how many predictions were gated, how many needed review, and
   whether any low-confidence prediction was turned into ``clean``.
3. End to end on the test subjects with Person 4's protocol: prediction ->
   unlocalized request -> AdaptiveRestorer -> logistic matcher against the
   clean genuine reference and one impostor finger. Reports probes that
   cannot be matched, genuine rejections (unmatched counted as rejected) and
   false accepts.

Run from the repository root::

    python scripts/check_confidence_gate.py \\
        --classifier models/damage_classifier.pt --matcher models/logistic.json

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
from src.classification.prediction import DamagePrediction  # noqa: E402
from src.common.contracts import DamageType  # noqa: E402

CANDIDATES = (0.5, 0.6, 0.7, 0.8, 0.9)
Predictor = Callable[..., DamagePrediction]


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
                     candidates: Sequence[float] = CANDIDATES) -> tuple[float, list]:
    rows = [(tau, label_stats(make(tau), validation)["accuracy"]) for tau in candidates]
    best = max(rows, key=lambda t: (t[1], -t[0]))[0]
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


def main(argv: Sequence[str] | None = None,
         make: Callable[[float | None], Callable] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--classifier", default="models/damage_classifier.pt")
    p.add_argument("--matcher", default="models/logistic.json")
    p.add_argument("--manifest", default="data/prepared/manifest.csv")
    args = p.parse_args(argv)

    if make is None:
        from src.classification.inference import TorchDamageClassifier

        def make(tau):
            return TorchDamageClassifier(Path(args.classifier), unsafe_confidence=tau).predict

    records = read_manifest(Path(args.manifest))
    _, validation, test = split_by_subject(records)
    tau, sweep = select_threshold(make, validation)
    print("Validation sweep (damage accuracy):",
          ", ".join(f"{t:.2f}: {a:.4f}" for t, a in sweep), f"-> selected {tau:.2f}")
    plain = make(None)
    report = {"threshold": tau, "sweep": sweep}
    for name, part in (("validation", validation), ("test", test)):
        before = label_stats(plain, part)
        after = label_stats(make(tau), part, gate_off=plain)
        report[name] = (before, after)
        print(f"{name}: accuracy {before['accuracy']:.4f} -> {after['accuracy']:.4f}; "
              f"gated {after['gated']}, needs review {after['needs_review']}, "
              f"gated to clean {after['gated_to_clean']}")

    from src.matching.ml_matcher import MLMatcher
    matcher = MLMatcher.load(Path(args.matcher))
    for label, predict in (("plain argmax", plain), (f"gate {tau:.2f}", make(tau))):
        e = end_to_end(predict, records, test, matcher)
        report[label] = e
        print(f"{label}: unmatched {e['unmatched']}/{e['probes']}, genuine rejection "
              f"{e['genuine_rejection']:.3f}, false accepts {e['false_accepts']}/"
              f"{e['scored_impostors']}, unmatched by type {e['unmatched_by_type']}")
    return report


if __name__ == "__main__":
    main()
