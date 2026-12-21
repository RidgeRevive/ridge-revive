"""Compare ring scales without fitting on the held-out test subjects."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from src.classification import read_manifest, split_by_subject
from src.common.contracts import DamageType
from src.features.descriptor import describe_with_detections
from src.matching import ClassicalMatcher, evaluate_matches
from src.matching.protocol import reference_pairs, verified_records, write_rows
from src.restoration.adaptive_restorer import AdaptiveRestorer

SCALES = ((4, 8, 12), (3, 6, 9), (2, 4, 6), (1, 2, 3))


def measure(task):
    entry, split, radii = task
    record, finger, request = entry
    cv2.setNumThreads(1)
    result = AdaptiveRestorer().restore(request)
    (_, before), (_, after) = describe_with_detections(result, radii=radii)
    return split, radii, (record.subject_id, finger), record.damage_type, before, after


def summarize(samples, radii, split):
    matcher = ClassicalMatcher()
    stats = []
    trials = []
    for (_, kind, left, right), positive, negative in reference_pairs(samples):
        for same, ref in ((True, positive[2]), (False, negative[2])):
            a, b = matcher.match(left, ref), matcher.match(right, ref)
            if not a.skipped and not b.skipped:
                trials.append((kind.value, same, a, b))
    for damage in ("all", "scratch", "partial_missing", "noise", "blur", "low_contrast"):
        subset = [t for t in trials if damage in ("all", t[0])]
        row = dict(split=split, radii="-".join(map(str, radii)), damage=damage,
                   attempts=sum(k != DamageType.CLEAN and damage in ("all", k.value)
                                for _, k, _, _ in samples))
        for stage, i in (("before", 2), ("after", 3)):
            report = evaluate_matches(((t[1], t[i]) for t in subset), threshold=100/13)
            row.update(genuine=report.genuine, impostor=report.impostor)
            for metric in ("far", "frr", "auc", "eer", "false_accepts", "false_rejects"):
                row[stage + "_" + metric] = getattr(report, metric)
        stats.append(row)
    return stats


def main():
    records = read_manifest(Path("data/prepared/manifest.csv"))
    train, validation, _ = split_by_subject(records)
    groups = {r.path: label for label, group in (("train", train), ("validation", validation))
              for r in group}
    # Replay all records in order for RNG continuity, but never score test subjects.
    entries = [entry for entry in verified_records(records) if entry[0].path in groups]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for radii in SCALES:
            tasks = ((entry, groups[entry[0].path], radii) for entry in entries)
            results = list(pool.map(measure, tasks, chunksize=16))
            for split in ("train", "validation"):
                samples = [r[2:] for r in results if r[0] == split]
                rows.extend(summarize(samples, radii, split))
            print(radii, flush=True)
            path = Path("results/prepared/radius_study.csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            write_rows(path, rows)


if __name__ == "__main__":
    main()
