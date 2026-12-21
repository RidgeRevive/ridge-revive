"""Compare branch lengths at fixed descriptor scale on development subjects."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.classification import read_manifest, split_by_subject
from src.features.descriptor import describe_with_detections
from src.matching import ClassicalMatcher, evaluate_matches
from src.matching.protocol import reference_pairs, verified_records, write_rows
from src.restoration.adaptive_restorer import AdaptiveRestorer

LENGTHS = (2, 3, 4, 5)
RADII = (2, 4, 6)
THRESHOLD = 100 / 13


def measure(task):
    record, finger, request = task
    cv2.setNumThreads(1)
    result = AdaptiveRestorer().restore(request)
    outputs = {}
    for steps in LENGTHS:
        (a, left), (b, right) = describe_with_detections(result, radii=RADII, steps=steps)
        outputs[steps] = (len(a.minutiae), len(b.minutiae), left, right)
    return (record.subject_id, finger), record.damage_type, outputs


def summarize(split, samples):
    matcher = ClassicalMatcher()
    trials = []
    for (_, kind, data), positive, negative in reference_pairs(samples):
        for genuine, ref in ((True, positive[2]), (False, negative[2])):
            scores = {}
            for n in LENGTHS:
                a, b, left, right = data[n]
                before = matcher.match(left, ref[n][2])
                after = matcher.match(right, ref[n][2])
                scores[n] = (a, b, before, after)
            trials.append((kind.value, genuine, scores))
    rows = []
    for damage in ("all", "blur", "noise", "low_contrast", "scratch", "partial_missing"):
        group = [t for t in trials if damage in ("all", t[0])]
        for cohort in ("available", "common"):
            for n in LENGTHS:
                required = LENGTHS if cohort == "common" else (n,)
                paired = [(label, scores[n]) for _, label, scores in group
                          if all(not m.skipped for k in required for m in scores[k][2:])]
                row = dict(split=split, damage=damage, cohort=cohort, steps=n,
                           attempts=len(group)//2)
                for index, stage in enumerate(("before", "after")):
                    row[stage + "_mean_points"] = np.mean([s[n][index] for _, g, s in group if g])
                    report = evaluate_matches(((g, s[index+2]) for g, s in paired), threshold=THRESHOLD)
                    row.update(genuine=report.genuine, impostor=report.impostor)
                    for metric in ("far", "frr", "auc", "eer", "false_accepts", "false_rejects"):
                        row[stage + "_" + metric] = getattr(report, metric)
                rows.append(row)
    return rows


def main():
    records = read_manifest(Path("data/prepared/manifest.csv"))
    train, validation, _ = split_by_subject(records)
    groups = {record.path: split for split, group in (("train", train), ("validation", validation))
              for record in group}
    # Generator replay requires manifest order. Never extract or score test subjects.
    entries = [entry for entry in verified_records(records) if entry[0].path in groups]
    path = Path("results/prepared/trace_study.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for split in ("validation", "train"):
            tasks = [entry for entry in entries if groups[entry[0].path] == split]
            rows.extend(summarize(split, list(pool.map(measure, tasks, chunksize=8))))
            write_rows(path, rows)
            print(split, len(tasks), flush=True)


if __name__ == "__main__":
    main()
