"""Select a classical operating point on training data and check validation once."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from src.classification import read_manifest, split_by_subject
from src.matching import ClassicalMatcher, MatchResult, evaluate_matches
from src.matching.protocol import extract_sample, trials, verified_records, write_rows

GRID = tuple(product((0.65, 0.85), (5, 8), (30, 45)))
BASE = 100 / 13


def score(task):
    same, a, b, ref = task
    out = []
    for params in GRID:
        matcher = ClassicalMatcher(*params)
        left = matcher.match(a, ref)
        right = left if a == b else matcher.match(b, ref)
        if left.skipped or right.skipped:
            return None
        # Vary consensus only after alignment; eligibility is fixed at three inputs.
        for minimum in (3, 4):
            out.append(tuple(m.similarity if len(m.pairs) >= minimum else 0.
                             for m in (left, right)))
    return same, out


def summarize(results, split, thresholds):
    rows = []
    usable = [r for r in results if r is not None]
    for i, (params, minimum) in enumerate(product(GRID, (3, 4))):
        stages = [[(same, MatchResult(scores[i][side])) for same, scores in usable]
                  for side in (0, 1)]
        if split == "train":
            curve = evaluate_matches(stages[0], threshold=BASE).roc
            # Lowest balanced error on before scores. Prefer fewer false accepts on ties.
            thresholds[i] = min(curve[1:], key=lambda p: (p.far - p.true_accept_rate, p.far)).threshold
        for mode, threshold in (("fixed", BASE), ("trained", thresholds[i])):
            row = dict(split=split, distance=params[0], pixels=params[1], degrees=params[2],
                       minimum=minimum, mode=mode, threshold=threshold,
                       excluded=len(results)-len(usable))
            for name, values in zip(("before", "after"), stages):
                report = evaluate_matches(values, threshold=threshold)
                row.update(genuine=report.genuine, impostor=report.impostor)
                for metric in ("far", "frr", "false_accepts", "false_rejects", "auc", "eer"):
                    row[name + "_" + metric] = getattr(report, metric)
            rows.append(row)
    return rows


def main():
    records = read_manifest(Path("data/prepared/manifest.csv"))
    train, validation, _ = split_by_subject(records)
    groups = {r.path: label for label, group in (("train", train), ("validation", validation))
              for r in group}
    # Replay generation in order, excluding held-out subjects from extraction and scoring.
    entries = [entry for entry in verified_records(records) if entry[0].path in groups]
    rows, thresholds = [], {}
    path = Path("results/prepared/threshold_study.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for split in ("train", "validation"):
            tasks = [e for e in entries if groups[e[0].path] == split]
            samples = list(pool.map(extract_sample, tasks, chunksize=12))
            print(split, "extracted", len(samples), flush=True)
            results = list(pool.map(score, trials(samples), chunksize=16))
            rows.extend(summarize(results, split, thresholds))
            write_rows(path, rows)
            print(split, "done", flush=True)


if __name__ == "__main__":
    main()
