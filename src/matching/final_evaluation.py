"""Fit the selected training configuration and evaluate the saved model on test subjects."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.classification import read_manifest, split_by_subject
from src.matching import ClassicalMatcher, evaluate_matches
from src.matching.ml_matcher import MLMatcher
from src.matching.protocol import extract_sample, measure, paired_data, trials, verified_records, write_rows
from src.matching.training import fit_logistic

# Fixed from model_study training ROC before evaluating test subjects.
CLASSICAL_THRESHOLD = 4.511278195488722
LOGISTIC_THRESHOLD = 62.69864214191509


def make_trials(pool, entries, partition):
    paths = {record.path for record in partition}
    tasks = [entry for entry in entries if entry[0].path in paths]
    samples = list(pool.map(extract_sample, tasks, chunksize=12))
    return list(trials(samples))


def summarize(name, matcher, threshold, pairs):
    results = [(same, matcher.match(a, ref), matcher.match(b, ref))
               for same, a, b, ref in pairs]
    common = [r for r in results if not r[1].skipped and not r[2].skipped]
    for i, stage in enumerate(("before", "after"), 1):
        metrics = evaluate_matches(((r[0], r[i]) for r in common), threshold=threshold)
        yield dict(split="test", model=name, stage=stage, threshold=threshold,
                   attempts=len(results), skipped=sum(r[i].skipped for r in results),
                   excluded_pairs=len(results) - len(common), genuine=metrics.genuine,
                   impostor=metrics.impostor, false_accepts=metrics.false_accepts,
                   false_rejects=metrics.false_rejects, far=metrics.far, frr=metrics.frr,
                   eer=metrics.eer, auc=metrics.auc,
                   accuracy=metrics.accuracy)


def main():
    records = read_manifest(Path("data/prepared/manifest.csv"))
    train, _, test = split_by_subject(records)
    entries = list(verified_records(records))
    path = Path("models/logistic.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        pairs = make_trials(pool, entries, train)
        labels, stages = paired_data(pool.map(measure, pairs, chunksize=16))
        model = fit_logistic(stages[0][1], labels, threshold=LOGISTIC_THRESHOLD)
        model.save(path)
        saved = MLMatcher.load(path)
        if saved != model:
            raise ValueError("Model serialization mismatch")
        print("Training pairs:", len(labels), sum(labels), flush=True)
        pairs = make_trials(pool, entries, test)
    rows = list(summarize("classical", ClassicalMatcher(), CLASSICAL_THRESHOLD, pairs))
    rows.extend(summarize("logistic", saved, saved.threshold, pairs))
    output = Path("results/prepared/final.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(output, rows)


if __name__ == "__main__":
    main()
