"""Compare three scorers on exactly the same verified development pairs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.classification import read_manifest, split_by_subject
from src.matching import MatchResult, evaluate_matches
from src.matching.protocol import extract_sample, measure, paired_data, trials, verified_records, write_rows
from src.matching.training import fit_pipeline


def fit_models(features, labels):
    from sklearn.ensemble import RandomForestClassifier

    forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                    class_weight="balanced", random_state=42)
    return {"classical": None, "logistic": fit_pipeline(features, labels),
            "forest": forest.fit(features, labels)}


def predict(model, classical, features):
    if model is None:
        return classical
    scores = 100 * model.predict_proba(features)[:, 1]
    # Same hard geometric gate as MLMatcher.match.
    return np.where(classical > 0, scores, 0.0)


def evaluate(labels, scores, threshold):
    return evaluate_matches(((label, MatchResult(float(score)))
                             for label, score in zip(labels, scores, strict=True)),
                            threshold=threshold)


def select_threshold(labels, scores):
    curve = evaluate(labels, scores, 50).roc
    candidates = [p for p in curve if 0 < p.threshold <= 100]
    if not candidates:
        raise ValueError("No positive training score")
    return min(candidates, key=lambda p: (p.far - p.true_accept_rate, p.far)).threshold


def main():
    records = read_manifest(Path("data/prepared/manifest.csv"))
    train, validation, _ = split_by_subject(records)
    groups = {r.path: name for name, group in (("train", train), ("validation", validation))
              for r in group}
    # RNG replay needs manifest order. Only development subjects enter extraction.
    entries = [entry for entry in verified_records(records) if entry[0].path in groups]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for split in ("train", "validation"):
            tasks = [entry for entry in entries if groups[entry[0].path] == split]
            samples = list(pool.map(extract_sample, tasks, chunksize=12))
            measurements = list(pool.map(measure, trials(samples), chunksize=16))
            labels, stages = paired_data(measurements)
            if split == "train":
                models = fit_models(stages[0][1], labels)
                thresholds = {name: select_threshold(labels, predict(model, *stages[0]))
                              for name, model in models.items()}
            for name, model in models.items():
                for index, stage in enumerate(("before", "after")):
                    scores = predict(model, *stages[index])
                    result = evaluate(labels, scores, thresholds[name])
                    rows.append(dict(split=split, model=name, stage=stage,
                                     threshold=thresholds[name], attempts=len(measurements),
                                     skipped=sum(r[index+1][0].skipped for r in measurements),
                                     excluded_pairs=len(measurements)-len(labels),
                                     genuine=result.genuine, impostor=result.impostor,
                                     false_accepts=result.false_accepts, false_rejects=result.false_rejects,
                                     far=result.far, frr=result.frr, eer=result.eer, auc=result.auc))
            print(split, len(labels), flush=True)
    path = Path("results/prepared/model_study.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_rows(path, rows)


if __name__ == "__main__":
    main()
