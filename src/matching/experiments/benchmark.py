"""Local benchmark for the ordered synthetic manifest from classification.prepare."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.classification import read_manifest
from src.matching import ClassicalMatcher, MatchResult, evaluate_matches
from src.matching.protocol import extract, reference_pairs, verified_records, write_rows
from src.matching.training import split_prints, train_matcher


def main():
    root = Path("results/prepared")
    root.mkdir(parents=True, exist_ok=True)
    records = read_manifest(Path("data/prepared/manifest.csv"))
    with ProcessPoolExecutor(max_workers=4) as pool:
        output = []
        for i, batch in enumerate(pool.map(extract, verified_records(records), chunksize=8), 1):
            output.append(batch)
            if i % 600 == 0:
                print("Processed", i, flush=True)
    groups = split_prints([s for s, _, _ in output])
    lookup = {s.record.path: (a, r) for s, a, r in output}
    training = train_matcher(groups[0])
    print("Training counts", training.genuine, training.impostor, training.skipped, flush=True)
    models = {"classic": ClassicalMatcher(), "ml": training.model}
    for split, group in zip(("train", "validation", "test"), groups):
        samples = []
        for sample in group:
            after, row = lookup[sample.record.path]
            row["split"] = split
            samples.append((sample.identity, sample.record.damage_type, sample.extraction, after, row))
        for (_, _, before, after, row), genuine, impostor in reference_pairs(samples):
            for label, ref in (("same", genuine[2]), ("other", impostor[2])):
                for stage, probe in (("before", before), ("after", after)):
                    for name, model in models.items():
                        if name == "ml" and split == "train":
                            continue
                        result = model.match(probe, ref)
                        row[f"{name}_{label}_{stage}"] = result.similarity
                        if name == "classic":
                            row[f"pairs_{label}_{stage}"] = None if result.skipped else len(result.pairs)
        print("Scored", split, flush=True)
    rows = [row for _, _, row in output]
    fields = dict.fromkeys(k for row in rows for k in row)
    write_rows(root / "images.csv", [fields | row for row in rows])
    summarize(root)


def summarize(root):
    """Summarize matched subsets and choose thresholds on validation before scores only."""
    with (root / "images.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    summary = []
    for kind in sorted({r["damage"] for r in rows}) + ["all_damaged"]:
        for level in ("all", "mild", "moderate", "severe"):
            group = [r for r in rows if (r["damage"] != "clean" if kind == "all_damaged"
                                         else r["damage"] == kind)
                     and level in ("all", r["severity"])]
            if not group:
                continue
            stats = dict(damage=kind, severity=level, images=len(group),
                         changed=sum(int(r["changed"]) for r in group),
                         coverage=np.mean([float(r["coverage"]) for r in group]))
            common = [r for r in group if r["classic_same_before"] and r["classic_same_after"]]
            stats["paired"] = len(common)
            for stage in ("before", "after"):
                n = [int(r[stage + "_descriptors"]) for r in group]
                stats[stage + "_median"] = np.median(n)
                stats[stage + "_usable"] = sum(v >= 3 for v in n)
                stats[stage + "_mean_score"] = (np.mean([float(r["classic_same_" + stage])
                                                         for r in common]) if common else None)
            summary.append(stats)
    write_rows(root / "summary.csv", summary)

    def trials(model, split, stage):
        for row in rows:
            if row["split"] != split or row["damage"] == "clean":
                continue
            for label in ("same", "other"):
                prefix = f"{model}_{label}_"
                if row[prefix + "before"] and row[prefix + "after"]:
                    yield label == "same", MatchResult(float(row[prefix + stage]))
                else:
                    yield label == "same", MatchResult(None, skip_reason="Unpaired")

    metrics = []
    for model in ("classic", "ml"):
        validation = evaluate_matches(trials(model, "validation", "before"), threshold=50)
        point = min(validation.roc[1:], key=lambda p: p.far - p.true_accept_rate)
        for stage in ("before", "after"):
            report = evaluate_matches(trials(model, "test", stage), threshold=point.threshold)
            metrics.append(dict(model=model, stage=stage, threshold=point.threshold,
                                genuine=report.genuine, impostor=report.impostor,
                                false_accepts=report.false_accepts, false_rejects=report.false_rejects,
                                far=report.far, frr=report.frr, auc=report.auc, eer=report.eer,
                                unpaired_rate=report.skip_rate))
    write_rows(root / "metrics.csv", metrics)


if __name__ == "__main__":
    main()
