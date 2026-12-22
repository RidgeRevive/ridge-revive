"""Average similarity and minutiae counts before/after restoration (genuine pairs).

For every damaged probe of the test subjects: detected minutiae, matched
minutiae and similarity against its clean source, before and after
restoration. Pairs where either stage is skipped are counted but left out of
the averages, so before and after always describe the same probes.

    python -m src.matching.summary --model models/logistic.json
"""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import cv2

from src.classification import read_manifest, split_by_subject
from src.common.contracts import DamageType
from src.features import FingerprintFeatureExtractor
from src.matching import ClassicalMatcher, MLMatcher
from src.matching.protocol import verified_records, write_rows
from src.restoration.adaptive_restorer import AdaptiveRestorer

DAMAGE_ORDER = ("blur", "noise", "low_contrast", "scratch", "partial_missing")


def collect(matcher, manifest=Path("data/prepared/manifest.csv")):
    """One row per damaged test probe, compared with its clean source."""
    cv2.setNumThreads(1)
    records = read_manifest(manifest)
    _, _, test = split_by_subject(records)
    paths = {r.path for r in test}
    extractor, restorer = FingerprintFeatureExtractor(), AdaptiveRestorer()
    references = {}
    for record, finger, request in verified_records(records):
        if record.path not in paths:
            continue
        pair = extractor.extract(restorer.restore(request))
        identity = (record.subject_id, finger)
        if record.damage_type == DamageType.CLEAN:
            references[identity] = pair.before.extraction
            continue
        row = dict(damage=record.damage_type.value, severity=record.severity.value)
        for name, side in (("before", pair.before), ("after", pair.after)):
            match = matcher.match(side.extraction, references[identity])
            row[f"{name}_detected"] = len(side.detected)
            row[f"{name}_matched"] = None if match.skipped else len(match.pairs)
            row[f"{name}_similarity"] = match.similarity
            row[f"{name}_skip"] = match.skip_reason or ""
        yield row


def summarize(rows):
    """Means per damage type (and overall) over probes scored at both stages."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["damage"]].append(row)
        groups["all"].append(row)
    out = []
    for damage in ("all", *DAMAGE_ORDER):
        group = groups.get(damage, [])
        scored = [r for r in group if not r["before_skip"] and not r["after_skip"]]
        result = dict(damage=damage, probes=len(group), scored=len(scored))
        for key in ("similarity", "detected", "matched"):
            for stage in ("before", "after"):
                result[f"{stage}_{key}"] = mean(r[f"{stage}_{key}"] for r in scored) if scored else None
        out.append(result)
    return out


def markdown(summary):
    lines = ["| Damage | Scored | Similarity (before → after) | Detected minutiae | Matched minutiae |",
             "|---|---|---|---|---|"]
    for r in summary:
        if not r["scored"]:
            lines.append(f"| {r['damage']} | 0/{r['probes']} | – | – | – |")
            continue
        cells = [f"{r['before_' + k]:.1f} → {r['after_' + k]:.1f}" for k in ("similarity", "detected", "matched")]
        lines.append(f"| {r['damage']} | {r['scored']}/{r['probes']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, help="logistic.json; omit for the classical matcher")
    parser.add_argument("--output", type=Path, default=Path("results/prepared/minutiae_summary.csv"))
    args = parser.parse_args(argv)
    matcher = MLMatcher.load(args.model) if args.model else ClassicalMatcher()
    summary = summarize(list(collect(matcher)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.output, summary)
    print(markdown(summary))


if __name__ == "__main__":
    main()
