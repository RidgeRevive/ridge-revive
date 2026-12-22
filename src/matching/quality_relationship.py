"""Compare quality and similarity changes on the fixed prepared test split."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.classification import read_manifest, split_by_subject
from src.features import FingerprintFeatureExtractor
from src.matching import ClassicalMatcher, MLMatcher
from src.matching.final_evaluation import CLASSICAL_THRESHOLD
from src.matching.protocol import reference_pairs, verified_records, write_rows
from src.quality.score import compare
from src.restoration.adaptive_restorer import AdaptiveRestorer


def quality_delta(result):
    try:
        eligible = result.matching_mask()
    except ValueError:
        return None
    return compare(result.request.image, result.restored, eligible).score_delta


def _extract(entry):
    cv2.setNumThreads(1)
    record, finger, request = entry
    result = AdaptiveRestorer().restore(request)
    features = FingerprintFeatureExtractor().extract(result)
    return ((record.subject_id, finger), record.damage_type, features.before.extraction,
            features.after.extraction, quality_delta(result), record.severity.value)


def collect():
    records = read_manifest(Path('data/prepared/manifest.csv'))
    _, _, test = split_by_subject(records)
    paths = {r.path for r in test}
    # Replay the entire ordered manifest before filtering to retain generator state.
    entries = (e for e in verified_records(records) if e[0].path in paths)
    with ProcessPoolExecutor(max_workers=4) as pool:
        samples = list(pool.map(_extract, entries, chunksize=8))
    model = MLMatcher.load(Path('models/logistic.json'))
    matchers = [('Classical', ClassicalMatcher(), CLASSICAL_THRESHOLD),
                ('Logistic', model, model.threshold)]
    for i, (sample, genuine, other) in enumerate(reference_pairs(samples), 1):
        _, kind, before, after, delta, severity = sample
        for label, ref in [('Same', genuine), ('Different', other)]:
            for name, matcher, threshold in matchers:
                a = matcher.match(before, ref[2])
                b = matcher.match(after, ref[2])
                reason = a.skip_reason or b.skip_reason or ('Quality unavailable' if delta is None else '')
                yield dict(trial=i, damage=kind.value, severity=severity, pair=label, model=name,
                           quality_delta=delta, before=a.similarity, after=b.similarity,
                           similarity_delta=None if reason else b.similarity-a.similarity,
                           threshold=threshold, skipped=reason)


def summarize(rows):
    valid = [r for r in rows if not r['skipped']]
    x = np.array([r['quality_delta'] for r in valid], float)
    y = np.array([r['similarity_delta'] for r in valid], float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('Nonfinite delta')
    corr = None
    if len(x) and np.ptp(x) and np.ptp(y):
        corr = float(np.corrcoef(x, y)[0, 1])
    changes = [int(r['after'] >= r['threshold']) - int(r['before'] >= r['threshold'])
               for r in valid]
    result = dict(attempts=len(rows), scored=len(valid), skipped=len(rows)-len(valid),
                  pearson=corr, to_match=changes.count(1), to_no_match=changes.count(-1))
    for i, a in enumerate(('down', 'flat', 'up'), -1):
        for j, b in enumerate(('down', 'flat', 'up'), -1):
            result[f'quality_{a}_similarity_{b}'] = int(((np.sign(x) == i) & (np.sign(y) == j)).sum())
    return result


def export(rows, output):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 9), facecolor='#f5f8fa')
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(top=.82, bottom=.15, hspace=.53, wspace=.22, left=.08, right=.96)
    fig.text(.06, .935, 'Quality and matching after restoration', fontsize=22,
             color='#132c40', weight='bold')
    fig.text(.06, .895, 'Test split   /   Changes in score points, after minus before'
             '   /   Orange rings mark decision changes', color='#39536b')
    summary = []
    for i, pair in enumerate(('Same', 'Different')):
        for j, model in enumerate(('Classical', 'Logistic')):
            group = [r for r in rows if r['pair'] == pair and r['model'] == model]
            stats = summarize(group)
            summary.append(dict(pair=pair, model=model, damage='all', **stats))
            for damage in sorted({r['damage'] for r in group}):
                subset = [r for r in group if r['damage'] == damage]
                summary.append(dict(pair=pair, model=model, damage=damage, **summarize(subset)))
            ax = axes[i, j]
            ax.axhline(0, color='#9aaeb8', lw=1)
            ax.axvline(0, color='#9aaeb8', lw=1)
            valid = [r for r in group if not r['skipped']]
            changed = [r for r in valid if (r['before'] >= r['threshold']) !=
                       (r['after'] >= r['threshold'])]
            for data, options in [(valid, dict(s=18, color='#007c83', alpha=.42)),
                                  (changed, dict(s=90, facecolors='none', edgecolors='#e05b20', lw=2))]:
                ax.scatter([r['quality_delta'] for r in data],
                           [r['similarity_delta'] for r in data], **options)
            corr = 'N/A' if stats['pearson'] is None else f"{stats['pearson']:+.3f}"
            ax.set_title(f"{model}  ·  {pair} finger     |     r = {corr}     {len(valid)}/{len(group)}",
                         loc='left', fontsize=11, pad=12, color='#132c40', weight='bold')
            ax.set_xlabel('Quality change')
            ax.set_ylabel('Similarity change')
            ax.spines[['top','right']].set_visible(False)
    fig.text(.06, .065, 'Pearson r includes unchanged scores. Points may overlap. Each panel has its own vertical scale.')
    fig.text(.06, .035, 'Synthetic probes with dataset masks and labels. Same-finger references are the clean source images.')
    write_rows(output / 'summary.csv', summary)
    fig.savefig(output / 'relationship.png', dpi=160)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    rows = list(collect())
    write_rows(args.directory / 'trials.csv', rows)
    export(rows, args.directory)
