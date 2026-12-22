"""Paired matching performance by damage type and severity on the test split."""
from collections import defaultdict
from pathlib import Path
from statistics import mean

from src.matching.dashboard import summarize
from src.matching.protocol import write_rows
from src.matching.quality_relationship import collect
from src.matching.types import MatchResult


def _metrics(rows):
    threshold, = {r['threshold'] for r in rows}
    pairs = []
    changes = defaultdict(list)
    for row in rows:
        same = {'Same': True, 'Different': False}[row['pair']]
        # Matching remains valid if only the separate quality score was unavailable.
        a, b = (MatchResult(row[key]) if row[key] is not None else
                MatchResult(None, skip_reason=row['skipped'] or 'Unavailable')
                for key in ('before', 'after'))
        pairs.append((same, a, b))
        if not a.skipped and not b.skipped:
            changes[same].append(b.similarity - a.similarity)
    d = summarize(pairs, threshold=threshold)
    result = dict(threshold=threshold, attempts=d.attempts, scored=d.scored,
                  excluded=d.attempts-d.scored, coverage=d.scored/d.attempts,
                  genuine=d.before.genuine, impostor=d.before.impostor,
                  corrected=d.corrected, introduced=d.introduced)
    for stage, metrics in [('before', d.before), ('after', d.after)]:
        for field in ('accuracy', 'false_rejects', 'false_accepts', 'frr', 'far', 'auc', 'eer'):
            result[f'{stage}_{field}'] = getattr(metrics, field)
    for same, name in [(True, 'genuine'), (False, 'impostor')]:
        result[f'{name}_mean_delta'] = mean(changes[same]) if changes[same] else None
    return result


def breakdown(rows):
    groups = defaultdict(list)
    for row in rows:
        for damage in (row['damage'], 'all'):
            for severity in (row['severity'], 'all'):
                groups[row['model'], damage, severity].append(row)
    return [dict(model=model, damage=damage, severity=level, **_metrics(group))
            for (model, damage, level), group in groups.items()]


def plot(summary, path):
    from matplotlib.figure import Figure

    lookup = {(r['model'], r['damage'], r['severity']): r for r in summary}
    fig = Figure(figsize=(14, 8), facecolor='#f5f8fa')
    fig.text(.05, .925, 'Matching performance by damage and severity',
             size=23, weight='bold', color='#112e43')
    fig.text(.05, .875, 'Test split   /   40 genuine and 40 impostor attempts per cell'
             '   /   Same scored pairs before and after', size=12)
    damages = ['blur', 'noise', 'low_contrast', 'scratch', 'partial_missing']
    for i, model in enumerate(('Classical', 'Logistic')):
        ax = fig.add_axes([.05 + .485*i, .18, .445, .63])
        ax.set(xlim=(-1.23, 3), ylim=(5, -1))
        ax.axis('off')
        ax.text(-1.22, -.72, 'Logistic regression' if i else model, weight='bold', size=15)
        for x, level in enumerate(('mild', 'moderate', 'severe')):
            ax.text(x+.5, -.18, level.title(), ha='center', weight='bold')
            for y, damage in enumerate(damages):
                r = lookup[model, damage, level]
                if not x:
                    ax.text(-1.22, y+.5, damage.replace('_', ' ').capitalize(), va='center')
                rate = r['after_frr']
                color = '#dfe5ea' if rate is None else ('#ffd9bb' if rate else '#d5efe8')
                ax.fill_between([x+.02, x+.98], y+.03, y+.97, color=color)
                label = 'No score' if rate is None else f"{r['before_frr']:.1%} → {rate:.1%}"
                ax.text(x+.5, y+.42, label, ha='center', weight='bold', color='#143348')
                ax.text(x+.5, y+.73, f"{r['scored']}/{r['attempts']} scored", ha='center',
                        color='#41566a', size=9)
    fig.text(.05, .105, 'False rejection rate before → after (genuine pairs only). Counts include both pair types.', size=12)
    fig.text(.05, .058, 'Synthetic damage with dataset masks and labels. Excluded pairs receive no decision.', color='#41566a')
    fig.savefig(path, dpi=160)


def export(rows, directory):
    report = breakdown(rows)
    directory.mkdir(parents=True, exist_ok=False)
    write_rows(directory / 'performance.csv', report)
    plot(report, directory / 'performance.png')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    export(collect(), parser.parse_args().directory)
