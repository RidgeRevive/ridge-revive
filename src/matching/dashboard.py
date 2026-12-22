"""Paired decision changes on verified matches, with a standalone HTML export."""
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from src.matching.evaluation import Evaluation, evaluate_matches
from src.matching.types import MatchResult


@dataclass(frozen=True)
class Dashboard:
    before: Evaluation
    after: Evaluation
    # Key order: genuine, accepted before, accepted after.
    transitions: Counter[tuple[bool, bool, bool]]
    skipped_before: int
    skipped_after: int
    skipped_both: int

    @property
    def scored(self):
        return self.before.genuine + self.before.impostor

    @property
    def attempts(self):
        return self.scored + self.skipped_before + self.skipped_after - self.skipped_both

    @property
    def corrected(self):
        return sum(n for (same, a, b), n in self.transitions.items() if a != same == b)

    @property
    def introduced(self):
        return sum(n for (same, a, b), n in self.transitions.items() if a == same != b)


def summarize(rows: Iterable[tuple[bool, MatchResult, MatchResult]], *, threshold: float):
    """Use one fixed threshold. Only jointly scored trials can change decisions."""
    rows = list(rows)
    # Validate even the scored side of a partially skipped pair.
    left = evaluate_matches(((s, a) for s, a, _ in rows), threshold=threshold)
    right = evaluate_matches(((s, b) for s, _, b in rows), threshold=threshold)
    common = [(s, a, b) for s, a, b in rows if not a.skipped and not b.skipped]
    return Dashboard(
        evaluate_matches(((s, a) for s, a, _ in common), threshold=threshold),
        evaluate_matches(((s, b) for s, _, b in common), threshold=threshold),
        Counter((s, a.similarity >= threshold, b.similarity >= threshold) for s, a, b in common),
        left.skipped_genuine + left.skipped_impostor,
        right.skipped_genuine + right.skipped_impostor,
        sum(a.skipped and b.skipped for _, a, b in rows),
    )


def test_reports():
    """Reproduce the project's test pairs without training or saving a model."""
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    from src.classification import read_manifest, split_by_subject
    from src.matching.final_evaluation import CLASSICAL_THRESHOLD, make_trials
    from src.matching.matcher import ClassicalMatcher
    from src.matching.ml_matcher import MLMatcher
    from src.matching.protocol import verified_records

    model = MLMatcher.load(Path('models/logistic.json'))
    records = read_manifest(Path('data/prepared/manifest.csv'))
    _, _, test = split_by_subject(records)
    entries = verified_records(records)
    with ProcessPoolExecutor(max_workers=4) as pool:
        pairs = make_trials(pool, entries, test)
    for name, matcher, threshold in [('Classical', ClassicalMatcher(), CLASSICAL_THRESHOLD),
                                     ('Logistic Regression', model, model.threshold)]:
        rows = ((same, matcher.match(a, ref), matcher.match(b, ref)) for same, a, b, ref in pairs)
        yield name, summarize(rows, threshold=threshold)


def _percent(value):
    return '—' if value is None else f'{value:.2%}'


def _card(name, d):
    from html import escape

    coverage = _percent(d.scored / d.attempts if d.attempts else None)
    metrics = ''
    for title, field in [('Accuracy', 'accuracy'), ('False acceptance', 'far'),
                         ('False rejection', 'frr')]:
        a, b = getattr(d.before, field), getattr(d.after, field)
        change = '—' if a is None or b is None else f'{100*(b-a):+.2f} pp'
        metrics += (f'<tr><th>{title}</th><td>{_percent(a)}</td>'
                    f'<td>{_percent(b)}</td><td>{change}</td></tr>')
    rows = ''
    for a, b, title in [(False, True, 'No match → Match'), (True, False, 'Match → No match'),
                        (True, True, 'Match → Match'), (False, False, 'No match → No match')]:
        rows += f'<tr><th>{title}</th>'
        for same in (True, False):
            count = d.transitions[same, a, b]
            style = '' if a == b or not count else ('good' if b == same else 'bad')
            rows += f'<td class="{style}">{count}</td>'
        rows += '</tr>'
    return f"""<article><h2>{escape(name)}</h2>
    <small>Accept ≥ {d.before.threshold:.4f} / 100 · rounded for display</small>
    <section><div class="good"><b>{d.corrected}</b>Errors corrected</div>
    <div class="bad"><b>{d.introduced}</b>New errors</div>
    <div><b>{coverage}</b>Coverage</div></section>
    <table><caption>Paired performance</caption>
    <thead><tr><th>Metric</th><th>Before</th><th>After</th><th>Change</th></tr></thead>
    <tbody>{metrics}</tbody></table>
    <table><caption>Decision changes</caption>
    <thead><tr><th>Before → After</th><th>Same finger</th><th>Different finger</th></tr></thead>
    <tbody>{rows}</tbody></table>
    <details><summary>{d.scored:,} of {d.attempts:,} scored · {d.attempts-d.scored} excluded</summary>
    Before only {d.skipped_before-d.skipped_both} · After only {d.skipped_after-d.skipped_both}
    · Both skipped {d.skipped_both}</details></article>"""


def render_dashboard(reports):
    """Self-contained HTML for the prepared test split. No images or identifiers."""
    cards = ''.join(_card(name, d) for name, d in reports)
    return """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>RidgeRevive | Matching Improvement</title><style>
    *{box-sizing:border-box}body{background:#f1f5f6;color:#152e3c;font:15px/1.5 system-ui;
    max-width:1200px;margin:auto;padding:3vw}header{color:#08746b;font-weight:700;letter-spacing:.12em}
    h1{font-size:clamp(26px,4vw,46px);letter-spacing:-.04em;margin:8px 0}
    h2{margin:0}small,p,footer{color:#516678}main,section{display:grid;gap:16px}
    main{grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));margin:24px 0}
    article{background:white;border:1px solid #dae4e8;padding:clamp(12px,2vw,27px);border-radius:18px}
    section{grid-template-columns:repeat(3,1fr);margin-top:22px;gap:6px;font-size:13px}
    section div{padding:10px;background:#edf3fa;border-radius:10px}
    .good{background:#dcf6eb;color:#076348}.bad{background:#fff0eb;color:#963b25}
    b{display:block;font-size:clamp(18px,2vw,26px)}table{width:100%;border-collapse:collapse;
    font-variant-numeric:tabular-nums;font-size:clamp(12px,1.2vw,15px)}
    th,td{padding:8px 3px;text-align:right;border-bottom:1px solid #e6edef}
    th:first-child,caption{text-align:left}th{font-weight:500}thead{color:#516678}
    caption{font-weight:700;margin:24px 0 4px}summary{cursor:pointer;color:#08746b;margin-top:18px}
    @media print{body{padding:0}main{grid-template-columns:1fr 1fr}article{padding:8px}}
    </style><body><header>RIDGEREVIVE / TEST SPLIT</header><h1>Matching improvement</h1>
    <p>Restoration before and after · Only pairs scored at both stages enter the metrics.
    Changes are in percentage points (pp).</p><main>""" + cards + """</main>
    <footer>Same-finger trials use the clean source of each synthetic sample.
    Restoration uses dataset damage labels and masks. A dash indicates insufficient data.
    Scores at the exact threshold count as matches.</footer></body></html>"""


if __name__ == '__main__':
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != '.html' or args.output.exists():
        parser.error('Choose a new .html filename')
    html = render_dashboard(test_reports())
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(html)
