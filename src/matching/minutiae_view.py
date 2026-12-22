"""RGB comparison for the matching UI or a local presentation export."""
import cv2
import numpy as np

from src.common.contracts import RestorationResult
from src.features.types import MinutiaType
from src.matching.comparison import compare_matching
from src.matching.matcher import ClassicalMatcher
from src.matching.ml_matcher import MLMatcher

_BACKGROUND = (16, 24, 39)
_EXCLUDED = (88, 97, 113)
_LINK = (255, 192, 67)
_WHITE = (242, 247, 255)
_MUTED = (170, 191, 212)
_END = (60, 245, 165)
_FORK = (66, 178, 255)


def _label(canvas, x, y, text, color=_WHITE, size=.55):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def _panel(image, result, x, y, width, height):
    """Fit without stretching. Keep the same source pixel map for markers and masks."""
    h, w = image.shape
    scale = min(width / w, height / h)
    cols, rows = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = x + (width - cols) // 2, y + (height - rows) // 2
    region = np.s_[top:top + rows, left:left + cols]
    try:
        valid = result.matching_mask()
    except ValueError:
        valid = np.zeros_like(image, dtype=bool)
    # Conservative downsampling: hide a pixel if any contributing area is excluded.
    visible = cv2.resize((~valid).astype(np.float32), (cols, rows),
                         interpolation=cv2.INTER_AREA) == 0
    pixels = cv2.resize(image, (cols, rows), interpolation=cv2.INTER_AREA)

    def position(point):
        return (left + int((point.x + .5) * cols / w),
                top + int((point.y + .5) * rows / h))

    return region, pixels, visible, position


def _marker(canvas, center, kind, paired, dense=False):
    x, y = center
    if dense:
        cv2.circle(canvas, center, 5, _BACKGROUND, -1, cv2.LINE_AA)
        if paired:
            cv2.circle(canvas, center, 4, _LINK, 1, cv2.LINE_AA)
        if kind == MinutiaType.ENDING:
            cv2.circle(canvas, center, 2, _END, -1, cv2.LINE_AA)
        else:
            cv2.fillConvexPoly(canvas, np.array([[x,y-3],[x+3,y],[x,y+3],[x-3,y]]),
                               _FORK, cv2.LINE_AA)
        return
    if paired:
        cv2.circle(canvas, center, 9, _BACKGROUND, 4, cv2.LINE_AA)
        cv2.circle(canvas, center, 9, _LINK, 2, cv2.LINE_AA)
    if kind == MinutiaType.ENDING:
        cv2.circle(canvas, center, 6, _BACKGROUND, -1, cv2.LINE_AA)
        cv2.circle(canvas, center, 4, _END, -1, cv2.LINE_AA)
    else:
        diamond = np.array([[x, y-6], [x+6, y], [x, y+6], [x-6, y]], np.int32)
        cv2.polylines(canvas, [diamond], True, _BACKGROUND, 3, cv2.LINE_AA)
        cv2.fillConvexPoly(canvas, diamond, _FORK, cv2.LINE_AA)


def render_minutiae(probe: RestorationResult, reference: RestorationResult,
                    matcher: ClassicalMatcher | MLMatcher | None = None) -> np.ndarray:
    """Return an RGB uint8 image. Never use the rendered pixels for matching."""
    report = compare_matching(probe, reference, matcher)
    canvas = np.full((1070, 1120, 3), _BACKGROUND, np.uint8)
    model = 'Logistic regression' if isinstance(matcher, MLMatcher) else 'Classical'
    _label(canvas, 32, 39, 'Minutiae   /   ' + model, size=.82)
    _marker(canvas, (40, 77), MinutiaType.ENDING, False)
    _label(canvas, 56, 83, 'Ending')
    _marker(canvas, (165, 77), MinutiaType.BIFURCATION, False)
    _label(canvas, 180, 83, 'Bifurcation')
    cv2.circle(canvas, (320, 77), 9, _LINK, 2, cv2.LINE_AA)
    _label(canvas, 339, 83, 'Matched pair')
    cv2.rectangle(canvas, (493, 69), (509, 85), _EXCLUDED, -1)
    _label(canvas, 520, 83, 'Excluded')
    _label(canvas, 726, 83, 'Reference uses the original image', _MUTED)
    for y, title, image, stage in (
        (150, 'Before', probe.request.image, report.before),
        (625, 'After', probe.restored, report.after),
    ):
        panels = (_panel(image, probe, 32, y, 490, 393),
                  _panel(reference.request.image, reference, 598, y, 490, 393))
        sides = (stage.features, report.reference)
        for x, name, side, panel in zip((32, 598), (title, 'Reference'), sides, panels):
            region, gray, _, _ = panel
            canvas[region] = gray[..., None]
            _label(canvas, x, y-16, name, size=.68)
            _label(canvas, x+148, y-16,
                   f'{len(side.detected)} detected   /   {side.descriptor_count} usable', _MUTED)
        match = stage.match
        paired = [set(), set()]
        links = canvas.copy()
        segments = []
        for indices in match.pairs:
            ends = []
            for i, index in enumerate(indices):
                point = sides[i].extraction.features.minutiae[index]
                paired[i].add(point)
                ends.append(panels[i][3](point))
            segments.append(ends)
        segments.sort(key=lambda ends: ends[0][1])
        for index in np.linspace(0, len(segments)-1, min(8, len(segments)), dtype=int):
            cv2.line(links, *segments[index], _LINK, 2, cv2.LINE_AA)
        cv2.addWeighted(links, .72, canvas, .28, 0, dst=canvas)
        for i, (region, _, visible, position) in enumerate(panels):
            for point in sides[i].detected:
                _marker(canvas, position(point), point.kind, point in paired[i], len(sides[i].detected) > 50)
            # Cover even lines or marker edges that cross an excluded region.
            canvas[region][~visible] = _EXCLUDED
        caption = (f'Skipped - {match.skip_reason}' if match.skipped else
                   f'{len(match.pairs)} pairs    /    Similarity {match.similarity:.2f} of 100')
        _label(canvas, 32, y+425, caption, _LINK)
        if len(segments) > 8:
            _label(canvas, 598, y+425, 'All pairs marked   /   8 links shown', _MUTED)
    return canvas


def main():
    """Export a prepared sample and its own clean source for a controlled demo."""
    import argparse
    from pathlib import Path

    from src.classification import read_manifest
    from src.common.contracts import DamageType
    from src.matching.protocol import verified_records
    from src.restoration.adaptive_restorer import AdaptiveRestorer

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('sample', help='Exact damaged image filename in the ordered manifest')
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--manifest', type=Path, default=Path('data/prepared/manifest.csv'))
    args = parser.parse_args()
    if args.output.suffix.lower() != '.png':
        parser.error('Choose a PNG output')
    model = MLMatcher.load(args.model) if args.model else None
    clean = {}
    restorer = AdaptiveRestorer()
    for record, finger, request in verified_records(read_manifest(args.manifest)):
        key = record.subject_id, finger
        if record.damage_type == DamageType.CLEAN:
            clean[key] = request
        elif record.path.name == args.sample:
            rgb = render_minutiae(restorer.restore(request), restorer.restore(clean[key]), model)
            ok, png = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError('PNG encoding failed')
            with args.output.open('xb') as stream:
                stream.write(png.tobytes())
            return
    parser.error('Damaged sample not found')


if __name__ == '__main__':
    main()
