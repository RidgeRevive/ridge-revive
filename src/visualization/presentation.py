"""Presentation figures for the quality and visualization results (Person 5).

Inputs are files the existing experiments already write; nothing is
re-measured here except the example heatmaps:

* ``raw.csv`` from ``python -m src.visualization.experiments`` (A = damaged
  input, "before"; C = adaptive restoration, "after"). Quality scores of all
  methods share one verified area; ``score_damage`` is the same score inside
  the damaged pixels, where restoration changes the image. PSNR and SSIM are
  measured against the clean source inside the damaged pixels.
* ``trials.csv`` from Person 4's ``src.matching.quality_relationship``.

Figures (PNG, written to ``--out``):

1. ``before_after_quality.png``          damage-region score, A vs C, per type and severity
2. ``quality_improvement_by_type.png``   C - A for score, PSNR and SSIM per damage type
3. ``quality_improvement_by_severity.png`` the same per severity
4. ``heatmap_comparison.png``            quality heatmaps (one shared scale) next to the damage heatmap
5. ``quality_vs_matching.png``           quality change vs similarity change (Person 4's trials)

Scratch and partial-missing damage is excluded from matching by contract, so
it has no damaged pixels left to score; the figures say so instead of
showing a number.

    python -m src.visualization.presentation --raw results/raw.csv \\
        --trials results/quality_relationship/trials.csv --data data/prepared --out results/presentation
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from src.visualization.experiments import (DAMAGE_ORDER, FIDELITY_TYPES, SEVERITY_ORDER,
                                           build_request, load_manifest, method_c, read_csv)

BEFORE, AFTER = "A", "C"
BEFORE_COLOR, AFTER_COLOR = "#8c929b", "#257de0"
TYPE_COLORS = {"blur": "#257de0", "noise": "#f47230", "low_contrast": "#00b894"}
INK, INK_2, GRID = "#191919", "#666666", "#e3e3e3"
EXCLUDED_TYPES = ("scratch", "partial_missing")
DELTA_METRICS = (("score_damage", "Quality score change\n(damaged region, points)"),
                 ("psnr", "PSNR change (dB)"),
                 ("ssim", "SSIM change"))


def _label(name: str) -> str:
    return name.replace("_", " ")


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def mean_ci(values: Sequence[float]) -> tuple[float, float, int]:
    """Mean, 95% normal-approximation half-width and n (NaNs dropped)."""
    v = np.array([x for x in values if not math.isnan(x)], float)
    if not v.size:
        return math.nan, math.nan, 0
    half = 1.96 * v.std(ddof=1) / math.sqrt(v.size) if v.size > 1 else 0.0
    return float(v.mean()), float(half), int(v.size)


def paired_deltas(rows: Sequence[dict], metric: str, before: str = BEFORE,
                  after: str = AFTER) -> dict[tuple[str, str], list[float]]:
    """after - before per image, grouped by (damage type, severity).

    Only images where both methods have a value count, so before and after
    always describe the same pixels of the same images.
    """
    by_image: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        by_image[(r["damage_type"], r["severity"], r["image_id"])][r["method"]] = r[metric]
    out: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (t, s, _), values in by_image.items():
        a, b = values.get(before), values.get(after)
        if a is None or b is None or math.isnan(a) or math.isnan(b):
            continue
        out[(t, s)].append(b - a)
    return out


def coverage_by_type(rows: Sequence[dict]) -> dict[str, float]:
    cov = defaultdict(list)
    for r in rows:
        if r["method"] == AFTER:
            cov[r["damage_type"]].append(r["method_coverage"])
    return {t: float(np.mean(v)) for t, v in cov.items()}


# ---------------------------------------------------------------------------
# 1. Before vs after
# ---------------------------------------------------------------------------

def plot_before_after(rows: Sequence[dict]) -> Figure:
    """Dumbbell chart: mean damage-region quality score before (A) and after (C)."""
    fig = Figure(figsize=(8.6, 5.6), layout="constrained")
    ax = fig.subplots()
    labels, y = [], 0
    for t in FIDELITY_TYPES:
        for s in SEVERITY_ORDER:
            sel = {m: mean_ci(r["score_damage"] for r in rows if r["damage_type"] == t
                              and r["severity"] == s and r["method"] == m)
                   for m in (BEFORE, AFTER)}
            (b, bh, n), (a, ah, _) = sel[BEFORE], sel[AFTER]
            if n:
                ax.plot([b, a], [y, y], color=GRID, lw=3, solid_capstyle="round", zorder=1)
                ax.errorbar(b, y, xerr=bh, fmt="o", ms=8, color=BEFORE_COLOR, ecolor=BEFORE_COLOR,
                            mec="white", mew=1.5, zorder=3, label="Before (damaged input)" if y == 0 else None)
                ax.errorbar(a, y, xerr=ah, fmt="o", ms=8, color=AFTER_COLOR, ecolor=AFTER_COLOR,
                            mec="white", mew=1.5, zorder=4, label="After (adaptive restoration)" if y == 0 else None)
                ax.annotate(f"{a - b:+.1f}", (max(a, b), y), xytext=(10, 0), textcoords="offset points",
                            va="center", fontsize=9, color=INK)
            labels.append(f"{_label(t)} · {s}")
            y += 1
        y += 0.6
    ticks = [i + 0.6 * (i // 3) for i in range(len(labels))]
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Quality score in the damaged region (0-100), mean ± 95% CI", color=INK)
    ax.set_xlim(0, 105)
    _style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower left", frameon=False, fontsize=9)
    cov = coverage_by_type(rows)
    note = "; ".join(f"{_label(t)}: excluded from matching, no damaged pixels left to score "
                     f"(verified coverage {cov.get(t, math.nan):.0%})" for t in EXCLUDED_TYPES)
    fig.suptitle("Image quality before vs after restoration", fontsize=14, color=INK, x=0.02, ha="left")
    fig.text(0.02, -0.02, "Same verified pixels for before and after. " + note,
             fontsize=8, color=INK_2, ha="left", va="top", wrap=True)
    return fig


# ---------------------------------------------------------------------------
# 2-3. Improvement by damage type / severity
# ---------------------------------------------------------------------------

def _delta_panels(rows, groups, group_of, title: str) -> Figure:
    fig = Figure(figsize=(11, 3.9), layout="constrained")
    axes = fig.subplots(1, len(DELTA_METRICS))
    for ax, (metric, ylabel) in zip(axes, DELTA_METRICS):
        deltas = paired_deltas(rows, metric)
        x = np.arange(len(groups))
        series = list(TYPE_COLORS) if group_of == "severity" else [None]
        width = 0.8 / len(series)
        for j, t in enumerate(series):
            stats = []
            for g in groups:
                vals = [v for (dt, sev), vs in deltas.items() for v in vs
                        if (dt == g if group_of == "type" else (sev == g and dt == t))]
                stats.append(mean_ci(vals))
            offset = (j - (len(series) - 1) / 2) * width
            colors = ([TYPE_COLORS[g] for g in groups] if group_of == "type" else TYPE_COLORS[t])
            ax.bar(x + offset, [s[0] for s in stats], width * 0.92, yerr=[s[1] for s in stats],
                   color=colors, ecolor=INK_2, capsize=3, label=_label(t) if t else None)
        ax.axhline(0, color=INK_2, lw=1)
        ax.set_xticks(x, [_label(g) for g in groups])
        ax.set_title(ylabel, fontsize=10, color=INK, loc="left")
        _style(ax)
    if group_of == "severity":
        axes[0].legend(frameon=False, fontsize=9, title="damage type", title_fontsize=9)
    fig.suptitle(title, fontsize=14, color=INK, x=0.01, ha="left")
    fig.text(0.01, -0.03, "After (adaptive restoration) minus before (damaged input), paired per image, "
             "mean ± 95% CI. PSNR and SSIM against the clean source inside the damaged pixels. "
             "Scratch and partial missing are excluded from matching and not scored.",
             fontsize=8, color=INK_2, ha="left", va="top")
    return fig


def plot_improvement_by_type(rows: Sequence[dict]) -> Figure:
    return _delta_panels(rows, FIDELITY_TYPES, "type", "Quality improvement by damage type")


def plot_improvement_by_severity(rows: Sequence[dict]) -> Figure:
    return _delta_panels(rows, SEVERITY_ORDER, "severity", "Quality improvement by severity")


# ---------------------------------------------------------------------------
# 4. Heatmap comparison
# ---------------------------------------------------------------------------

def plot_heatmap_comparison(samples, block: int = 8) -> Figure:
    """Rows: one sample each. Columns: input, quality before, quality after, damage.

    The two quality columns share one color scale (ridge clarity 0-1) and
    one verified area. The damage column is drawn from the damage mask only.
    """
    from src.visualization.damage_heatmap import damage_heatmap
    from src.visualization.experiments import _read
    from src.visualization.heatmap import METRIC_LABELS, block_scores, overlay

    fig = Figure(figsize=(10, 2.75 * len(samples) + 0.9), layout="constrained")
    axes = np.atleast_2d(fig.subplots(len(samples), 4))
    titles = ("Damaged input", "Quality heatmap: before", "Quality heatmap: after",
              "Damage heatmap (AI localization mask)")
    for i, (row, sample) in enumerate(zip(axes, samples)):
        image = _read(sample.image_path)
        request = build_request(sample, image)
        result = method_c(request)
        eligible = ~result.exclusion_mask  # one verified area for before and after
        damage = request.damage_mask if request.damage_mask is not None else np.zeros(image.shape, bool)
        s_before, _ = block_scores(image, eligible, block)
        s_after, _ = block_scores(result.restored, eligible, block)
        panels = (np.dstack([image] * 3), overlay(image, s_before, block),
                  overlay(result.restored, s_after, block),
                  damage_heatmap(image, damage, result.exclusion_mask))
        for ax, panel, title in zip(row, panels, titles):
            ax.imshow(panel, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=9, color=INK)
        for ax, s in ((row[1], s_before), (row[2], s_after)):
            valid = s[~np.isnan(s)]
            ax.set_xlabel(f"mean clarity {valid.mean():.2f}" if valid.size else "not scored",
                          fontsize=8, color=INK_2)
        row[0].set_ylabel(f"{_label(sample.damage_type)}\n{sample.severity}", fontsize=9, color=INK)
    fig.colorbar(ScalarMappable(Normalize(0, 1), colormaps["RdYlGn"]), ax=axes[:, 1:3],
                 location="bottom", shrink=0.8, label=METRIC_LABELS["clarity"])
    fig.colorbar(ScalarMappable(Normalize(0, 1), colormaps["YlOrRd"]), ax=axes[:, 3],
                 location="bottom", shrink=0.9, label="Share of damaged pixels nearby\n(cyan = excluded)")
    fig.suptitle("Quality heatmap vs damage heatmap", fontsize=14, color=INK, x=0.01, ha="left")
    return fig


def heatmap_examples(data: Path, pick: Sequence[tuple[str, str]] = (
        ("blur", "mild"), ("noise", "severe"), ("low_contrast", "severe"),
        ("partial_missing", "moderate"))) -> list:
    """First sample of each (type, severity) from the test subjects (7, 10, 17, 21)."""
    samples = [s for s in load_manifest(data) if s.subject_id in {"7", "10", "17", "21"}]
    chosen = []
    for t, s in pick:
        match = next((x for x in samples if x.damage_type == t and x.severity == s), None)
        if match is not None:
            chosen.append(match)
    return chosen


# ---------------------------------------------------------------------------
# 5. Quality vs matching (Person 4's trials)
# ---------------------------------------------------------------------------

def read_trials(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("quality_delta", "before", "after", "similarity_delta", "threshold"):
            r[k] = float(r[k]) if r.get(k) not in (None, "", "None") else math.nan
    return rows


def plot_quality_vs_matching(trials: Sequence[dict],
                             models: Sequence[str] = ("Classical", "Logistic")) -> Figure:
    """Genuine pairs: quality change vs similarity change, one row per matcher."""
    fig = Figure(figsize=(13, 3.3 * len(models) + 0.4), layout="constrained")
    axes = np.atleast_2d(fig.subplots(len(models), len(DAMAGE_ORDER), sharey="row"))
    for row, model in zip(axes, models):
        same = [r for r in trials if r["pair"] == "Same" and r["model"] == model]
        for ax, t in zip(row, DAMAGE_ORDER):
            group = [r for r in same if r["damage"] == t]
            valid = [r for r in group if not r["skipped"]]
            x = np.array([r["quality_delta"] for r in valid])
            y = np.array([r["similarity_delta"] for r in valid])
            flips = [r for r in valid
                     if (r["before"] >= r["threshold"]) != (r["after"] >= r["threshold"])]
            ax.axhline(0, color=GRID, lw=1), ax.axvline(0, color=GRID, lw=1)
            ax.scatter(x, y, s=16, color=AFTER_COLOR, alpha=0.5, lw=0)
            ax.scatter([r["quality_delta"] for r in flips], [r["similarity_delta"] for r in flips],
                       s=70, facecolors="none", edgecolors="#f47230", lw=1.8)
            r = (np.corrcoef(x, y)[0, 1] if len(x) > 2 and np.ptp(x) and np.ptp(y) else math.nan)
            head = f"{model} · {_label(t)}"
            if t in EXCLUDED_TYPES:
                detail = "not restored"
            elif math.isnan(r):
                detail = "r n/a"
            else:
                detail = f"r = {r:+.2f}"
            ax.set_title(f"{head}\n{detail}   scored {len(valid)}/{len(group)}",
                         fontsize=9, color=INK, loc="left")
            ax.set_xlabel("Quality score change", fontsize=9, color=INK)
            _style(ax)
        row[0].set_ylabel("Similarity change", fontsize=9, color=INK)
    fig.suptitle("Quality improvement vs matching improvement (genuine pairs)", fontsize=14,
                 color=INK, x=0.01, ha="left")
    fig.text(0.01, -0.02, "Data: Person 4's quality_relationship trials on the test subjects. "
             "Orange rings: the match decision changed. Logistic similarity is close to 0 or 100, "
             "so its changes are jumps. Unscored probes have no verified matching area.",
             fontsize=8, color=INK_2, ha="left", va="top")
    return fig


def matching_summary(trials: Sequence[dict]) -> list[dict]:
    """Per model and damage type: Pearson r and decision changes (genuine pairs)."""
    out = []
    for model in sorted({r["model"] for r in trials}):
        for t in ("all", *DAMAGE_ORDER):
            group = [r for r in trials if r["pair"] == "Same" and r["model"] == model
                     and (t == "all" or r["damage"] == t)]
            valid = [r for r in group if not r["skipped"]]
            x = np.array([r["quality_delta"] for r in valid])
            y = np.array([r["similarity_delta"] for r in valid])
            corr = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.ptp(x) and np.ptp(y) else math.nan
            changes = [int(r["after"] >= r["threshold"]) - int(r["before"] >= r["threshold"]) for r in valid]
            out.append({"model": model, "damage": t, "probes": len(group), "scored": len(valid),
                        "pearson": corr, "to_match": changes.count(1), "to_no_match": changes.count(-1),
                        "mean_quality_delta": float(x.mean()) if len(x) else math.nan,
                        "mean_similarity_delta": float(y.mean()) if len(y) else math.nan})
    return out


def improvement_table(rows: Sequence[dict]) -> list[dict]:
    """C - A per damage type and severity for every paired metric."""
    metrics = ("score", "score_damage", "psnr", "ssim", "ridge_clarity_damage", "contrast_damage",
               "sharpness_damage", "noise_sigma_damage")
    deltas = {m: paired_deltas(rows, m) for m in metrics}
    out = []
    for t in DAMAGE_ORDER:
        for s in SEVERITY_ORDER:
            row = {"damage_type": t, "severity": s}
            for m in metrics:
                mean, half, n = mean_ci(deltas[m].get((t, s), []))
                row[f"{m}_delta"], row[f"{m}_ci95"], row[f"{m}_n"] = mean, half, n
            out.append(row)
    return out


def _write(rows: Sequence[dict], path: Path) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--raw", type=Path, required=True, help="raw.csv from src.visualization.experiments")
    p.add_argument("--trials", type=Path, help="trials.csv from src.matching.quality_relationship")
    p.add_argument("--data", type=Path, help="prepared dataset folder (for the heatmap examples)")
    p.add_argument("--out", type=Path, default=Path("results/presentation"))
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = read_csv(a.raw)
    plot_before_after(rows).savefig(a.out / "before_after_quality.png", dpi=200, bbox_inches="tight")
    plot_improvement_by_type(rows).savefig(a.out / "quality_improvement_by_type.png", dpi=200,
                                           bbox_inches="tight")
    plot_improvement_by_severity(rows).savefig(a.out / "quality_improvement_by_severity.png", dpi=200,
                                               bbox_inches="tight")
    _write(improvement_table(rows), a.out / "quality_improvement.csv")
    if a.data:
        plot_heatmap_comparison(heatmap_examples(a.data)).savefig(
            a.out / "heatmap_comparison.png", dpi=200, bbox_inches="tight")
    if a.trials:
        trials = read_trials(a.trials)
        plot_quality_vs_matching(trials).savefig(a.out / "quality_vs_matching.png", dpi=200,
                                                 bbox_inches="tight")
        _write(matching_summary(trials), a.out / "quality_vs_matching.csv")
    print(f"figures in {a.out}/")


if __name__ == "__main__":
    main()
