"""Classification and localization report for the held-out test subjects.

Recomputes the damage and severity confusion matrices with the inference
adapter the application uses (``TorchDamageClassifier``), so the severity
rule of the app applies: clean is always ``none`` and a damaged prediction
picks among mild, moderate and severe. Per-class precision, recall and F1
come from ``classification_metrics``. Localizer numbers are read from the
metrics file its training wrote (test subjects, thresholds chosen on
validation).

    python -m src.classification.report --classifier models/damage_classifier.pt \\
        --localizer-metrics models/damage_localizer.metrics.json --out results/classification_report

Outputs (keep them local): ``report.md``, ``damage_confusion.png``,
``severity_confusion.png`` and ``report.json``.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from src.classification.dataset import DatasetRecord, load_grayscale, read_manifest, split_by_subject
from src.classification.metrics import classification_metrics
from src.common.contracts import DamageType, Severity

DAMAGE_LABELS = tuple(d.value for d in DamageType)
SEVERITY_LABELS = tuple(s.value for s in Severity)
LOCALIZED = ("blur", "noise", "low_contrast", "scratch", "partial_missing")


def confusion(pairs: Iterable[tuple[str, str]], labels: Sequence[str]) -> np.ndarray:
    """Rows are true labels, columns predicted labels."""
    index = {name: i for i, name in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), int)
    for true, predicted in pairs:
        matrix[index[true], index[predicted]] += 1
    return matrix


def evaluate(predict: Callable, records: Sequence[DatasetRecord]) -> tuple[np.ndarray, np.ndarray]:
    """Damage and severity confusion matrices for ``predict(image) -> DamagePrediction``."""
    damage, severity = [], []
    for record in records:
        prediction = predict(load_grayscale(record.path))
        damage.append((record.damage_type.value, prediction.damage_type.value))
        severity.append((record.severity.value, prediction.severity.value))
    return confusion(damage, DAMAGE_LABELS), confusion(severity, SEVERITY_LABELS)


def per_class(matrix: np.ndarray, labels: Sequence[str]) -> dict:
    """Accuracy, macro scores and per-class precision/recall/F1/support."""
    true = np.repeat(np.arange(len(labels)), matrix.sum(axis=1))
    predicted = np.concatenate([np.repeat(np.arange(len(labels)), row) for row in matrix])
    m = classification_metrics(true, predicted, len(labels))
    return {
        "accuracy": float(m.accuracy), "macro_precision": float(m.macro_precision),
        "macro_recall": float(m.macro_recall), "macro_f1": float(m.macro_f1),
        "classes": [{"label": name, "precision": float(m.precision[i]), "recall": float(m.recall[i]),
                     "f1": float(m.f1[i]), "support": int(matrix[i].sum())}
                    for i, name in enumerate(labels)],
        "confusion_matrix": matrix.tolist(),
    }


def confusion_figure(matrix: np.ndarray, labels: Sequence[str], title: str) -> Figure:
    """Row-normalized confusion matrix (recall per true class) with counts."""
    rows = matrix.sum(axis=1, keepdims=True)
    share = np.divide(matrix, rows, out=np.zeros(matrix.shape, float), where=rows != 0)
    size = 1.0 + 0.85 * len(labels)
    fig = Figure(figsize=(size + 1.2, size), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    names = [name.replace("_", " ") for name in labels]
    ax.set_xticks(range(len(labels)), names, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{matrix[i, j]}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if share[i, j] > 0.55 else "#191919")
    fig.colorbar(image, ax=ax, shrink=0.8, label="Share of the true class")
    ax.set_title(title, loc="left")
    return fig


def localizer_table(metrics: dict, split: str = "test") -> list[dict]:
    rows = []
    per = metrics[split]["per_class"]
    for name in LOCALIZED:
        if name in per:
            rows.append({"damage": name, **{k: float(v) for k, v in per[name].items()}})
    return rows


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def markdown(damage: dict, severity: dict, localizer: list[dict] | None, n: int) -> str:
    out = [f"Test subjects, {n} images.", "",
           f"Damage type: accuracy {_pct(damage['accuracy'])}, macro precision "
           f"{_pct(damage['macro_precision'])}, macro recall {_pct(damage['macro_recall'])}, "
           f"macro F1 {_pct(damage['macro_f1'])}.", "",
           "| Damage | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    out += [f"| {c['label'].replace('_', ' ')} | {_pct(c['precision'])} | {_pct(c['recall'])} | "
            f"{_pct(c['f1'])} | {c['support']} |" for c in damage["classes"]]
    out += ["", f"Severity: accuracy {_pct(severity['accuracy'])}, macro F1 {_pct(severity['macro_f1'])}.", "",
            "| Severity | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    out += [f"| {c['label']} | {_pct(c['precision'])} | {_pct(c['recall'])} | {_pct(c['f1'])} | "
            f"{c['support']} |" for c in severity["classes"]]
    if localizer:
        out += ["", "| Localized damage | IoU | Dice | Pixel precision | Pixel recall |",
                "|---|---|---|---|---|"]
        out += [f"| {r['damage'].replace('_', ' ')} | {r['iou']:.3f} | {r['dice']:.3f} | "
                f"{_pct(r['pixel_precision'])} | {_pct(r['pixel_recall'])} |" for r in localizer]
    return "\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    from src.classification.inference import TorchDamageClassifier

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--classifier", type=Path, default=Path("models/damage_classifier.pt"))
    p.add_argument("--localizer-metrics", type=Path)
    p.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.csv"))
    p.add_argument("--out", type=Path, default=Path("results/classification_report"))
    a = p.parse_args(argv)
    _, _, test = split_by_subject(read_manifest(a.manifest), seed=42)
    classifier = TorchDamageClassifier(a.classifier)
    damage_cm, severity_cm = evaluate(classifier.predict, test)
    damage, severity = per_class(damage_cm, DAMAGE_LABELS), per_class(severity_cm, SEVERITY_LABELS)
    localizer = (localizer_table(json.loads(a.localizer_metrics.read_text()))
                 if a.localizer_metrics else None)
    a.out.mkdir(parents=True, exist_ok=True)
    confusion_figure(damage_cm, DAMAGE_LABELS, "Damage type (test subjects)").savefig(
        a.out / "damage_confusion.png", dpi=200)
    confusion_figure(severity_cm, SEVERITY_LABELS, "Severity (test subjects)").savefig(
        a.out / "severity_confusion.png", dpi=200)
    text = markdown(damage, severity, localizer, len(test))
    (a.out / "report.md").write_text(text)
    (a.out / "report.json").write_text(json.dumps(
        {"damage": damage, "severity": severity, "localizer": localizer}, indent=2))
    print(text)


if __name__ == "__main__":
    main()
