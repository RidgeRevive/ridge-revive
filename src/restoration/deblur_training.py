"""Train ``DeblurNet`` on blurred/clean pairs of the prepared dataset.

Train subjects only. Every epoch draws new synthetic blur (mild, moderate and
severe, with random masks) on each training subject's clean prints with
``SyntheticDamageGenerator``, plus random horizontal and vertical flips, so
the network sees far more blur patterns than the fixed dataset holds. The
loss is L1 against the clean print inside the damage mask. The epoch is
chosen by mean validation PSNR inside the damage mask on the dataset's own
blurred images of the validation subjects; test subjects are not used.

    python -m src.restoration.deblur_training data/prepared/manifest.csv \\
        --output models/deblur.pt
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from src.classification import SyntheticDamageGenerator, load_grayscale, load_mask, read_manifest, split_by_subject
from src.common.contracts import DamageType, Severity
from src.restoration.blur_augment import random_blur
from src.restoration.learned_deblur import DeblurNet, input_channels, pad_to_multiple, predict

SEVERITIES = (Severity.MILD, Severity.MODERATE, Severity.SEVERE)


def clean_images(records):
    return [load_grayscale(r.path) for r in records if r.damage_type == DamageType.CLEAN]


def damaged_pairs(records, types=(DamageType.BLUR,)):
    """(damaged, clean, damage mask, damage type, severity) for the dataset's images of ``types``."""
    clean = {}
    for r in records:
        if r.damage_type == DamageType.CLEAN:
            clean[r.path.name.replace("__clean__none.png", "")] = load_grayscale(r.path)
    out = []
    for r in records:
        if r.damage_type in types:
            stem = r.path.name.replace(f"__{r.damage_type.value}__{r.severity.value}.png", "")
            image = load_grayscale(r.path)
            out.append((image, clean[stem], load_mask(r.damage_mask_path, image.shape),
                        r.damage_type, r.severity.value))
    return out


def psnr(a, b, mask):
    mse = float(np.mean((a[mask].astype(np.float64) - b[mask].astype(np.float64)) ** 2))
    return 100.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def score(model, pairs, types=(), with_severity=False):
    """Mean PSNR inside the damage mask, overall and per "type/severity"."""
    model.eval()
    per = {}
    for image, clean, mask, kind, severity in pairs:
        out = predict(model, image[None], mask[None], [kind], types,
                      [Severity(severity)], with_severity)[0]
        per.setdefault(f"{kind.value}/{severity}", []).append(psnr(out, clean, mask))
    result = {k: float(np.mean(v)) for k, v in sorted(per.items())}
    result["mean"] = float(np.mean([v for vs in per.values() for v in vs]))
    return result


def batches(cleans, rng, generator, repeats, batch_size, kinds=(DamageType.BLUR,), types=(),
            varied=False, with_severity=False):
    samples = []
    for _ in range(repeats):
        for clean in cleans:
            for kind in kinds:
                for severity in SEVERITIES:
                    if varied and kind == DamageType.BLUR and rng.random() < 0.75:
                        image, target, mask = random_blur(clean, severity, rng)
                    else:
                        s = generator.generate(clean, kind, severity)
                        image, target, mask = s.image, clean, s.damage_mask
                    # Flips only: a 90-degree turn would swap height and width.
                    flip_x, flip_y = rng.random() < 0.5, rng.random() < 0.5
                    arrays = []
                    for a in (image, target, mask.astype(np.uint8)):
                        a = a[:, ::-1] if flip_x else a
                        a = a[::-1] if flip_y else a
                        arrays.append(np.ascontiguousarray(a))
                    samples.append((arrays, kind, severity))
    order = rng.permutation(len(samples))
    for start in range(0, len(order), batch_size):
        chunk = [samples[i] for i in order[start:start + batch_size]]
        x = np.stack([input_channels(a[0], a[2], kind, types, sev, with_severity)
                      for a, kind, sev in chunk])
        clean = np.stack([pad_to_multiple(a[1]) for a, _, _ in chunk]).astype(np.float32) / 255.0
        x = torch.from_numpy(x)
        yield x, x[:, :1], torch.from_numpy(clean)[:, None], x[:, 1:2]


def train(manifest: Path, output: Path, epochs: int = 30, repeats: int = 4, batch_size: int = 16,
          width: int = 32, seed: int = 42, kinds=(DamageType.BLUR,), log=print,
          varied: bool = False, with_severity: bool = False) -> dict:
    """``varied``: 3 of 4 blur samples come from ``blur_augment.random_blur``
    (other kernels, scales, whole-image blur, noise) instead of the dataset
    generator. ``with_severity``: the severity is an extra input channel."""
    kinds = tuple(DamageType(k) for k in kinds)
    types = kinds if len(kinds) > 1 else ()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    generator = SyntheticDamageGenerator(seed)
    train_records, val_records, _ = split_by_subject(read_manifest(Path(manifest)), seed=seed)
    cleans = clean_images(train_records)
    validation = damaged_pairs(val_records, kinds)
    model = DeblurNet(width, in_channels=2 + len(types) + int(with_severity))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    best, best_state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total, count = time.time(), 0.0, 0
        for x, image, clean, mask in batches(cleans, rng, generator, repeats, batch_size, kinds, types,
                                             varied, with_severity):
            restored = image + model(x) * mask
            loss = (torch.abs(restored - clean) * mask).sum() / mask.sum().clamp(min=1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, count = total + float(loss.detach()) * len(x), count + len(x)
        scheduler.step()
        val = score(model, validation, types, with_severity)
        history.append({"epoch": epoch, "train_l1": total / count, "validation_psnr": val})
        log(f"epoch {epoch:2d} L1 {total / count:.4f} val PSNR {val['mean']:.2f} "
            + " ".join(f"{k} {v:.2f}" for k, v in val.items() if k != "mean")
            + f" {time.time() - t0:.0f}s")
        if val["mean"] > best:
            best = val["mean"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state": best_state, "width": width}
    if types:
        payload["types"] = [t.value for t in types]
    if with_severity:
        payload["severity_channel"] = True
    torch.save(payload, output)
    report = {"configuration": {"types": [k.value for k in kinds], "varied_blur": varied,
                                "severity_channel": with_severity, "epochs": epochs,
                                "repeats": repeats, "batch_size": batch_size,
                                "width": width, "seed": seed, "selection": "validation PSNR in damage mask"},
              "best_epoch": int(np.argmax([h["validation_psnr"]["mean"] for h in history]) + 1),
              "history": history}
    output.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("manifest", type=Path)
    p.add_argument("--output", type=Path, default=Path("models/deblur.pt"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--repeats", type=int, default=4, help="synthetic blurs per clean print and severity per epoch")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--types", nargs="+", default=["blur"], choices=["blur", "noise", "low_contrast"])
    p.add_argument("--varied-blur", action="store_true", help="train on varied blur (blur_augment)")
    p.add_argument("--severity-channel", action="store_true", help="give the severity as an input channel")
    a = p.parse_args(argv)
    train(a.manifest, a.output, a.epochs, a.repeats, a.batch_size, a.width, a.seed, a.types,
          varied=a.varied_blur, with_severity=a.severity_channel)


if __name__ == "__main__":
    main()
