"""Train the five-channel localizer on the single-damage prepared manifest."""
import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np

from src.common.contracts import DamageType
from .dataset import load_grayscale, load_mask, read_manifest, split_by_subject
from .localizer import CHANNELS, SIZE, UNSAFE, build_localizer


def sample(record):
    """Only explicitly clean records may have no damage annotation."""
    image = load_grayscale(record.path)
    target = np.zeros((len(CHANNELS), SIZE, SIZE), dtype=np.float32)
    if record.damage_type == DamageType.CLEAN:
        if record.damage_mask_path or record.exclusion_mask_path:
            raise ValueError(f"Unexpected clean annotation: {record.path}")
    else:
        if not record.damage_mask_path:
            raise ValueError(f"Missing damage annotation: {record.path}")
        mask = load_mask(record.damage_mask_path, image.shape)
        if not mask.any():
            raise ValueError(f"Empty damage annotation: {record.path}")
        # Exclusions here are supervised unsafe pixels, never matcher inputs.
        # A single label cannot identify additional unsafe regions.
        if record.damage_type in UNSAFE and not record.exclusion_mask_path:
            raise ValueError(f"Missing unsafe exclusion: {record.path}")
        if record.exclusion_mask_path:
            excluded = load_mask(record.exclusion_mask_path, image.shape)
            expected = mask if record.damage_type in UNSAFE else np.zeros_like(mask)
            if not np.array_equal(excluded, expected):
                raise ValueError(f"Ambiguous exclusion annotation: {record.path}")
        # Preserve even thin scratches with positive area in a target cell.
        resized = cv2.resize(mask.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        target[CHANNELS.index(record.damage_type.value)] = resized > 0
    pixels = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return pixels[None].astype(np.float32) / 255, target


class Samples:
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return sample(self.records[index])


def epoch(model, batches, device, thresholds, optimizer=None):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    model.train(optimizer is not None)
    cutoff = torch.tensor(thresholds, device=device).view(1, -1, 1, 1)
    totals = np.zeros((3, len(CHANNELS)), dtype=np.int64)
    loss_sum = 0.0
    axes = (0, 2, 3)
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in batches:
            images, labels = images.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            probs = logits.sigmoid()
            dice = (2 * (probs * labels).sum(axes) + 1) / (
                probs.sum(axes) + labels.sum(axes) + 1)
            loss = binary_cross_entropy_with_logits(logits, labels) + 1 - dice.mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite localization loss")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(images)
            pred, truth = probs.detach() >= cutoff, labels.bool()
            totals += torch.stack([(pred & truth).sum(axes), pred.sum(axes),
                                   truth.sum(axes)]).cpu().numpy()

    def ratio(a, b):
        return float(a / b) if b else None

    scores = {}
    for name, (tp, predicted, actual) in zip(CHANNELS, totals.T):
        scores[name] = dict(dice=ratio(2 * tp, predicted + actual),
                            iou=ratio(tp, predicted + actual - tp),
                            precision=ratio(tp, predicted), recall=ratio(tp, actual),
                            false_negative_rate=ratio(actual - tp, actual))
    values = [s["dice"] for s in scores.values() if s["dice"] is not None]
    return dict(loss=loss_sum / len(batches.dataset), classes=scores,
                macro_dice=sum(values) / len(values) if values else None)


def train(manifest, output, *, epochs=12, batch_size=32, seed=42, device="cpu", early_stopping=True):
    import torch
    from torch.utils.data import DataLoader

    if epochs < 1 or batch_size < 1:
        raise ValueError("Expected positive epochs and batch size")
    output = Path(output)
    report = output.with_suffix(".metrics.json")
    if output.suffix != ".pt" or output.exists() or report.exists():
        raise ValueError("Choose a new .pt path and unused .metrics.json path")
    splits = split_by_subject(read_manifest(Path(manifest)), seed=seed)
    for records in splits:
        if not set(CHANNELS).issubset({r.damage_type.value for r in records}):
            raise ValueError("Each split must contain all five damage classes")
    torch.manual_seed(seed)
    train_set, validation, test = [
        DataLoader(Samples(records), batch_size=batch_size, shuffle=i == 0,
                   generator=torch.Generator().manual_seed(seed))
        for i, records in enumerate(splits)]
    model = build_localizer().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2)
    history = []
    best_score = -1
    for index in range(1, epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        training = epoch(model, train_set, device, [0.5], optimizer)
        valid = epoch(model, validation, device, [0.5])
        score = valid["macro_dice"]
        history.append(dict(epoch=index, learning_rate=lr, train=training, validation=valid))
        print(f"Epoch {index} validation macro Dice {score:.5f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, index
            best = copy.deepcopy(model.state_dict())
        scheduler.step(score)
        if early_stopping and index - best_epoch >= 4:
            break

    model.load_state_dict(best)
    # Fixed deployment cutoffs from the existing handoff, never fitted on test.
    config = dict(image_size=SIZE, localization_classes=list(CHANNELS), threshold=0.35,
                  unsafe_exclusion_threshold=0.10, seed=seed, batch_size=batch_size,
                  requested_epochs=epochs, best_epoch=best_epoch,
                  early_stopping=early_stopping, completed_epochs=len(history))
    cutoffs = [config["unsafe_exclusion_threshold"] if DamageType(c) in UNSAFE
               else config["threshold"] for c in CHANNELS]
    metrics = dict(configuration=config, split_sizes=list(map(len, splits)),
                   history=history, test=epoch(model, test, device, cutoffs))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        torch.save(dict(config, model_state=model.cpu().state_dict()), stream)
    with report.open("x", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, allow_nan=False)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-early-stopping", dest="early_stopping", action="store_false")
    result = train(**vars(parser.parse_args()))
    print("Test macro Dice", result["test"]["macro_dice"])
