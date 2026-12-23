"""Train the optional local one-click classifier. No raw images in the model."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from src.classification.dataset import read_manifest, split_by_subject, load_grayscale
from src.classification.quick import LABELS, MODEL, features


def train(root, output):
    records = split_by_subject(read_manifest(root/'manifest.csv'))[0]
    x = np.stack([features(load_grayscale(r.path)) for r in records])
    y = np.array([LABELS.index((r.damage_type.value,r.severity.value)) for r in records],np.int32)
    cv2.setRNGSeed(42)
    model = cv2.ml.RTrees_create()
    model.setMaxDepth(20)
    model.setMinSampleCount(3)
    model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 96, 0))
    if not model.train(x,cv2.ml.ROW_SAMPLE,y):
        raise RuntimeError('Training failed')
    output.parent.mkdir(parents=True,exist_ok=True)
    model.save(str(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--output',type=Path,default=MODEL)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused model path")
    train(args.root.expanduser(), args.output)
