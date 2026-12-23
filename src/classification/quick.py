"""Image-only classification for small RidgeRevive teaching samples."""
from pathlib import Path
import cv2
import numpy as np

MODEL = Path(__file__).resolve().parents[2] / "models" / "quick_v1.xml"
KINDS = ('clean', 'blur', 'noise', 'low_contrast', 'partial_missing', 'scratch')
LABELS = [('clean', 'none')] + [(k, s) for k in KINDS[1:] for s in ('mild','moderate','severe')]


def features(image):
    h, w = image.shape
    a = image.astype('f')
    lap = np.abs(cv2.Laplacian(a, -1))
    diff = np.abs(a - cv2.medianBlur(a, 3))
    span = cv2.dilate(a, None) - cv2.erode(a, None)
    vec = []
    for area in (np.s_[4:h-5,4:w-5], np.s_[h//4:3*h//4,w//4:3*w//4]):
        pixels = image[area]
        counts = np.bincount(pixels.ravel(), minlength=256) / pixels.size
        vec.extend(counts)
        vec.extend(np.sort(counts)[-8:])
        for x in (lap, diff, span, np.minimum(a,255-a)):
            v = x[area]
            vec.extend(np.percentile(v,[5,10,25,50,75,90,95]))
            for size in (7,15):
                local = cv2.blur(v,(size,size))
                vec.extend(np.percentile(local,[1,5,20,80,95,99]))
        for k in (0,255):
            binary = (pixels==k).astype('uint8')
            for size in (3,9,17):
                vec.append(cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                                           np.ones((1,size),'uint8')).mean())
    return np.asarray(vec, 'f')


def classify(model, image):
    ids, counts = model.getVotes(features(image)[None], 0)
    idx = int(counts.argmax())
    return (*LABELS[int(ids[idx])], float(counts[idx]/counts.sum()))
