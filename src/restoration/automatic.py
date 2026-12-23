"""One-click preview on small, synthetically damaged fingerprints.

No filenames, paired masks, clean references or matching data enter inference.
The ellipse prior comes from the three scales in SyntheticDamageGenerator.
"""
import cv2
import numpy as np

LEVELS = ('mild', 'moderate', 'severe')


def localize(image, level):
    h, w = image.shape
    idx = LEVELS.index(level)
    scale = (.18, .28, .40)[idx]
    axes = int(w*scale), int(h*scale)
    radius = max(axes)+2
    a = image.astype('f')
    # Smooth interior pairs support blur. Strong jumps support its boundary.
    limit = (55, 23, 11)[idx]
    terms = []
    for axis in (0, 1):
        diff = np.abs(np.diff(a, axis=axis, append=a.take([-1], axis)))
        terms.append(1 - np.minimum((diff/limit)**2, 12))
    # Search centers only in the middle third. Padding handles clipped ellipses.
    x0,y0 = w//3,h//3
    pad = lambda t: np.pad(t, radius)[y0:2*h//3+2*radius+1,x0:2*w//3+2*radius+1]
    maps = [pad(t) for t in terms]
    best = -np.inf
    for angle in range(180):
        disk = np.zeros((2*radius+1,)*2,'f')
        cv2.ellipse(disk,(radius,radius),axes,angle,0,360,1,-1)
        kernels = []
        for axis in (0, 1):
            adjacent = np.roll(disk, -1, axis)
            kernel = disk * adjacent
            # Mild blur retains strong gradients even inside the ellipse.
            if level != "mild":
                kernel -= 1.5 * np.abs(disk - adjacent)
            kernels.append(kernel)
        scores = sum(cv2.matchTemplate(t,k,cv2.TM_CCORR) for t,k in zip(maps,kernels))
        _,value,_,(x,y) = cv2.minMaxLoc(scores)
        if value > best:
            best = value
            center = x+x0,y+y0
            orientation = angle
    mask = np.zeros_like(image)
    cv2.ellipse(mask,center,axes,orientation,0,360,1,-1)
    return mask.astype(bool)


def restore_preview(model, image):
    """Return label, level, vote fraction, optional region and preview only."""
    from src.classification.quick import classify
    from src.common.contracts import DamageType, Severity, RestorationRequest
    from src.restoration.ridge_reconstruction import deblur, likely_missing

    if image.shape != (103,96) or image.dtype != np.uint8 or np.ptp(image) < 32:
        raise ValueError("Fix Blur needs a 96 × 103 grayscale print with visible ridges.")
    kind, level, vote = classify(model,image)
    if vote < .40 or kind != 'blur':
        return kind,level,vote,None,image.copy()
    mask = localize(image,level)
    req = RestorationRequest(image, DamageType.BLUR, Severity(level), mask, np.zeros_like(mask))
    if likely_missing(req):
        return kind, level, vote, None, image.copy()
    return kind, level, vote, mask, deblur(req)
