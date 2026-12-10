"""Instance prompt and mask checks shared by first-frame and video adapters."""
from __future__ import annotations

import cv2
import numpy as np


def contour_mask(row, shape):
    mask = np.zeros(shape[:2], np.uint8)
    contours = [np.rint(c).astype(np.int32) for c in row.get('contours_px', [])]
    if contours:
        cv2.fillPoly(mask, contours, 1)
    return mask.astype(bool)


def mask_summary(mask):
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return None
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(distance), distance.shape)
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    return {'bbox_px': [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())],
            'seed_px': [int(x), int(y)], 'mask_area_px': int(mask.sum()),
            'contours_px': [c.reshape(-1, 2).tolist() for c in contours]}


def prompt_quality(mask, row):
    """Require the intended instance's seed, bounded extent and complete body."""
    summary = mask_summary(mask)
    if summary is None:
        return False, {'reason': 'empty_mask'}
    a, b, c, d = np.asarray(row['bbox_px'], float)
    x, y = np.rint(row['seed_px']).astype(int)
    seed_inside = 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and bool(mask[y, x])
    yy, xx = np.nonzero(mask)
    inside = float(np.mean((xx >= a-2) & (xx <= c+2) & (yy >= b-2) & (yy <= d+2)))
    expected = np.maximum([c-a, d-b], 1.)
    box = summary['bbox_px']
    extent = (np.asarray(box[2:]) - box[:2]) / expected
    area_reference = row.get('segmentation_review', {}).get('mask_area_px', .25 * np.prod(expected))
    complete = bool(np.all(extent >= .60) and np.all(extent <= 1.60)
                    and summary['mask_area_px'] >= max(8., .50 * area_reference))
    ok = seed_inside and inside >= .70 and complete
    return ok, {'seed_inside': seed_inside, 'inside_fraction': inside,
                'extent_ratio': extent.tolist(), 'complete': complete,
                'reason': 'verified' if ok else 'incomplete_or_conflicting_instance'}


def overlap(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def prompt_points(row, others=()):
    points = [row['seed_px']]
    labels = [1]
    a, b, c, d = row['bbox_px']
    for other in others:
        x, y = other['seed_px']
        if not (a <= x <= c and b <= y <= d):
            points.append([x, y]); labels.append(0)
    return np.asarray(points, np.float32), np.asarray(labels, np.int32)
