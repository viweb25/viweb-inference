"""Box overlap and per-class NMS for detectors without built-in post-processing.

Only numpy is needed. Boxes are (x1, y1, x2, y2) in pixels.
"""

import numpy as np


def box_iou(a, b):
    """(N, M) intersection over union of two box arrays."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    left = np.maximum(a[:, None, :2], b[None, :, :2])
    right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.clip(right - left, 0, None).prod(axis=2)
    area_a = np.clip(a[:, 2:] - a[:, :2], 0, None).prod(axis=1)
    area_b = np.clip(b[:, 2:] - b[:, :2], 0, None).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - overlap
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)


def class_nms(boxes, scores, labels, iou=0.5):
    """Indices kept by per-class non-maximum suppression, best score first.

    A box is dropped when it overlaps a better box of the same class by more than ``iou``.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    labels = np.asarray(labels)
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        overlap = box_iou(boxes[best], boxes[rest])[0]
        order = rest[(labels[rest] != labels[best]) | (overlap <= iou)]
    return np.array(keep, dtype=np.int64)

