"""Box overlap, per-class NMS and COCO-style mAP for detectors without a built-in validator.

Ultralytics reports precision, recall, mAP50 and mAP50-95 for YOLO. The RT-DETR trainer
uses these functions to report the same numbers under the same keys, so the quality bar
in the app reads both engines alike. Only numpy is needed.

Boxes are (x1, y1, x2, y2) in pixels.
"""

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)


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


def average_precision(recall, precision):
    """Area under the precision envelope, sampled at 101 recall points (as COCO does)."""
    envelope = np.maximum.accumulate(np.asarray(precision, dtype=np.float64)[::-1])[::-1]
    index = np.searchsorted(recall, RECALL_POINTS, side="left")
    sampled = np.where(index < len(envelope), envelope[np.minimum(index, len(envelope) - 1)], 0)
    return float(sampled.mean())


def detection_metrics(predictions, truths, confidence=0.5):
    """Precision and recall (at ``confidence``, IoU 0.5), mAP50 and mAP50-95 for a split.

    ``predictions``: one (boxes, scores, labels) per image; ``truths``: one (boxes, labels)
    per image, in the same order. Classes are averaged over those present in ``truths``.
    Keys match Ultralytics' ``results_dict`` so both engines share one quality scale.
    Returns an empty dict when the split has no labelled boxes.
    """
    classes = sorted({int(label) for _, labels in truths for label in np.asarray(labels)})
    if not classes:
        return {}
    ap = np.zeros((len(classes), len(IOU_THRESHOLDS)))
    precision_at, recall_at = np.zeros(len(classes)), np.zeros(len(classes))
    for row, category in enumerate(classes):
        gt = [np.asarray(boxes).reshape(-1, 4)[np.asarray(labels) == category]
              for boxes, labels in truths]
        total = sum(len(item) for item in gt)
        found = []  # (score, image, box) of this class over the split
        for image, (boxes, scores, labels) in enumerate(predictions):
            mine = np.asarray(labels) == category
            boxes = np.asarray(boxes).reshape(-1, 4)[mine]
            found.extend(zip(np.asarray(scores)[mine].tolist(), [image] * len(boxes), boxes,
                             strict=True))
        found.sort(key=lambda item: -item[0])
        hits = np.zeros((len(IOU_THRESHOLDS), len(found)), dtype=bool)
        taken = [np.zeros((len(IOU_THRESHOLDS), len(item)), dtype=bool) for item in gt]
        for column, (_, image, box) in enumerate(found):
            if not len(gt[image]):
                continue
            overlap = box_iou(box, gt[image])[0]
            for level, threshold in enumerate(IOU_THRESHOLDS):
                free = np.where((overlap >= threshold) & ~taken[image][level], overlap, -1)
                match = int(free.argmax())
                if free[match] >= 0:
                    taken[image][level, match] = True
                    hits[level, column] = True
        true = np.cumsum(hits, axis=1)
        seen = np.arange(1, len(found) + 1)
        for level in range(len(IOU_THRESHOLDS)):
            if len(found):
                ap[row, level] = average_precision(true[level] / total, true[level] / seen)
        confident = sum(1 for score, _, _ in found if score >= confidence)
        correct = int(hits[0, :confident].sum())
        precision_at[row] = correct / confident if confident else 0.0
        recall_at[row] = correct / total
    map50, map50_95 = float(ap[:, 0].mean()), float(ap.mean())
    return {
        "metrics/precision(B)": float(precision_at.mean()),
        "metrics/recall(B)": float(recall_at.mean()),
        "metrics/mAP50(B)": map50,
        "metrics/mAP50-95(B)": map50_95,
        "fitness": 0.1 * map50 + 0.9 * map50_95,  # how Ultralytics ranks checkpoints
    }
