import numpy as np
import pytest
from vi_inference.detection_metrics import box_iou, class_nms, detection_metrics

GT = (np.array([[0, 0, 100, 100], [200, 200, 300, 260]]), np.array([0, 1]))


def score(predictions, truths=(GT,)):
    return detection_metrics(predictions, list(truths))


def test_iou():
    assert box_iou([0, 0, 10, 10], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])[
        0
    ].tolist() == pytest.approx([1, 1 / 3, 0])


def test_perfect_detections_score_one():
    result = score([(GT[0], np.array([0.9, 0.8]), GT[1])])
    assert result == pytest.approx({
        "metrics/precision(B)": 1, "metrics/recall(B)": 1, "metrics/mAP50(B)": 1,
        "metrics/mAP50-95(B)": 1, "fitness": 1,
    })


def test_missed_part_halves_recall():
    truths = (np.array([[0, 0, 100, 100], [200, 0, 300, 100]]), np.array([0, 0]))
    result = score([(np.array([[0, 0, 100, 100]]), np.array([0.9]), np.array([0]))], [truths])
    assert result["metrics/recall(B)"] == 0.5 and result["metrics/precision(B)"] == 1
    assert result["metrics/mAP50(B)"] == pytest.approx(51 / 101)  # COCO's 101 recall points


def test_loose_boxes_count_only_at_low_iou():
    loose = np.array([[0, 0, 100, 72], [200, 200, 300, 260]])  # IoU 0.72 and 1.0
    result = score([(loose, np.array([0.9, 0.8]), GT[1])])
    assert result["metrics/mAP50(B)"] == pytest.approx(1)
    # Class 0 passes 5 of the 10 IoU levels (0.5-0.7), class 1 all of them.
    assert result["metrics/mAP50-95(B)"] == pytest.approx((0.5 + 1) / 2)


def test_wrong_class_duplicates_and_low_confidence():
    wrong = score([(GT[0], np.array([0.9, 0.8]), np.array([1, 0]))])
    assert wrong["metrics/mAP50(B)"] == 0 and wrong["metrics/precision(B)"] == 0
    twice = np.vstack([GT[0], GT[0]])
    duplicate = score([(twice, np.array([0.9, 0.8, 0.7, 0.6]), np.array([0, 1, 0, 1]))])
    assert duplicate["metrics/mAP50(B)"] == pytest.approx(1)  # ranked below the true hits
    assert duplicate["metrics/precision(B)"] == pytest.approx(0.5)
    shy = score([(GT[0], np.array([0.3, 0.2]), GT[1])])
    assert shy["metrics/mAP50(B)"] == pytest.approx(1)
    assert shy["metrics/recall(B)"] == 0  # nothing is reported at the 0.5 confidence


def test_boxes_only_match_their_own_photo():
    empty = (np.zeros((0, 4)), np.zeros(0, dtype=int))
    result = score(
        [(GT[0][:1], np.array([0.9]), GT[1][:1]), (GT[0][:1], np.array([0.95]), GT[1][:1])],
        [(GT[0][:1], GT[1][:1]), empty],
    )
    # The better-scored box is on a photo without that part: a false positive first.
    assert result["metrics/precision(B)"] == 0.5
    assert result["metrics/mAP50(B)"] == pytest.approx(0.5)
    assert detection_metrics([(GT[0], np.array([0.9, 0.8]), GT[1])], [empty]) == {}


def test_class_nms_keeps_one_box_per_part_and_class():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [0, 0, 10, 10], [50, 50, 60, 60]])
    keep = class_nms(boxes, np.array([0.5, 0.9, 0.4, 0.3]), np.array([0, 0, 1, 0]))
    assert keep.tolist() == [1, 2, 3]
    assert class_nms(np.zeros((0, 4)), np.zeros(0), np.zeros(0)).tolist() == []
