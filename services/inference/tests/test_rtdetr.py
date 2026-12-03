import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from vi_inference import rtdetr  # noqa: E402
from vi_inference.detection_metrics import class_nms as numpy_nms  # noqa: E402

NAMES = {0: "cap", 1: "screw"}


def tiny_model(names=None):
    """A randomly initialised RT-DETR small enough to build, save and run in a test."""
    from transformers import (
        RTDetrConfig,
        RTDetrForObjectDetection,
        RTDetrImageProcessor,
        RTDetrResNetConfig,
    )

    names = names or NAMES
    config = RTDetrConfig(
        backbone_config=RTDetrResNetConfig(
            embedding_size=16, hidden_sizes=[16, 32, 64, 128], depths=[1, 1, 1, 1],
            layer_type="basic", out_features=["stage2", "stage3", "stage4"],
        ),
        encoder_in_channels=[32, 64, 128], encoder_hidden_dim=32, encoder_ffn_dim=64,
        d_model=32, decoder_ffn_dim=64, decoder_layers=1, num_queries=20,
        encoder_attention_heads=2, decoder_attention_heads=2, decoder_in_channels=[32, 32, 32],
        num_denoising=0, id2label=names, label2id={name: key for key, name in names.items()},
    )
    torch.manual_seed(0)
    model = RTDetrForObjectDetection(config).eval()
    return model, RTDetrImageProcessor(size={"height": 64, "width": 64})


class FakeModel:
    class config:  # noqa: N801 - mirrors model.config.id2label
        id2label = NAMES

    def __call__(self, **_):
        return "outputs"


class FakeProcessor:
    def __init__(self, boxes, scores, labels):
        self.result = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "scores": torch.tensor(scores),
            "labels": torch.tensor(labels),
        }
        self.sizes = None

    def __call__(self, images, return_tensors):
        return {}

    def post_process_object_detection(self, outputs, threshold, target_sizes):
        self.sizes = target_sizes
        return [self.result]


def fake_predict(monkeypatch, boxes, scores, labels, target=None):
    processor = FakeProcessor(boxes, scores, labels)
    monkeypatch.setattr(rtdetr, "load_checkpoint", lambda weights: (FakeModel(), processor))
    result = rtdetr.predict("model.zip", Image.new("RGB", (200, 100)), target, 0.5)
    assert processor.sizes == [(100, 200)]  # (height, width) of the frame
    return result


def test_predict_scales_boxes_to_the_frame(monkeypatch):
    result = fake_predict(monkeypatch, [[20, 10, 100, 50], [150, 60, 260, 120]], [0.9, 0.7], [0, 1])
    assert [item.pop("label") for item in result] == ["cap", "screw"]
    assert result == [
        pytest.approx({"confidence": 0.9, "x1": 0.1, "y1": 0.1, "x2": 0.5, "y2": 0.5}),
        # The second box is clamped to the frame.
        pytest.approx({"confidence": 0.7, "x1": 0.75, "y1": 0.6, "x2": 1.0, "y2": 1.0}),
    ]


def test_duplicate_boxes_of_one_class_are_merged(monkeypatch):
    boxes = [[20, 10, 100, 50], [22, 11, 101, 52], [20, 10, 100, 50], [120, 10, 180, 50]]
    result = fake_predict(monkeypatch, boxes, [0.8, 0.9, 0.6, 0.7], [0, 0, 1, 0])
    # The two overlapping caps become one (the better one); the screw on the same spot
    # and the cap elsewhere stay.
    assert [(item["label"], round(item["confidence"], 2)) for item in result] == [
        ("cap", 0.9), ("cap", 0.7), ("screw", 0.6)
    ]
    only_caps = fake_predict(monkeypatch, boxes, [0.8, 0.9, 0.6, 0.7], [0, 0, 1, 0], "cap")
    assert [item["label"] for item in only_caps] == ["cap", "cap"]


def test_unknown_target_is_rejected(monkeypatch):
    with pytest.raises(ValueError, match="Target class"):
        fake_predict(monkeypatch, [], [], [], target="bolt")


def test_torchvision_and_numpy_nms_agree():
    pytest.importorskip("torchvision")
    rng = np.random.default_rng(1)
    corners = rng.uniform(0, 100, (60, 2))
    boxes = np.hstack([corners, corners + rng.uniform(5, 40, (60, 2))])
    scores = rng.uniform(0, 1, 60)
    labels = rng.integers(0, 3, 60)
    expected = rtdetr.class_nms(
        torch.tensor(boxes), torch.tensor(scores), torch.tensor(labels)
    ).tolist()
    assert numpy_nms(boxes, scores, labels, rtdetr.NMS_IOU).tolist() == expected
    assert len(expected) < 60


def test_checkpoint_round_trip_keeps_class_names(tmp_path):
    names = {0: "red cap", 1: "screw", 2: "Ø 8 washer"}
    model, processor = tiny_model(names)
    path = tmp_path / "best.zip"
    rtdetr.save_checkpoint(path, model, processor)
    loaded, _ = rtdetr.load_checkpoint(str(path))
    assert loaded.config.id2label == names
    assert loaded.config.label2id == {name: key for key, name in names.items()}
    result = rtdetr.predict(str(path), Image.new("RGB", (120, 80), (90, 90, 90)), None, 0.0)
    assert result and {item["label"] for item in result} <= set(names.values())
    for item in result:
        assert 0 <= item["x1"] < item["x2"] <= 1 and 0 <= item["y1"] < item["y2"] <= 1


def test_replaced_checkpoint_is_reloaded(tmp_path):
    import os

    path = tmp_path / "best.zip"
    rtdetr.save_checkpoint(path, *tiny_model({0: "cap"}))
    assert rtdetr.load_checkpoint(str(path))[0].config.id2label == {0: "cap"}
    rtdetr.save_checkpoint(path, *tiny_model({0: "lid", 1: "bolt"}))
    os.utime(path, ns=(1, 1))  # even a replacement with an old timestamp is noticed
    assert rtdetr.load_checkpoint(str(path))[0].config.id2label == {0: "lid", 1: "bolt"}


def test_checkpoints_are_published_only_after_training(tmp_path):
    pytest.importorskip("asyncpg")
    from vi_inference.object_detection import trained_weights
    from vi_inference.training_worker import publish_checkpoints

    weights = tmp_path / "object-detection" / "weights"
    weights.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="checkpoint"):
        publish_checkpoints(tmp_path, rtdetr=True)
    (weights / "best.zip").write_bytes(b"best")
    (weights / "last.zip").write_bytes(b"last")
    assert trained_weights(tmp_path) is None  # still training: nothing is served
    publish_checkpoints(tmp_path, rtdetr=True)
    assert trained_weights(tmp_path) == tmp_path / "best.zip"
    assert (tmp_path / "last.zip").read_bytes() == b"last"
    assert list(weights.iterdir()) == []
