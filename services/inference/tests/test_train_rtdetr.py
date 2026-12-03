import csv
import json
import logging
import random

import pytest
from PIL import Image, ImageDraw

pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_rtdetr import tiny_model  # noqa: E402
from vi_inference import train_rtdetr  # noqa: E402

NAMES = ["cap", "screw"]


def dataset(root, splits=("train", "valid", "test")):
    rng = random.Random(0)
    for split in splits:
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir()
        for index in range(3):
            image = Image.new("RGB", (96, 64), (90, 90, 90))
            x, y = rng.randint(4, 50), rng.randint(4, 30)
            ImageDraw.Draw(image).rectangle((x, y, x + 30, y + 24), fill=(220, 40, 40))
            image.save(root / split / "images" / f"{index}.png")
            cx, cy = (x + 15) / 96, (y + 12) / 64
            label = index % 2
            (root / split / "labels" / f"{index}.txt").write_text(
                f"{label} {cx} {cy} {30 / 96} {24 / 64}\n"
            )
    manifest = root / "data.yaml"
    manifest.write_text(json.dumps({
        "path": ".", "train": "train/images", "val": "valid/images", "names": NAMES,
        **({"test": "test/images"} if "test" in splits else {}),
    }))
    return manifest


@pytest.fixture
def starter(tmp_path, monkeypatch):
    model, processor = tiny_model()
    path = tmp_path / "starter"
    model.save_pretrained(path, safe_serialization=True)
    processor.save_pretrained(path)
    monkeypatch.setenv("VI_RTDETR_MODEL", str(path))
    return path


@pytest.mark.parametrize("splits", [("train", "valid", "test"), ("train", "valid")])
def test_training_reports_yolo_metrics_and_stages_checkpoints(tmp_path, starter, splits):
    manifest = dataset(tmp_path / "data", splits)
    output = tmp_path / "run"
    output.mkdir()
    train_rtdetr.train(manifest, output, {"imgsz": 64, "batch": 2, "epochs": 2}, 2, "cpu")

    # Checkpoints wait in the trainer's folder; the worker publishes them on success.
    assert not (output / "best.zip").exists() and not (output / "last.zip").exists()
    weights = output / "object-detection" / "weights"
    assert {path.name for path in weights.iterdir()} == {"best.zip", "last.zip"}

    with (output / "object-detection" / "results.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert 0 <= float(rows[-1]["metrics/mAP50-95(B)"]) <= 1

    evaluation = json.loads((output / "evaluation.json").read_text())
    for key in (*train_rtdetr.METRICS, "fitness", "validation_loss", "validation_mAP50",
                "validation_mAP50-95", "validation_precision", "validation_recall"):
        assert 0 <= evaluation[key] < 1000, key
    assert ("test_loss" in evaluation) == ("test" in splits)
    if "test" not in splits:
        assert evaluation["metrics/mAP50(B)"] == evaluation["validation_mAP50"]


# What the app sends by default: tuned for YOLO's SGD.
APP_DEFAULTS = {
    "epochs": 1, "imgsz": 64, "batch": 16, "lr0": 0.01, "lrf": 0.01, "momentum": 0.937,
    "weight_decay": 0.0005, "optimizer": "SGD", "mosaic": 1, "patience": 20, "seed": 0,
}


def test_yolo_options_do_not_reach_the_rtdetr_optimizer(caplog):
    caplog.set_level(logging.INFO, "vi_inference.train_rtdetr")
    assert train_rtdetr.optimizer_settings(APP_DEFAULTS) == train_rtdetr.DEFAULTS | {"batch": 8}
    log = caplog.text
    assert "Ignoring lr0=0.01" in log and "Lowering batch from 16 to 8" in log
    assert "lrf, momentum, mosaic, optimizer, weight_decay" in log
    assert train_rtdetr.optimizer_settings({"lr0": 0.0002, "batch": 2}) == {
        "lr": 0.0002, "backbone_lr": 0.00002, "weight_decay": 0.0001, "batch": 2,
    }
    custom = train_rtdetr.optimizer_settings(
        {"lr0": 0.01, "rtdetr_lr": 5e-5, "rtdetr_backbone_lr": 0}
    )
    assert (custom["lr"], custom["backbone_lr"]) == (5e-5, 0)
    assert train_rtdetr.optimizer_settings({}) == train_rtdetr.DEFAULTS


def test_training_uses_rtdetr_learning_rates(tmp_path, starter, monkeypatch):
    groups = []
    adamw = train_rtdetr.torch.optim.AdamW

    def spy(params, **kwargs):
        optimizer = adamw(params, **kwargs)
        groups.extend(optimizer.param_groups)
        return optimizer

    monkeypatch.setattr(train_rtdetr.torch.optim, "AdamW", spy)
    output = tmp_path / "run"
    output.mkdir()
    train_rtdetr.train(dataset(tmp_path / "data"), output, APP_DEFAULTS, 1, "cpu")
    head, backbone = groups
    assert (head["lr"], backbone["lr"]) == (1e-4, 1e-5)
    assert head["weight_decay"] == 1e-4 and backbone["params"] and head["params"]
