import csv
import json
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
