"""Phone photos carry their rotation in EXIF; every decoder must turn them upright."""

import asyncio
import io

import pytest
from PIL import Image

ROTATED_90 = 6  # EXIF orientation: the stored pixels must be turned 90 degrees clockwise


def phone_jpeg() -> bytes:
    """40x20 stored pixels that show as a 20x40 portrait photo."""
    image = Image.new("RGB", (40, 20), (200, 30, 30))
    exif = Image.Exif()
    exif[0x0112] = ROTATED_90
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", exif=exif)
    return buffer.getvalue()


def test_training_photos_are_upright(tmp_path):
    pytest.importorskip("asyncpg")
    from vi_inference.training_worker import check_photo

    path = tmp_path / "photo.jpg"
    path.write_bytes(phone_jpeg())
    assert check_photo(path, {"id": "p1"}).size == (20, 40)


def test_inspection_photos_are_upright():
    from vi_inference.defect_detection import read_photo

    class Upload:
        headers = {"content-type": "image/jpeg"}

        async def stream(self):
            yield phone_jpeg()

    assert asyncio.run(read_photo(Upload())).size == (20, 40)


def test_detection_frames_are_upright(monkeypatch, tmp_path):
    from vi_inference import object_detection

    seen = []

    class Model:
        names = {0: "cap"}

        def predict(self, frame, **_):
            seen.append(frame.size)
            raise RuntimeError("stop after decoding")

    monkeypatch.setattr(object_detection, "load_model", lambda weights: Model())
    with pytest.raises(RuntimeError, match="stop after decoding"):
        object_detection.detect(str(tmp_path / "best.pt"), phone_jpeg(), None, 0.5)
    assert seen == [(20, 40)]


def test_rtdetr_training_photos_are_upright(tmp_path):
    pytest.importorskip("transformers")
    from vi_inference.train_rtdetr import LabeledPhotos

    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "images" / "p1.jpg").write_bytes(phone_jpeg())
    (tmp_path / "labels" / "p1.txt").write_text("0 0.5 0.25 0.5 0.5\n")
    image, target = LabeledPhotos(tmp_path / "images")[0]
    assert image.size == (20, 40)
    # YOLO labels are relative to the upright photo, as the browser showed it.
    assert target["annotations"][0]["bbox"] == pytest.approx([5, 0, 10, 20])
