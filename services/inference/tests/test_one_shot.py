import json
import random

import pytest
from PIL import Image, ImageDraw
from vi_inference import one_shot, training_worker


def station(size=(800, 600), parts=((300, 200, 420, 300),)):
    """A grey fixture with bright red parts at known positions."""
    image = Image.new("RGB", size, (90, 95, 100))
    draw = ImageDraw.Draw(image)
    for box in parts:
        draw.rectangle(box, fill=(220, 30, 30))
    boxes = [(0, float(x1), float(y1), float(x2 + 1), float(y2 + 1)) for x1, y1, x2, y2 in parts]
    return image, boxes


def red_fraction(image, box):
    _, x1, y1, x2, y2 = box
    crop = image.crop((round(x1), round(y1), round(x2), round(y2))).convert("RGB")
    pixels = list(zip(*(band.tobytes() for band in crop.split())))
    return sum(r > g + 40 and r > b + 40 for r, g, b in pixels) / len(pixels)


def test_map_boxes_keeps_drops_or_rejects_cut_parts():
    identity = (1, 0, 0, 0, 1, 0)
    assert one_shot.map_boxes([(0, 10, 10, 50, 50)], identity, 100, 100) == [(0, 10, 10, 50, 50)]
    # 75% visible: kept and clipped.
    assert one_shot.map_boxes([(0, 90, 10, 130, 50)], identity, 120, 100) == [(0, 90, 10, 120, 50)]
    # 5% visible: dropped.
    assert one_shot.map_boxes([(0, 98, 10, 138, 50)], identity, 100, 100) == []
    # Half visible: ambiguous, the caller must pick another framing.
    assert one_shot.map_boxes([(0, 80, 10, 120, 50)], identity, 100, 100) is None


def test_affine_inverse_round_trips():
    matrix = one_shot._compose(
        one_shot._translate(40, 30), one_shot._rotate(12), one_shot._shear(3),
        one_shot._scale(1.7, -1.7), one_shot._translate(-5, -9),
    )
    x, y = one_shot._apply(one_shot._invert(matrix), *one_shot._apply(matrix, 123.0, -45.0))
    assert x == pytest.approx(123.0) and y == pytest.approx(-45.0)


def test_samples_label_the_part_where_it_actually_is():
    image, boxes = station(parts=((300, 200, 420, 300), (600, 380, 700, 470)))
    source = one_shot.Source.build(image, boxes)
    settings = one_shot.OneShotSettings(max_rotation=0, backgrounds=True)
    generator = one_shot.SampleGenerator([source], settings, random.Random(3))
    labelled = 0
    for _ in range(80):
        sample, sample_boxes = generator.sample()
        width, height = sample.size
        assert max(width, height) <= settings.max_side
        for box in sample_boxes:
            _, x1, y1, x2, y2 = box
            assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
            # Without rotation each label must sit tightly on a red part.
            assert red_fraction(sample, box) > 0.6
            labelled += 1
    assert labelled > 60


def test_clean_plate_removes_parts():
    image, boxes = station()
    plate = one_shot.remove_parts(image, boxes)
    assert red_fraction(plate, boxes[0]) < 0.05


def test_generation_is_reproducible():
    image, boxes = station()
    source = one_shot.Source.build(image, boxes)
    settings = one_shot.OneShotSettings()
    first = one_shot.SampleGenerator([source], settings, random.Random(7))
    second = one_shot.SampleGenerator([source], settings, random.Random(7))
    for _ in range(10):
        a, b = first.sample(), second.sample()
        assert a[1] == b[1] and a[0].tobytes() == b[0].tobytes()


def test_requires_a_marked_part():
    image, _ = station(parts=())
    with pytest.raises(one_shot.OneShotInputError):
        one_shot.SampleGenerator([one_shot.Source.build(image, [])], one_shot.OneShotSettings(),
                                 random.Random(0))


@pytest.mark.parametrize("value", [
    "yes", {"samples": 5}, {"samples": "many"}, {"flip_vertical": 1}, {"colour": True},
])
def test_rejects_bad_settings(value):
    with pytest.raises(one_shot.OneShotInputError):
        one_shot.OneShotSettings.from_options(value)


def test_settings_from_options():
    assert one_shot.OneShotSettings.from_options(True) == one_shot.OneShotSettings()
    settings = one_shot.OneShotSettings.from_options({"samples": 50, "flip_vertical": True}, seed=9)
    assert (settings.samples, settings.flip_vertical, settings.seed) == (50, True, 9)


@pytest.mark.parametrize("reserved", [False, True])
def test_worker_builds_one_shot_dataset_from_a_single_photo(tmp_path, reserved):
    image, _ = station()
    org, dataset, photo_id, digest = "org", "11", "photo-1", "abc"
    folder = tmp_path / "images" / org / dataset / photo_id
    folder.mkdir(parents=True)
    image.save(folder / f"{digest}.jpg")
    snapshot = {
        "org_id": org,
        "part_name": "bolt",
        "options": {"one_shot": {"samples": 30, "validation_samples": 10}, "seed": 1},
        "photos": [{
            "id": photo_id, "digest": digest, "media_type": "image/jpeg", "filename": "a.jpg",
            "boxes": [{"start": {"x": 0.375, "y": 1 / 3}, "end": {"x": 0.525, "y": 0.5}}],
        }],
    }
    if reserved:
        test_folder = folder.parent / "reserved"
        test_folder.mkdir()
        Image.new("RGB", image.size, "blue").save(test_folder / "test.jpg")
        snapshot["photos"].append({
            **snapshot["photos"][0], "id": "reserved", "digest": "test", "holdout": True,
        })
    root = tmp_path / "dataset"
    root.mkdir()
    manifest = training_worker.make_dataset(root, tmp_path / "images", {"id": 1, "dataset_id": 11},
                                            snapshot)
    assert json.loads(manifest.read_text())["names"] == ["bolt"]
    assert len(list((root / "train" / "images").iterdir())) == 31  # original + 30 generated
    assert len(list((root / "valid" / "labels").iterdir())) == 10
    report = json.loads((root / "dataset_report.json").read_text())
    assert report == {
        "train_images": 31, "validation_images": 10, "test_images": int(reserved),
        "evaluation_source": "reserved_test" if reserved else "synthetic_validation",
    }
    if reserved:
        assert (root / "test" / "images" / "reserved.jpg").read_bytes() == (
            test_folder / "test.jpg"
        ).read_bytes()
    original = (root / "train" / "labels" / "original-000.txt").read_text().split()
    assert original[0] == "0"
    assert [float(v) for v in original[1:]] == pytest.approx([0.45, 5 / 12, 0.15, 1 / 6], abs=0.01)
    labels = [p.read_text() for p in (root / "train" / "labels").iterdir()]
    assert sum(bool(text) for text in labels) > 20


def test_reserved_photos_override_the_automatic_test_split(tmp_path):
    image_root = tmp_path / "images"
    photos = []
    for index in range(6):
        photo_id = str(index)
        folder = image_root / "org" / "11" / photo_id
        folder.mkdir(parents=True)
        Image.new("RGB", (64, 64), (index * 30, 0, 0)).save(folder / f"{photo_id}.jpg")
        photos.append({
            "id": photo_id, "digest": photo_id, "media_type": "image/jpeg", "holdout": index == 5,
            "boxes": [{"start": {"x": 0.25, "y": 0.25}, "end": {"x": 0.75, "y": 0.75}}],
        })
    root = tmp_path / "dataset"
    manifest = training_worker.make_dataset(root, image_root, {"id": 1, "dataset_id": 11}, {
        "org_id": "org", "part_name": "bolt", "options": {"test_percent": 40}, "photos": photos,
    })
    assert json.loads(manifest.read_text())["test"] == "test/images"
    assert sorted(path.stem for path in (root / "test" / "images").iterdir()) == ["5"]
    assert sorted(path.stem for path in root.glob("*/images/*.jpg")) == list("012345")
    assert json.loads((root / "dataset_report.json").read_text()) == {
        "train_images": 4, "validation_images": 1, "test_images": 1,
        "evaluation_source": "reserved_test",
    }

