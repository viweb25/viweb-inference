import io
import random

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageEnhance

pytest.importorskip("torch")
pytest.importorskip("ultralytics")
pytest.importorskip("cv2")

from vi_inference import defect_model  # noqa: E402
from vi_inference.defect_schemas import Area  # noqa: E402
from vi_inference.main import app  # noqa: E402

AREA = Area(x1=0.25, y1=0.2, x2=0.75, y2=0.8, name="Plate")


def good_part(shift=(0, 0), light=1.0, seed=0):
    """A machined plate with holes and a printed grid on a grey bench."""
    rng = random.Random(seed)
    image = Image.new("RGB", (640, 480), (96, 100, 104))
    draw = ImageDraw.Draw(image)
    for _ in range(1500):  # bench texture
        x, y = rng.randrange(640), rng.randrange(480)
        draw.point((x, y), (90 + rng.randint(-8, 8),) * 3)
    dx, dy = shift
    draw.rectangle(
        (180 + dx, 110 + dy, 460 + dx, 370 + dy),
        fill=(185, 185, 175),
        outline=(60, 60, 60),
        width=3,
    )
    for cx in (220, 320, 420):
        for cy in (150, 330):
            draw.ellipse(
                (cx - 14 + dx, cy - 14 + dy, cx + 14 + dx, cy + 14 + dy), fill=(40, 40, 45)
            )
    for x in range(200, 445, 20):
        draw.line((x + dx, 190 + dy, x + dx, 290 + dy), fill=(150, 150, 140), width=1)
    return ImageEnhance.Brightness(image).enhance(light)


@pytest.fixture(scope="module")
def taught():
    areas, _ = defect_model.teach(good_part(), [AREA])
    return areas


def test_good_parts_pass_even_when_moved_or_relit(taught):
    for photo in (
        good_part(),
        good_part(shift=(12, -9)),
        good_part(light=0.88),
        good_part(light=1.1),
        good_part(seed=5),
        good_part(shift=(-6, 5), light=0.93),
    ):
        result = defect_model.inspect(photo, taught, sensitivity=0.5, heatmap=False)
        assert result.decision == "PASS", result.areas


def test_scratch_fails_and_is_boxed(taught):
    photo = good_part()
    ImageDraw.Draw(photo).line((300, 220, 360, 260), fill=(30, 20, 20), width=5)
    result = defect_model.inspect(photo, taught, sensitivity=0.5, heatmap=True)
    assert result.decision == "FAIL"
    defect = result.defects[0]
    centre = ((defect.x1 + defect.x2) / 2 * 640, (defect.y1 + defect.y2) / 2 * 480)
    assert 280 < centre[0] < 380 and 200 < centre[1] < 280
    assert result.heatmap.startswith("data:image/png;base64,")


def test_missing_hole_needs_a_stricter_setting(taught):
    photo = good_part()
    ImageDraw.Draw(photo).ellipse((306, 316, 334, 344), fill=(185, 185, 175))
    assert defect_model.inspect(photo, taught, 0.75, False).decision == "FAIL"
    # Good parts still pass at that strictness.
    assert defect_model.inspect(good_part(shift=(12, -9)), taught, 0.75, False).decision == "PASS"


def test_small_dent_fails(taught):
    photo = good_part()
    ImageDraw.Draw(photo).ellipse((380, 240, 392, 252), fill=(150, 150, 140))
    assert defect_model.inspect(photo, taught, 0.5, False).decision == "FAIL"


def test_a_speck_above_the_threshold_still_fails_with_a_box():
    import numpy as np

    heat = np.full((200, 200), 0.2, dtype=np.float32)
    heat[50:52, 60:62] = 1.048  # 4 pixels: far below MIN_DEFECT_FRACTION of the area
    found = defect_model.area_defects(heat, (100, 100, 300, 300), (640, 480), 0)
    assert len(found) == 1
    assert found[0].score == pytest.approx(1.048)
    assert found[0].x1 == pytest.approx(160 / 640) and found[0].y1 == pytest.approx(150 / 480)
    # A speck next to a real defect is not boxed on its own.
    heat[120:160, 120:160] = 1.5
    assert [d.score for d in defect_model.area_defects(heat, (0, 0, 200, 200), (640, 480), 0)] == [
        1.5
    ]
    assert defect_model.area_defects(np.minimum(heat, 0.99), (0, 0, 200, 200), (640, 480), 0) == []


def test_decision_always_matches_the_score(taught, monkeypatch):
    monkeypatch.setattr(defect_model, "MIN_DEFECT_FRACTION", 1.0)  # every blob is a "speck"
    scratched = good_part()
    ImageDraw.Draw(scratched).line((300, 220, 360, 260), fill=(30, 20, 20), width=5)
    hole = good_part()
    ImageDraw.Draw(hole).ellipse((306, 316, 334, 344), fill=(185, 185, 175))
    for photo in (good_part(), good_part(shift=(12, -9)), scratched, hole):
        for level in (0.0, 0.5, 0.75, 1.0):
            result = defect_model.inspect(photo, taught, level, False)
            for area in result.areas:
                assert (area.decision == "FAIL") == (area.score >= 1), (level, area)
            assert (result.decision == "FAIL") == (result.score >= 1)
            assert bool(result.defects) == (result.decision == "FAIL")
    assert defect_model.inspect(scratched, taught, 0.5, False).decision == "FAIL"


def test_sensitivity_moves_the_threshold(taught):
    photo = good_part()
    strict = defect_model.inspect(photo, taught, 1.0, False).score
    relaxed = defect_model.inspect(photo, taught, 0.0, False).score
    assert strict == pytest.approx(relaxed * 3, rel=1e-3)


def test_http_teach_info_and_inspect(tmp_path, monkeypatch):
    monkeypatch.setenv("VI_DEFECT_MODEL_DIR", str(tmp_path))
    client = TestClient(app)
    url = "/api/v1/defect-models/org-1/model-1"
    assert client.get(url).status_code == 404

    def jpeg(image):
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=95)
        return buffer.getvalue()

    headers = {"Content-Type": "image/jpeg"}
    areas = '[{"x1": 0.25, "y1": 0.2, "x2": 0.75, "y2": 0.8}]'
    taught = client.put(url, params={"areas": areas}, content=jpeg(good_part()), headers=headers)
    assert taught.status_code == 200, taught.text
    assert client.get(url).json()["areas"][0]["patches"] > 0

    bad = good_part()
    ImageDraw.Draw(bad).rectangle((330, 200, 360, 240), fill=(200, 40, 40))
    result = client.post(f"{url}/inspect", content=jpeg(bad), headers=headers).json()
    assert result["decision"] == "FAIL"
    good = client.post(f"{url}/inspect", content=jpeg(good_part(light=0.95)), headers=headers)
    assert good.json()["decision"] == "PASS"

    assert (
        client.put(url, params={"areas": "[]"}, content=jpeg(bad), headers=headers).status_code
        == 422
    )
    assert client.get("/api/v1/defect-models/org-1/..%2Fescape").status_code == 404
    unreadable = client.post(f"{url}/inspect", content=b"not a photo", headers=headers)
    assert unreadable.status_code == 422


def test_model_ids_must_match_completely(tmp_path, monkeypatch):
    monkeypatch.setenv("VI_DEFECT_MODEL_DIR", str(tmp_path))
    assert defect_model.model_dir("org-1", "model-1") == tmp_path / "org-1" / "model-1"
    for bad in ("model-1\n", "../x", "", "a" * 65):
        with pytest.raises(ValueError):
            defect_model.model_dir("org-1", bad)


def test_concurrent_saves_never_mix_files(tmp_path):
    import json
    from concurrent.futures import ThreadPoolExecutor

    import torch

    def taught(count, shade):
        return [
            defect_model.TaughtArea(
                Area(x1=0, y1=0, x2=0.5, y2=0.5, name=f"{count}-{index}"),
                (64, 64),
                0.5,
                torch.full((2, 4, 4, 8), float(shade)),
                Image.new("RGB", (32, 32), (shade, shade, shade)),
            )
            for index in range(count)
        ]

    directory = tmp_path / "org-1" / "model-1"
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: defect_model.save(directory, taught(n % 4 + 1, n), 0.1), range(24)))
    meta = json.loads((directory / "model.json").read_text())
    count = len(meta["info"]["areas"])
    assert {area["name"].split("-")[0] for area in meta["info"]["areas"]} == {str(count)}
    assert len(torch.load(directory / "memory.pt", weights_only=True)) == count
    assert sorted(path.name for path in directory.glob("area-*.png")) == [
        f"area-{index}.png" for index in range(count)
    ]
    assert sorted(path.name for path in directory.parent.iterdir()) == [
        ".model-1.lock",
        "model-1",
    ]
    loaded = defect_model.load_model(str(directory), (directory / "model.json").stat().st_mtime)
    assert len(loaded) == count
