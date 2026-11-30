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
