import io
import math
import random

import pytest
from PIL import Image, ImageDraw

pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("ultralytics")

from fastapi.testclient import TestClient  # noqa: E402
from vi_inference import defect_model, roi_inspection  # noqa: E402
from vi_inference.defect_schemas import Area  # noqa: E402
from vi_inference.main import app  # noqa: E402

W, H = 1280, 900
WIRE = (220, 300, 280, 480)  # red wire region in reference pixels


def board(seed=0, missing_bolt=False, cut_wire=False):
    """Electrical board: bolts, switches, wires, a terminal block on a textured plate."""
    rng = random.Random(seed)
    image = Image.new("RGB", (W, H), (205, 208, 210))
    draw = ImageDraw.Draw(image)
    for _ in range(9000):
        x, y = rng.randrange(W), rng.randrange(H)
        draw.point((x, y), (200 + rng.randint(-14, 14),) * 3)
    for i in range(6):
        x = 160 + i * 120
        draw.rectangle((x, 140, x + 80, 300), fill=(240, 240, 236), outline=(90, 90, 90), width=2)
        draw.rectangle((x + 30, 190, x + 50, 235), fill=(30, 30, 30))
        draw.text((x + 12, 270), f"Q{i + 1}", fill=(40, 40, 40))
    bolts = [(60, 60), (1220, 60), (60, 840), (1220, 840), (640, 60), (640, 840)]
    for index, (cx, cy) in enumerate(bolts):
        if missing_bolt and index == 1:
            continue
        hexagon = [
            (
                cx + 18 * math.cos(math.radians(30 + 60 * k)),
                cy + 18 * math.sin(math.radians(30 + 60 * k)),
            )
            for k in range(6)
        ]
        draw.polygon(hexagon, fill=(150, 150, 155), outline=(60, 60, 60))
    draw.rectangle((180, 480, 560, 540), fill=(70, 70, 70))
    for k in range(8):
        draw.rectangle((190 + k * 46, 488, 222 + k * 46, 532), fill=(230, 160, 30))
    for i, colour in enumerate([(200, 30, 30), (30, 30, 200), (30, 140, 30), (20, 20, 20)]):
        x = 200 + i * 120
        line = [(x + 40 + 25 * math.sin(t / 3), 300 + t * 9) for t in range(0, 21)]
        draw.line(line, fill=colour, width=7, joint="curve")
    if cut_wire:  # the red wire is pulled out of its terminal
        draw.rectangle((205, 410, 275, 482), fill=(205, 208, 210))
    draw.text((900, 700), "PANEL A-113", fill=(20, 20, 20))
    return image


def moved(image, angle=3.0, shift=(25, -18)):
    """The same board photographed slightly turned and shifted."""
    return image.rotate(
        angle, Image.Resampling.BILINEAR, translate=shift, fillcolor=(120, 120, 120)
    )


def test_alignment_recovers_a_moved_board():
    report, matrix = roi_inspection.align(board(), moved(board(seed=1)))
    assert report.ok and matrix is not None
    assert report.confidence > 0.3 and report.inliers >= 100
    assert abs(abs(report.rotation) - 3.0) < 0.6
    assert 0.97 < report.scale < 1.03


def test_other_scene_is_not_aligned():
    rng = random.Random(3)
    noise = Image.new("RGB", (W, H), (90, 120, 60))
    draw = ImageDraw.Draw(noise)
    for _ in range(400):
        x, y = rng.randrange(W), rng.randrange(H)
        draw.ellipse(
            (x, y, x + rng.randint(5, 60), y + rng.randint(5, 60)),
            fill=tuple(rng.randrange(256) for _ in range(3)),
        )
    report, matrix = roi_inspection.align(board(), noise)
    assert not report.ok and matrix is None and report.reason


def test_cut_wire_fails_only_its_region(tmp_path):
    reference = board()
    area = Area(x1=WIRE[0] / W, y1=WIRE[1] / H, x2=WIRE[2] / W, y2=WIRE[3] / H, name="Red wire")
    taught, seconds = defect_model.teach(reference, [area])
    directory = tmp_path / "model"
    defect_model.save(directory, taught, seconds)

    good = roi_inspection.run_roi_inspection(
        reference, moved(board(seed=1)), None, 0.5, directory, [0.5]
    )
    assert good.alignment.ok and good.detections is None
    assert good.defects.decision == "PASS", good.defects.areas
    assert good.aligned_image.startswith("data:image/jpeg;base64,")

    bad = roi_inspection.run_roi_inspection(
        reference, moved(board(seed=2, cut_wire=True)), None, 0.5, directory, [0.5]
    )
    assert bad.alignment.ok
    assert bad.defects.decision == "FAIL"


def test_http_reference_and_inspect(tmp_path, monkeypatch):
    monkeypatch.setenv("VI_DEFECT_MODEL_DIR", str(tmp_path))
    client = TestClient(app)
    org, model = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"

    def body(image):
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=92)
        return buffer.getvalue()

    headers = {"Content-Type": "image/jpeg"}
    url = f"/api/v1/roi-references/{org}/{model}"
    assert client.post(f"{url}/inspect", content=body(board()), headers=headers).status_code == 404
    saved = client.put(url, content=body(board()), headers=headers)
    assert saved.json() == {"width": W, "height": H}
    stored = roi_inspection.reference_path(tmp_path, org, model)
    assert [path.name for path in stored.parent.iterdir()] == [stored.name]  # no staging left
    result = client.post(
        f"{url}/inspect", content=body(moved(board(seed=1))), headers=headers
    ).json()
    assert result["alignment"]["ok"] and result["detections"] is None and result["defects"] is None
    missing = client.post(
        f"{url}/inspect", params={"job_id": model}, content=body(board()), headers=headers
    )
    assert missing.status_code == 404
