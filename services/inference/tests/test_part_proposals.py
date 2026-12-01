import io
import math
import random
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFilter

pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from fastapi.testclient import TestClient  # noqa: E402
from vi_inference import part_proposals  # noqa: E402
from vi_inference.main import app  # noqa: E402

if not Path(part_proposals.proposal_weights()).is_file():
    pytest.skip("FastSAM weights are not installed", allow_module_level=True)


def panel():
    """An electrical panel: 6 switches, 8 bolts, 4 wires, a terminal block and a fan."""
    rng = random.Random(0)
    image = Image.new("RGB", (1280, 900), (205, 208, 210))
    draw = ImageDraw.Draw(image)
    for _ in range(6000):
        draw.point((rng.randrange(1280), rng.randrange(900)), (200 + rng.randint(-10, 10),) * 3)
    truth = []
    draw.rectangle((120, 180, 1160, 215), fill=(160, 165, 170), outline=(110, 110, 110))
    for i in range(6):
        x = 160 + i * 120
        draw.rectangle((x, 140, x + 80, 300), fill=(240, 240, 236), outline=(90, 90, 90), width=2)
        draw.rectangle((x + 30, 190, x + 50, 235), fill=(30, 30, 30))
        draw.rectangle((x + 10, 150, x + 70, 165), fill=(60, 120, 200))
        truth.append(("switch", (x, 140, x + 80, 300)))
    corners = [
        (60, 60),
        (1220, 60),
        (60, 840),
        (1220, 840),
        (640, 60),
        (640, 840),
        (60, 450),
        (1220, 450),
    ]
    for cx, cy in corners:
        hexagon = [
            (
                cx + 18 * math.cos(math.radians(30 + 60 * k)),
                cy + 18 * math.sin(math.radians(30 + 60 * k)),
            )
            for k in range(6)
        ]
        draw.polygon(hexagon, fill=(150, 150, 155), outline=(60, 60, 60))
        draw.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=(90, 90, 95))
        truth.append(("bolt", (cx - 18, cy - 18, cx + 18, cy + 18)))
    cx, cy, r = 1000, 600, 110
    draw.rectangle((cx - r - 10, cy - r - 10, cx + r + 10, cy + r + 10), fill=(40, 40, 45))
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(70, 70, 75))
    for k in range(5):
        a = math.radians(72 * k)
        draw.polygon(
            [
                (cx, cy),
                (cx + r * 0.9 * math.cos(a), cy + r * 0.9 * math.sin(a)),
                (cx + r * 0.9 * math.cos(a + 0.6), cy + r * 0.9 * math.sin(a + 0.6)),
            ],
            fill=(120, 120, 125),
        )
    draw.ellipse((cx - 22, cy - 22, cx + 22, cy + 22), fill=(30, 30, 30))
    truth.append(("fan", (cx - r - 10, cy - r - 10, cx + r + 10, cy + r + 10)))
    draw.rectangle((180, 480, 560, 540), fill=(70, 70, 70))
    for k in range(8):
        draw.rectangle((190 + k * 46, 488, 222 + k * 46, 532), fill=(230, 160, 30))
    truth.append(("terminal", (180, 480, 560, 540)))
    for i, colour in enumerate([(200, 30, 30), (30, 30, 200), (30, 140, 30), (20, 20, 20)]):
        x = 200 + i * 120
        line = [(x + 40, 300)] + [
            (x + 40 + 25 * math.sin(t / 3), 300 + t * 9) for t in range(1, 21)
        ]
        draw.line(line, fill=colour, width=7, joint="curve")
        truth.append(("wire", (x + 10, 300, x + 70, 480)))
    return image.filter(ImageFilter.GaussianBlur(0.6)), truth


@pytest.fixture(scope="module")
def suggested():
    image, truth = panel()
    return part_proposals.propose(image), truth, image.size


def matches(parts, box, size):
    w, h = size
    return [
        p for p in parts if part_proposals.iou((p.x1 * w, p.y1 * h, p.x2 * w, p.y2 * h), box) >= 0.5
    ]


def test_every_part_is_boxed_as_a_main_part(suggested):
    parts, truth, size = suggested
    for name, box in truth:
        found = matches(parts, box, size)
        assert found, f"{name} at {box} was not suggested"
        assert not found[0].inner, f"{name} at {box} was hidden as a detail"


def test_look_alike_parts_share_a_group(suggested):
    parts, truth, size = suggested
    for kind in ("switch", "bolt", "wire"):
        groups = {matches(parts, box, size)[0].group for name, box in truth if name == kind}
        assert len(groups) == 1, f"{kind}s were split into groups {groups}"
    group_of = {kind: matches(parts, box, size)[0].group for kind, box in truth}
    assert len({group_of["switch"], group_of["bolt"], group_of["wire"], group_of["fan"]}) == 4


def test_merged_outlines_are_removed():
    a, b, merged = (0, 0, 10, 10, 0.9), (20, 0, 30, 10, 0.9), (5, 0, 25, 10, 0.5)
    assert part_proposals.without_merged([a, b, merged]) == [a, b]
    switch, lever, label = (0, 0, 10, 20, 0.9), (3, 5, 6, 9, 0.9), (2, 1, 8, 3, 0.9)
    other, other_lever = (20, 0, 30, 20, 0.9), (23, 5, 26, 9, 0.9)
    group = (-1, -1, 31, 21, 0.8)
    kept = part_proposals.without_merged([switch, lever, label, other, other_lever, group])
    assert group not in kept and switch in kept


def test_http_suggestions():
    image, _ = panel()
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=92)
    response = TestClient(app).post(
        "/api/v1/part-proposals", content=buffer.getvalue(), headers={"Content-Type": "image/jpeg"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["groups"] >= 5 and len(body["parts"]) >= 20
