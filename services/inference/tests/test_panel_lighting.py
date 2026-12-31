"""Regression checks for light, small parts and faults on a generated panel."""
import io

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
Image = pytest.importorskip("PIL.Image")

from vi_inference.panel_scan import scan_photo  # noqa: E402

DIGEST = "a" * 64
SIZE = (1200, 1800)
FAULTS = ("missing", "wrong", "displaced", "partly gone", "darker", "colour")
LIGHT = {
    "same": lambda photo, across: photo,
    "brighter": lambda photo, across: photo * 1.2,
    "dimmer": lambda photo, across: photo * .75,
    "half": lambda photo, across: photo * .5,
    "shadow": lambda photo, across: photo * (1 - .45 * across),
}


def draw_part(photo, x, y, w, h, seed, colour):
    rng = np.random.default_rng(seed)
    photo[y:y+h, x:x+w] = colour
    cells = rng.integers(0, 2, (4, 4)).astype(np.uint8)
    marks = cv2.resize(cells, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    photo[y:y+h, x:x+w][marks] = 40


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    """Texture for alignment, six large parts and a row of 22 px parts (12 px when matched)."""
    root = tmp_path_factory.mktemp("panel")
    rng = np.random.default_rng(3)
    height, width = SIZE
    coarse = rng.integers(135, 175, (height // 25, width // 25), dtype=np.uint8)
    grey = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    photo = np.repeat(grey[:, :, None], 3, axis=2)
    for x, y in rng.integers([0, 0], [width-30, height-30], (500, 2)):
        shade = int(rng.integers(70, 210))
        cv2.rectangle(photo, (int(x), int(y)), (int(x)+int(rng.integers(6, 26)), int(y)+9),
                      (shade,)*3, -1)
    boxes = [(200 + 500*(i % 3), 200 + 420*(i // 3), 260, 200) for i in range(6)]
    boxes += [(200 + 170*i, 1050, 22, 22) for i in range(9)]
    for i, box in enumerate(boxes):
        x, y, w, h = box
        photo[y-12:y+h+12, x-12:x+w+12] = 160
        draw_part(photo, *box, i, (210, 120, 60) if i % 2 else (200, 200, 190))
    photo = cv2.GaussianBlur(photo, (0, 0), 1)  # No camera records a perfectly sharp edge.
    Image.fromarray(photo).save(root / f"{DIGEST}.jpg", quality=95)
    parts = [dict(id=str(i), required=True, quantity=1, x=x/width, y=y/height, w=w/width,
                  h=h/height) for i, (x, y, w, h) in enumerate(boxes)]
    return root, photo, boxes, [dict(id="z", x=0, y=0, w=1, h=1, components=parts)]


def inspect(panel, photo, light="same", angle=0):
    root, _, _, zones = panel
    height, width = SIZE
    turn = cv2.getRotationMatrix2D((width / 2, height / 2), angle, .98)
    photo = cv2.warpAffine(photo, turn, (width, height), borderMode=cv2.BORDER_REPLICATE)
    lit = LIGHT[light](photo.astype(np.float32), np.linspace(0, 1, width)[None, :, None])
    lit = lit + np.random.default_rng(1).normal(0, 2, photo.shape)
    data = io.BytesIO()
    Image.fromarray(np.uint8(np.clip(lit, 0, 255))).save(data, "JPEG", quality=92)
    with Image.open(data) as image:
        result = scan_photo(root, DIGEST, zones, image)
    assert "checks" in result, result
    return {c["id"]: (c["status"], c["reason"]) for c in result["checks"]}


@pytest.mark.parametrize("light, angle", [*((name, 1) for name in LIGHT), ("same", 2)])
def test_good_parts_pass_in_changed_light(panel, light, angle):
    results = inspect(panel, panel[1], light, angle)
    assert {k: v for k, v in results.items() if v[0] != "PASS"} == {}


def spoil(photo, box, fault, seed):
    x, y, w, h = box
    original = photo[y:y+h, x:x+w].copy()
    if fault == "missing":
        photo[y:y+h, x:x+w] = 160
    elif fault == "wrong":
        draw_part(photo, x, y, w, h, seed + 100, (200, 200, 190))
    elif fault == "displaced":
        photo[y:y+h, x:x+w] = 160
        photo[y:y+h, x+round(w*.4):x+w+round(w*.4)] = original
    elif fault == "partly gone":
        photo[y:y+h, x+round(w*.6):x+w] = 160
    elif fault == "darker":
        photo[y:y+h, x:x+w] = original // 2
    else:
        photo[y:y+h, x:x+w] = original[..., ::-1]


@pytest.mark.parametrize("light", LIGHT)
@pytest.mark.parametrize("fault", FAULTS)
def test_faults_never_pass_in_changed_light(panel, fault, light):
    _, photo, boxes, _ = panel
    photo = photo.copy()
    # Odd parts are coloured. Leave the others correct to show the fault is judged locally.
    faulty = [i for i in range(len(boxes)) if i % 2]
    for i in faulty:
        spoil(photo, boxes[i], fault, i)
    results = inspect(panel, photo, light, 1)
    assert [i for i in faulty if results[str(i)][0] == "PASS"] == []
    assert [i for i in range(len(boxes)) if i % 2 == 0 and results[str(i)][0] != "PASS"] == []


def test_overexposed_parts_are_not_passed(panel):
    _, photo, boxes, _ = panel
    glare = photo.copy()
    x, y, w, h = boxes[0]
    glare[y:y+h, x:x+w] = 255
    assert inspect(panel, glare)["0"][0] != "PASS"


def test_endpoint_checks_small_parts_at_full_photo_resolution(panel, monkeypatch):
    import base64
    from uuid import uuid4

    from vi_inference import panel_scan

    root, photo, _, zones = panel
    org, key = uuid4(), uuid4()
    monkeypatch.setattr(panel_scan, "ROOT", root / "store")
    folder = root / "store" / str(org) / "panels" / str(key)
    folder.mkdir(parents=True)
    (folder / f"{DIGEST}.jpg").write_bytes((root / f"{DIGEST}.jpg").read_bytes())
    data = io.BytesIO()
    Image.fromarray(photo).save(data, "JPEG", quality=92)
    frame = panel_scan.Frame(org=org, panel=key, overview=DIGEST, zones=zones,
                             jpeg=base64.b64encode(data.getvalue()).decode())
    result = panel_scan.inspect_frame(frame)
    assert set(result) == {"zone", "checks", "inliers", "image"}
    assert {c["status"] for c in result["checks"]} == {"PASS"}
    with Image.open(io.BytesIO(base64.b64decode(result["image"]))) as evidence:
        assert max(evidence.size) == panel_scan.MATCH_SIDE
