import pytest
from vi_inference.panel_scan import scan


def test_zone_matching_and_visual_checks(tmp_path):
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    pytest.importorskip("cv2")
    photo = np.random.default_rng(42).integers(0, 255, (320, 640), dtype=np.uint8)
    rgb = np.repeat(photo[:, :, None], 3, axis=2)
    digest = "a" * 64
    Image.fromarray(rgb).save(tmp_path / (digest + ".jpg"), quality=96)
    part = dict(id="part", required=True, quantity=1, x=.25, y=.25, w=.25, h=.25)
    zones = [
        dict(id=i, x=i / 2, y=0, w=.5, h=1, components=[part]) for i in range(2)
    ]
    frame = rgb[:, 320:].copy()
    result = scan(tmp_path, digest, zones, frame)
    assert result["zone"] == 1
    assert result["checks"][0]["status"] == "PASS"
    assert "message" in scan(tmp_path, digest, zones, np.zeros_like(frame))
    duplicate = dict(zones[1], id=2)
    assert "message" in scan(tmp_path, digest, zones + [duplicate], frame)
    part["quantity"] = 2
    assert scan(tmp_path, digest, zones, frame)["checks"][0]["status"] == "REVIEW"
    part["quantity"] = 1
    frame[80:160, 80:160] = 0
    assert scan(tmp_path, digest, zones, frame)["checks"][0]["status"] == "FAIL"
