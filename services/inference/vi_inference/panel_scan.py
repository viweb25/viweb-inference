"""CPU-only zone recognition and reference comparison. No detector labels are inferred."""
import base64
import io
import math
from functools import lru_cache
from pathlib import Path
from threading import Lock
from uuid import UUID

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter()
ROOT = Path("/var/lib/viweb-panel-images/training")
SCAN_LOCK = Lock()


class Frame(BaseModel):
    org: UUID
    panel: UUID
    overview: str = Field(pattern=r"^[a-f0-9]{64}$")
    zones: list[dict] = Field(min_length=1, max_length=100)
    jpeg: str = Field(max_length=7_000_000)


def features(rgb):
    import cv2
    import numpy as np

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    points, descriptors = cv2.ORB_create(
        nfeatures=850, edgeThreshold=14, fastThreshold=12
    ).detectAndCompute(gray, None)
    return gray, np.float32([p.pt for p in points]), descriptors


def pixels(photo, crop=None):
    import numpy as np
    from PIL import ImageOps

    if photo.width * photo.height > 25_000_000:
        raise ValueError("Image too large")
    photo = ImageOps.exif_transpose(photo)
    if crop:
        x, y, w, h = crop
        a, b = photo.size
        photo = photo.crop((round(x*a), round(y*b), round((x+w)*a), round((y+h)*b)))
    photo.thumbnail((960, 960))
    return np.array(photo.convert("RGB"))


@lru_cache(maxsize=24)
def reference(path, crop):
    from PIL import Image

    with Image.open(path, formats=["JPEG"]) as photo:
        return features(pixels(photo, crop))


def get_reference(root, overview, zone):
    digest = zone.get("photo") or overview
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid photo ID")
    crop = None if zone.get("photo") else tuple(zone[k] for k in ("x", "y", "w", "h"))
    return reference(root / f"{digest}.jpg", crop)


def match(frame, ref):
    """Fit a robust similarity transform and require support across the zone."""
    import cv2

    gray, points, desc = frame
    target, anchors, other = ref
    if desc is None or other is None or min(len(desc), len(other)) < 16:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc, other, k=2)
    good = [a for a, b in pairs if a.distance < .76*b.distance]
    if len(good) < 16:
        return None
    source = points[[m.queryIdx for m in good]]
    dest = anchors[[m.trainIdx for m in good]]
    matrix, mask = cv2.estimateAffinePartial2D(source, dest, ransacReprojThreshold=3)
    if matrix is None or mask is None:
        return None
    votes = int(mask.sum())
    scale = math.hypot(*matrix[0, :2])
    if votes < max(16, len(good)*.4) or not .22 <= scale <= 3:
        return None
    supported = dest[mask.ravel() > 0]
    if cv2.contourArea(cv2.convexHull(supported)) < .075 * target.size:
        return None
    if not .62 <= gray.size * scale**2 / target.size <= 3.5:
        return None
    return votes, matrix


def check_box(ref, current, visible, part):
    import cv2
    import numpy as np

    h, w = ref.shape
    x, y = round(part["x"]*w), round(part["y"]*h)
    r, b = min(w, x+round(part["w"]*w)), min(h, y+round(part["h"]*h))
    if min(r-x, b-y) < 14 or not visible[y:b, x:r].all():
        return "REVIEW", "Too small or partly outside the frame. Capture a closer view."
    template = ref[y:b, x:r]
    if template.std() < 10:
        return "REVIEW", "Too little reference detail to verify presence."
    # Tolerate a few pixels of residual registration error, not adjacent parts.
    search = current[max(0,y-3):b+3, max(0,x-3):r+3]
    scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
    sample = search[dy:dy+b-y, dx:dx+r-x]
    difference = cv2.absdiff(template, sample)
    changed = float(np.mean(difference > 40))
    if score < .42 and changed > .24:
        return "FAIL", "Possible missing, misplaced or obscured component."
    if part["quantity"] != 1:
        return "REVIEW", "Group count needs manual verification. Mark each part separately."
    if score < .80 or changed > .12 or sample.std() < 8:
        return "REVIEW", "Appearance differs. Check the part and lighting."
    return "PASS", "Matches the reference area."


def scan(root, overview, zones, rgb):
    import cv2
    import numpy as np

    frame = features(rgb)
    if cv2.Laplacian(frame[0], cv2.CV_32F).var() < 40:
        return {"message": "Image too soft. Hold still and refocus."}
    matches = []
    for zone in zones:
        ref = get_reference(root, overview, zone)
        found = match(frame, ref)
        if found:
            matches.append((*found, zone))
    matches.sort(key=lambda item: item[0], reverse=True)
    if not matches:
        return {"message": "No match. Face one zone squarely and include all edges."}
    votes, matrix, zone = matches[0]
    if len(matches) > 1 and matches[1][0] >= .72 * votes:
        return {"message": "Similar zones detected. Include more distinctive surrounding detail."}
    ref = get_reference(root, overview, zone)[0]
    size = ref.shape[::-1]
    visible = cv2.warpAffine(np.ones(frame[0].shape, np.uint8), matrix, size)
    if visible.mean() < .86:
        return {"message": "Zone partly visible. Move back to include all its edges."}
    aligned = cv2.warpAffine(rgb, matrix, size)
    current = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY)
    on = visible.astype(bool)
    if np.mean(cv2.absdiff(current, ref)[on] > 55) > .36:
        return {"message": "Poor alignment or lighting. Retake the zone from straight ahead."}
    checks = []
    for part in zone.get("components", []):
        if part["required"]:
            status, reason = check_box(ref, current, visible, part)
            checks.append({"id": part["id"], "status": status, "reason": reason})
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(aligned, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Could not encode evidence")
    return {"zone": zone["id"], "checks": checks, "inliers": votes,
            "image": base64.b64encode(encoded).decode("ascii")}


@router.post("/api/v1/panel-scan")
def inspect_frame(data: Frame):
    try:
        from PIL import Image

        root = ROOT / str(data.org) / "panels" / str(data.panel)
        with SCAN_LOCK, Image.open(io.BytesIO(base64.b64decode(data.jpeg)), formats=["JPEG"]) as im:
            return scan(root, data.overview, data.zones, pixels(im))
    except FileNotFoundError as exc:
        raise HTTPException(503, "Reference unavailable") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(422, "Cannot read panel photo") from exc
