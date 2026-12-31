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
MATCH_SIDE = 960  # Zone recognition, evidence and larger parts.
COLOUR_CHANGE = 24
SHARP = 40
LOCAL_CHANGE = .4
SPOT = 6
SHADE_CHANGE = 1.3
DETAIL_SIDE = 1920  # Small parts. The app sends photos of up to 1920 px.
FINE_PART = 48  # Parts with a shorter side below this many matching pixels use the detail.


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


def upright(photo, crop=None):
    from PIL import ImageOps

    if photo.width * photo.height > 25_000_000:
        raise ValueError("Image too large")
    photo = ImageOps.exif_transpose(photo)
    if crop:
        x, y, w, h = crop
        a, b = photo.size
        photo = photo.crop((round(x*a), round(y*b), round((x+w)*a), round((y+h)*b)))
    return photo


def reduced(photo, side, mode="RGB"):
    import numpy as np

    photo = photo.copy() if photo.mode == mode else photo.convert(mode)
    photo.thumbnail((side, side))
    return np.array(photo)


def pixels(photo, crop=None):
    return reduced(upright(photo, crop), MATCH_SIDE)


def chroma(rgb):
    """Colour without brightness, reduced because cameras store it at low resolution."""
    import cv2

    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (max(1, w//2), max(1, h//2)), interpolation=cv2.INTER_AREA)
    colour = cv2.cvtColor(cv2.GaussianBlur(small, (3, 3), 0), cv2.COLOR_RGB2YCrCb)
    return colour[..., 1:].astype("float32") - 128


@lru_cache(maxsize=24)
def reference(path, crop):
    from PIL import Image

    with Image.open(path, formats=["JPEG"]) as photo:
        rgb = pixels(photo, crop)
        return features(rgb), chroma(rgb)


@lru_cache(maxsize=6)
def detail_reference(path, crop):
    """Greyscale only, and few of them: only zones with small parts need the detail."""
    from PIL import Image

    with Image.open(path, formats=["JPEG"]) as photo:
        return reduced(upright(photo, crop), DETAIL_SIDE, "L")


def get_reference(root, overview, zone, load=reference):
    digest = zone.get("photo") or overview
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid photo ID")
    crop = None if zone.get("photo") else tuple(zone[k] for k in ("x", "y", "w", "h"))
    return load(root / f"{digest}.jpg", crop)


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


def fine_views(ref, matrix, frame_shape, fine_ref, fine_frame):
    """Align the detailed photo with the detailed reference, at the resolution both have."""
    import cv2
    import numpy as np

    h, w = ref.shape
    photo_scale = fine_frame.shape[1] / frame_shape[1]
    scale = min(fine_ref.shape[1] / w, photo_scale / math.hypot(*matrix[0, :2]))
    if scale < 1.15:
        return None
    size = (round(w*scale), round(h*scale))
    if size[0] < fine_ref.shape[1]:
        fine_ref = cv2.resize(fine_ref, size, interpolation=cv2.INTER_AREA)
    # Pixel centres sit at half positions, so scaling a transform also shifts it.
    grow = np.diag([size[0]/w, size[1]/h, 1.])
    grow[:2, 2] = (grow[0, 0]-1)/2, (grow[1, 1]-1)/2
    shrink = np.diag([frame_shape[1]/fine_frame.shape[1], frame_shape[0]/fine_frame.shape[0], 1.])
    shrink[:2, 2] = (shrink[0, 0]-1)/2, (shrink[1, 1]-1)/2
    fine_matrix = (grow @ np.vstack([matrix, [0, 0, 1]]) @ shrink)[:2]
    visible = cv2.warpAffine(np.ones(fine_frame.shape, np.uint8), fine_matrix, size)
    return fine_ref, cv2.warpAffine(fine_frame, fine_matrix, size), visible, scale


def check_box(ref, current, visible, part, light, slack=3):
    import cv2
    import numpy as np

    from vi_inference.illumination import SATURATED, apply_light

    h, w = ref.shape
    x, y = round(part["x"]*w), round(part["y"]*h)
    r, b = min(w, x+round(part["w"]*w)), min(h, y+round(part["h"]*h))
    if min(r-x, b-y) < 14 or not visible[y:b, x:r].all():
        return "REVIEW", "Too small or partly outside the frame. Capture a closer view."
    template = ref[y:b, x:r].astype(np.float32)
    if template.std() < 10:
        return "REVIEW", "Too little reference detail to verify presence."
    # Tolerate a few pixels of residual registration error, not adjacent parts.
    left, top = max(0, x-slack), max(0, y-slack)
    raw = current[top:b+slack, left:r+slack]
    search, ceiling = apply_light(raw, left, top, w, h, light)
    # The photo cannot show anything brighter than its clipping level.
    limited = np.minimum(template, ceiling[y-top:b-top, x-left:r-left])
    if limited.std() < 10:
        return "REVIEW", "Too bright to verify. Reduce glare or exposure."
    scores = cv2.matchTemplate(search, limited, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
    here = np.s_[dy:dy+b-y, dx:dx+r-x]
    sample, limit = search[here], ceiling[here]
    clipped = raw[here] >= SATURATED
    differs = (np.abs(np.minimum(template, limit) - sample) > 40).astype(np.float32)
    changed = float(differs.mean())
    # A small share of changed pixels still matters when it is all in one place.
    window = min(r-x, max(SPOT, (r-x)//5)), min(b-y, max(SPOT, (b-y)//5))
    concentrated = float(cv2.blur(differs, window).max())
    # A clipped pixel hides a change when its true level could be over 40 from the reference.
    hidden = float(np.mean(clipped & (limit < 215) & ((template < 215) | (template > limit+40))))
    if score < .42 and changed > .24:
        return "FAIL", "Possible missing, misplaced or obscured component."
    if part["quantity"] != 1:
        return "REVIEW", "Group count needs manual verification. Mark each part separately."
    if hidden > .12:
        return "REVIEW", "Too bright to verify. Reduce glare or exposure."
    if concentrated > LOCAL_CHANGE:
        return "REVIEW", "One spot differs. Check for damage or a missing piece."
    # A dark part can lose half its brightness without any pixel changing by 40 levels.
    shade = (float(sample.mean())+5) / (float(np.minimum(template, limit).mean())+5)
    if not 1/SHADE_CHANGE < shade < SHADE_CHANGE:
        return "REVIEW", "Brightness differs from the surrounding area. Check the part."
    if score < .80 or changed > .12 or raw[here].std() < 8:
        return "REVIEW", "Appearance differs. Check the part and lighting."
    return "PASS", "Matches the reference area."


def same_colour(ref, current, cast, part, light):
    """Compare colour in reference light, after removing the colour cast of the whole zone."""
    import numpy as np

    h, w = ref.shape[:2]
    x, y = round(part["x"]*w), round(part["y"]*h)
    r, b = max(x+1, round((part["x"]+part["w"])*w)), max(y+1, round((part["y"]+part["h"])*h))
    gain = light[2][0]
    difference = np.abs(ref[y:b, x:r] - current[y:b, x:r]*gain - cast).max(axis=2)
    return float(np.mean(difference > COLOUR_CHANGE)) <= .12


def scan_photo(root, overview, zones, photo):
    photo = upright(photo)
    larger = max(photo.size) > MATCH_SIDE
    return scan(root, overview, zones, reduced(photo, MATCH_SIDE),
                (lambda: reduced(photo, DETAIL_SIDE, "L")) if larger else None)


def scan(root, overview, zones, rgb, detail=None):
    """Check one photo. detail() loads the same photo in greyscale at a higher resolution."""
    import cv2
    import numpy as np

    from vi_inference.illumination import Light

    frame = features(rgb)
    sharpness = cv2.Laplacian(frame[0], cv2.CV_32F).var()
    soft = {"message": "Image too soft. Hold still and refocus."}
    if sharpness < SHARP / 2.5**2:
        return soft
    matches = []
    for zone in zones:
        ref = get_reference(root, overview, zone)[0]
        found = match(frame, ref)
        if found:
            matches.append((*found, zone))
    matches.sort(key=lambda item: item[0], reverse=True)
    if not matches:
        return {"message": "No match. Face one zone squarely and include all edges."}
    votes, matrix, zone = matches[0]
    if len(matches) > 1 and matches[1][0] >= .72 * votes:
        return {"message": "Similar zones detected. Include more distinctive surrounding detail."}
    (ref, _, _), ref_colour = get_reference(root, overview, zone)
    size = ref.shape[::-1]
    visible = cv2.warpAffine(np.ones(frame[0].shape, np.uint8), matrix, size)
    if visible.mean() < .86:
        return {"message": "Zone partly visible. Move back to include all its edges."}
    aligned = cv2.warpAffine(rgb, matrix, size)
    current = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY)
    on = visible.astype(bool)
    light = Light(ref, current, visible)
    # Dim light lowers contrast, and so measured sharpness, by the square of the gain.
    if sharpness * max(1, light.area[0])**2 < SHARP:
        return soft
    if np.mean(np.abs(light.correct_area(current) - ref)[on] > 55) > .36:
        return {"message": "Poor alignment or lighting. Retake the zone from straight ahead."}
    parts = [part for part in zone.get("components", []) if part["required"]]
    colour = chroma(aligned)
    cast = np.median((ref_colour - colour*light.area[0]).reshape(-1, 2), axis=0).clip(-20, 20)
    fine, shape = None, ref.shape
    if detail and any(min(p["w"]*shape[1], p["h"]*shape[0]) < FINE_PART for p in parts):
        fine_ref = get_reference(root, overview, zone, detail_reference)
        if fine_ref.shape[1] >= shape[1]*1.15:
            fine = fine_views(ref, matrix, frame[0].shape, fine_ref, detail())
    checks = []
    for part in parts:
        local = light.around(part)
        if fine and min(part["w"]*shape[1], part["h"]*shape[0]) < FINE_PART:
            status, reason = check_box(*fine[:3], part, local, round(3*fine[3]))
        else:
            status, reason = check_box(ref, current, visible, part, local)
        if status == "PASS" and not same_colour(ref_colour, colour, cast, part, local):
            status, reason = "REVIEW", "Colour differs. Check that the correct part is fitted."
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
            return scan_photo(root, data.overview, data.zones, im)
    except FileNotFoundError as exc:
        raise HTTPException(503, "Reference unavailable") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(422, "Cannot read panel photo") from exc
