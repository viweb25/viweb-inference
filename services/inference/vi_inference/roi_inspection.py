"""Golden-reference inspection: align a new photo to the reference, then look inside it.

1. Alignment: ORB keypoints are matched between the golden reference and the new photo,
   and a similarity transform (move, turn, scale) is fitted with RANSAC. The share of
   matches that agree is the alignment confidence. Too few agreeing matches means the
   photo shows something else (or nothing): it is reported as not aligned, never passed.
2. The new photo is warped into the reference frame, so every region drawn on the
   reference applies to the same place on the part.
3. On the aligned photo the project's trained detector finds parts and the one-photo
   defect check scores its taught areas. Region rules are judged by the API.
"""

from __future__ import annotations

import base64
import io
import math
import os
from pathlib import Path

from PIL import Image

from vi_inference.roi_schemas import Alignment, RoiDetection, RoiEngineResult

MIN_INLIERS = 12
MIN_INLIER_SHARE = 0.25
MAX_SCALE_CHANGE = 2.0
FEATURES = 4000
WORK_SIDE = 1600  # keypoints are found on images scaled to at most this side


def _gray(image: Image.Image, side: int):
    import numpy as np

    factor = min(1.0, side / max(image.size))
    small = image.convert("L").resize(
        (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
    )
    return np.asarray(small), factor


def align(reference: Image.Image, photo: Image.Image) -> tuple[Alignment, object | None]:
    """Fit photo -> reference. Returns the alignment report and the 2x3 matrix (or None)."""
    import cv2
    import numpy as np

    ref, ref_factor = _gray(reference, WORK_SIDE)
    new, new_factor = _gray(photo, WORK_SIDE)
    orb = cv2.ORB_create(nfeatures=FEATURES)
    ref_points, ref_desc = orb.detectAndCompute(ref, None)
    new_points, new_desc = orb.detectAndCompute(new, None)
    if ref_desc is None or new_desc is None or len(ref_points) < 8 or len(new_points) < 8:
        return Alignment(
            ok=False, confidence=0.0, inliers=0, reason="Too little detail to align."
        ), None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(new_desc, ref_desc, k=2)
    good = [
        m for m, *rest in (p for p in pairs if p) if not rest or m.distance < 0.8 * rest[0].distance
    ]
    if len(good) < MIN_INLIERS:
        return Alignment(
            ok=False,
            confidence=0.0,
            inliers=len(good),
            reason="The photo does not match the golden reference.",
        ), None
    source = np.float32([new_points[m.queryIdx].pt for m in good]) / new_factor
    target = np.float32([ref_points[m.trainIdx].pt for m in good]) / ref_factor
    matrix, mask = cv2.estimateAffinePartial2D(
        source,
        target,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.0,
        maxIters=4000,
        confidence=0.995,
    )
    inliers = int(mask.sum()) if mask is not None else 0
    share = inliers / len(good)
    if matrix is None or inliers < MIN_INLIERS or share < MIN_INLIER_SHARE:
        return Alignment(
            ok=False,
            confidence=round(share, 3),
            inliers=inliers,
            reason="The photo could not be lined up with the golden reference.",
        ), None
    scale = math.hypot(matrix[0, 0], matrix[1, 0])
    if not 1 / MAX_SCALE_CHANGE <= scale <= MAX_SCALE_CHANGE:
        return Alignment(
            ok=False,
            confidence=round(share, 3),
            inliers=inliers,
            reason="The part looks much bigger or smaller than in the golden reference.",
        ), None
    angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    return Alignment(
        ok=True,
        confidence=round(share, 3),
        inliers=inliers,
        shift_x=round(float(matrix[0, 2]), 1),
        shift_y=round(float(matrix[1, 2]), 1),
        rotation=round(angle, 2),
        scale=round(scale, 4),
    ), matrix


def warp(photo: Image.Image, matrix, size: tuple[int, int]) -> Image.Image:
    import cv2
    import numpy as np

    array = cv2.warpAffine(
        np.asarray(photo.convert("RGB")),
        matrix,
        size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return Image.fromarray(array)


def jpeg(image: Image.Image, quality: int = 90) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def preview(image: Image.Image, max_side: int = 1280) -> str:
    small = image.copy()
    small.thumbnail((max_side, max_side))
    return "data:image/jpeg;base64," + base64.b64encode(jpeg(small, 82)).decode()


def reference_path(root: Path, org_id: str, model_id: str) -> Path:
    return root / "references" / org_id / f"{model_id}.png"


def run_roi_inspection(
    reference: Image.Image,
    photo: Image.Image,
    weights: Path | None,
    confidence: float,
    defect_dir: Path | None,
    sensitivities: list[float] | None,
) -> RoiEngineResult:
    from vi_inference import defect_model
    from vi_inference.object_detection import detect

    alignment, matrix = align(reference, photo)
    if matrix is None:
        return RoiEngineResult(alignment=alignment)
    aligned = warp(photo, matrix, reference.size)
    detections = None
    if weights is not None:
        detections = [
            RoiDetection(**item.model_dump())
            for item in detect(str(weights), jpeg(aligned), None, confidence)
        ]
    defects = None
    meta = defect_dir / "model.json" if defect_dir else None
    if meta is not None and meta.is_file():
        taught = defect_model.load_model(str(defect_dir), meta.stat().st_mtime)
        levels = sensitivities if sensitivities is not None else [0.5] * len(taught)
        defects = defect_model.inspect(aligned, taught, levels, heatmap=True)
    return RoiEngineResult(
        alignment=alignment, detections=detections, defects=defects, aligned_image=preview(aligned)
    )


def defect_model_root() -> Path:
    return Path(os.getenv("VI_DEFECT_MODEL_DIR", "/var/lib/viweb-defects")).resolve()
