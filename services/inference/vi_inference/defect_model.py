"""Learn what a GOOD part looks like from one photo, then find anything different.

Teaching ("one-photo defect check"):
  1. The operator marks one or more inspection areas on a photo of a good part.
  2. Each area is split into many slightly shifted, tilted, re-lit and blurred
     variations, so normal camera and lighting changes are learned as "good".
  3. Every variation goes through the backbone of the YOLO model the platform
     already ships (no download, works offline). Each small patch of the area
     becomes one feature vector; together they form the area's "memory of good".
  4. Simulated repeat photos of the good part (small moves, light changes) are
     scored to find how different a good photo can look. That sets the threshold.

Inspecting:
  1. The area is located again in the new photo (template matching), so a part
     that moved a little on the line is still checked in the right place.
  2. Every patch is compared with the closest "good" patch at about the same
     position, so a missing hole counts even though plain surface exists elsewhere.
     Patches far from anything good form the heatmap; regions above the threshold become defect
     boxes, and the photo FAILs when any area has a defect.

This is the PatchCore idea (Roth et al., 2022) with a small, local backbone and
position-aware matching. Scratches, dents, stains and extra material stand out
strongly. Small *missing* details (a hole, a clip) score lower: raise sensitivity
("strictness") for those.
"""

from __future__ import annotations

import base64
import fcntl
import io
import json
import math
import os
import random
import re
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

from PIL import Image, ImageEnhance, ImageFilter
from pydantic import ValidationError

from vi_inference.defect_schemas import (
    Area,
    AreaInfo,
    AreaResult,
    Defect,
    DefectModelInfo,
    InspectionResult,
)

model_lock = Lock()

FORMAT_VERSION = 3
# Long side of an inspection area inside the network; a multiple of the stride.
AREA_SIDE = 256
# YOLO11 backbone layers at stride 4, 8 and 16: fine edges up to small shapes.
FEATURE_LAYERS = (2, 4, 6)
FEATURE_DIMS = 128  # fixed random projection keeps distances, cuts memory and time
TEACH_VARIATIONS = 16  # "split one photo into many" for the memory of good
CHECK_VARIATIONS = 8  # simulated repeat photos that set the threshold
# The threshold is the worst score of simulated repeat photos of the good part, plus margin.
THRESHOLD_MARGIN = 1.1
LOCAL_RADIUS = 3  # feature cells (x4 px): how far a good detail may sit from its place
SEARCH_MARGIN = 0.12  # how far (fraction of the area) a part may move
MIN_DEFECT_FRACTION = 0.0015  # specks below this share of an area are boxed only if alone
SAFE_ID = re.compile(r"[A-Za-z0-9-]{1,64}")  # use with fullmatch


class DefectInputError(ValueError):
    """The photo or areas cannot be used."""


# ----------------------------------------------------------------------------- backbone


def backbone_weights() -> str:
    for name in ("VI_DEFECT_BACKBONE", "VI_YOLO_WEIGHTS", "VI_TRAINING_WEIGHTS"):
        value = os.getenv(name)
        if value and Path(value).suffix == ".pt" and Path(value).is_file():
            return value
    return "yolo11n.pt"


@lru_cache(maxsize=1)
def load_backbone(weights: str):
    import torch
    from ultralytics import YOLO

    network = YOLO(weights, task="detect").model.float().eval()
    layers = network.model[: max(FEATURE_LAYERS) + 1]
    if any(getattr(layer, "f", -1) != -1 for layer in layers):
        raise RuntimeError("The backbone layers are not sequential")
    torch.set_grad_enabled(False)
    return layers


@lru_cache(maxsize=4)
def projection(channels: int):
    import torch

    generator = torch.Generator().manual_seed(20261130)
    return torch.randn(channels, FEATURE_DIMS, generator=generator) / math.sqrt(FEATURE_DIMS)


def patch_features(images: list[Image.Image]):
    """Return (N, H, W, FEATURE_DIMS) local features at stride 4 for same-sized RGB images.

    Each layer is normalized per position, so lighting and contrast changes matter less
    than changes in shape, and every layer counts equally.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    layers = load_backbone(backbone_weights())
    batch = torch.from_numpy(np.stack([np.asarray(image, dtype=np.float32) for image in images]))
    x = batch.permute(0, 3, 1, 2) / 255.0
    kept = []
    for index, layer in enumerate(layers):
        x = layer(x)
        if index in FEATURE_LAYERS:
            kept.append(x)
    size = kept[0].shape[-2:]
    maps = []
    for feature in kept:
        if feature.shape[-2:] != size:
            feature = F.interpolate(feature, size=size, mode="bilinear", align_corners=False)
        maps.append(F.normalize(F.avg_pool2d(feature, 3, stride=1, padding=1), dim=1))
    combined = torch.cat(maps, dim=1).permute(0, 2, 3, 1)
    return (combined @ projection(combined.shape[-1])).contiguous()


def local_distance(features, memory, radius: int = None):
    """Distance from each patch to the closest GOOD patch at (about) the same position.

    ``features`` is (H, W, C) for one photo, ``memory`` is (V, H, W, C) for the good
    variations. Comparing only nearby positions (+-``radius`` cells) means a missing
    hole is caught even though plain surface exists elsewhere on the part.
    """
    import torch
    import torch.nn.functional as F

    radius = LOCAL_RADIUS if radius is None else radius
    height, width, _ = features.shape
    padded = F.pad(memory.permute(0, 3, 1, 2), (radius,) * 4, mode="replicate")
    current = features.permute(2, 0, 1)[None]
    best = torch.full((height, width), float("inf"))
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            window = padded[:, :, dy : dy + height, dx : dx + width]
            best = torch.minimum(best, ((window - current) ** 2).sum(dim=1).min(dim=0).values)
    return best.sqrt()


# ------------------------------------------------------------------------ preparation


def area_size(width: int, height: int) -> tuple[int, int]:
    """Network input size for an area of this pixel size (multiples of 32)."""
    factor = AREA_SIDE / max(width, height)
    return (
        max(64, round(width * factor / 32) * 32),
        max(64, round(height * factor / 32) * 32),
    )


def pixel_box(area: Area, width: int, height: int) -> tuple[int, int, int, int]:
    x1, x2 = sorted((area.x1, area.x2))
    y1, y2 = sorted((area.y1, area.y2))
    box = (
        math.floor(x1 * width),
        math.floor(y1 * height),
        math.ceil(x2 * width),
        math.ceil(y2 * height),
    )
    if box[2] - box[0] < 16 or box[3] - box[1] < 16:
        raise DefectInputError("Each inspection area must be at least 16 pixels wide and tall.")
    return box


def variations(
    photo: Image.Image, box: tuple[int, int, int, int], size: tuple[int, int], count: int, seed: int
) -> list[Image.Image]:
    """The good area as a slightly different camera would see it.

    Each variation is cut from the real photo around the area, so tilted and shifted
    versions show real surroundings instead of filled-in corners. Changes go up to
    +-3 degrees, +-3% shift, +-15% light and a little blur.
    """
    rng = random.Random(seed)
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    pad_x, pad_y = round(width * 0.1) + 2, round(height * 0.1) + 2
    context = photo.crop(
        (x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y)
    )  # may extend past the photo
    images = [photo.crop(box).resize(size, Image.Resampling.BILINEAR)]
    for _ in range(count - 1):
        image = context.rotate(
            rng.uniform(-3, 3),
            Image.Resampling.BILINEAR,
            translate=(rng.uniform(-0.03, 0.03) * width, rng.uniform(-0.03, 0.03) * height),
        ).crop((pad_x, pad_y, pad_x + width, pad_y + height))
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.85, 1.15))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.88, 1.12))
        if rng.random() < 0.3:
            image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
        images.append(image.resize(size, Image.Resampling.BILINEAR))
    return images


def repeat_photos(
    photo: Image.Image, box: tuple[int, int, int, int], size: tuple[int, int], count: int, seed: int
) -> list[Image.Image]:
    """Good area as the same camera sees it again: whole-pixel moves and light changes.

    No tilt or blur here: those resample the image, which a real repeat photo does not,
    and would push the threshold up until real defects slip under it.
    """
    rng = random.Random(seed)
    x1, y1, x2, y2 = box
    reach_x, reach_y = max(1, round((x2 - x1) * 0.02)), max(1, round((y2 - y1) * 0.02))
    images = []
    for _ in range(count):
        dx, dy = rng.randint(-reach_x, reach_x), rng.randint(-reach_y, reach_y)
        image = photo.crop((x1 + dx, y1 + dy, x2 + dx, y2 + dy))
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.9, 1.1))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.92, 1.08))
        images.append(image.resize(size, Image.Resampling.BILINEAR))
    return images


def smooth_map(scores, size: tuple[int, int]):
    """Upsample a patch score grid to ``size`` (w, h) and soften it."""
    import torch
    import torch.nn.functional as F

    grid = scores[None, None]
    upsampled = F.interpolate(grid, size=(size[1], size[0]), mode="bilinear", align_corners=False)
    sigma = 4.0
    radius = int(3 * sigma)
    kernel = torch.exp(-((torch.arange(-radius, radius + 1) ** 2) / (2 * sigma * sigma)))
    kernel = (kernel / kernel.sum()).float()
    padded = F.pad(upsampled, (radius, radius, radius, radius), mode="replicate")
    blurred = F.conv2d(padded, kernel.view(1, 1, 1, -1))
    blurred = F.conv2d(blurred, kernel.view(1, 1, -1, 1))
    return blurred[0, 0]


def locate(photo, reference, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Find where the taught area is in a new photo (the part may have moved a little)."""
    import cv2
    import numpy as np

    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    margin_x, margin_y = round(width * SEARCH_MARGIN), round(height * SEARCH_MARGIN)
    left, top = max(0, x1 - margin_x), max(0, y1 - margin_y)
    right, bottom = min(photo.width, x2 + margin_x), min(photo.height, y2 + margin_y)
    if right - left < width or bottom - top < height:
        return box
    window = np.asarray(photo.crop((left, top, right, bottom)).convert("L"))
    template = np.asarray(reference.convert("L").resize((width, height)))
    scores = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (dx, dy) = cv2.minMaxLoc(scores)
    if best < 0.3:  # nothing similar nearby: keep the taught position
        return box
    return (left + dx, top + dy, left + dx + width, top + dy + height)


# ------------------------------------------------------------------------------ store


def model_root() -> Path:
    return Path(os.getenv("VI_DEFECT_MODEL_DIR", "/var/lib/viweb-defects")).resolve()


def model_dir(org_id: str, model_id: str) -> Path:
    if not SAFE_ID.fullmatch(org_id) or not SAFE_ID.fullmatch(model_id):
        raise ValueError("Invalid model id")
    return model_root() / org_id / model_id


@dataclass
class TaughtArea:
    area: Area
    size: tuple[int, int]
    threshold: float
    memory: object  # torch tensor (variations, H, W, C) of good features
    reference: Image.Image


def teach(photo: Image.Image, areas: list[Area], seed: int = 0) -> tuple[list[TaughtArea], float]:
    started = time.monotonic()
    taught = []
    for index, area in enumerate(areas):
        box = pixel_box(area, photo.width, photo.height)
        crop = photo.crop(box)
        size = area_size(*crop.size)
        with model_lock:
            good = patch_features(variations(photo, box, size, TEACH_VARIATIONS, seed + index))
            check = patch_features(
                repeat_photos(photo, box, size, CHECK_VARIATIONS, seed + 7919 + index)
            )
            worst = [
                float(smooth_map(local_distance(features, good), crop.size).max())
                for features in check
            ]
        threshold = max(worst) * THRESHOLD_MARGIN
        taught.append(TaughtArea(area, size, threshold, good, crop))
    return taught, time.monotonic() - started


_save_locks: dict[str, Lock] = {}
_save_locks_guard = Lock()


@contextmanager
def write_lock(directory: Path):
    """One writer per model: a thread lock in this process, a file lock across workers."""
    with _save_locks_guard:
        lock = _save_locks.setdefault(str(directory), Lock())
    directory.parent.mkdir(parents=True, exist_ok=True)
    with lock, open(directory.with_name(f".{directory.name}.lock"), "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def save(directory: Path, taught: list[TaughtArea], seconds: float) -> DefectModelInfo:
    """Write into a fresh staging folder next to the model, then swap it in by rename."""
    import torch

    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{directory.name}.", suffix=".tmp", dir=directory.parent)
    )
    info = DefectModelInfo(
        areas=[
            AreaInfo(
                **item.area.model_dump(),
                threshold=item.threshold,
                patches=int(item.memory.shape[0] * item.memory.shape[1] * item.memory.shape[2]),
            )
            for item in taught
        ],
        created_at=time.time(),
        teach_seconds=round(seconds, 2),
    )
    torch.save([item.memory.to(torch.float16) for item in taught], staging / "memory.pt")
    for index, item in enumerate(taught):
        item.reference.save(staging / f"area-{index}.png")
    (staging / "model.json").write_text(
        json.dumps(
            {
                "version": FORMAT_VERSION,
                "info": info.model_dump(),
                "sizes": [list(item.size) for item in taught],
            }
        )
    )
    with write_lock(directory):
        if directory.exists():
            old = Path(
                tempfile.mkdtemp(prefix=f".{directory.name}.", suffix=".old", dir=directory.parent)
            )
            directory.replace(old)  # replaces the empty folder made by mkdtemp
            staging.replace(directory)
            for file in old.iterdir():
                file.unlink()
            old.rmdir()
        else:
            staging.replace(directory)
        load_model.cache_clear()
    return info


@lru_cache(maxsize=8)
def load_model(directory: str, stamp: float) -> list[TaughtArea]:
    import torch

    path = Path(directory)
    meta = json.loads((path / "model.json").read_text())
    if meta.get("version") != FORMAT_VERSION:
        raise DefectInputError("This defect check was taught by an older version. Teach it again.")
    info = DefectModelInfo.model_validate(meta["info"])
    memories = torch.load(path / "memory.pt", weights_only=True)
    taught = []
    for index, (area, size, memory) in enumerate(
        zip(info.areas, meta["sizes"], memories, strict=True)
    ):
        with Image.open(path / f"area-{index}.png") as reference:
            reference.load()
            taught.append(
                TaughtArea(
                    Area(**area.model_dump(include=set(Area.model_fields))),
                    tuple(size),
                    area.threshold,
                    memory.float(),
                    reference.convert("RGB"),
                )
            )
    return taught


def read_info(directory: Path) -> DefectModelInfo | None:
    try:
        meta = json.loads((directory / "model.json").read_text())
        return DefectModelInfo.model_validate(meta["info"])
    except (OSError, ValueError, KeyError, ValidationError):
        return None


def inspect(
    photo: Image.Image,
    taught: list[TaughtArea],
    sensitivity: float | list[float],
    heatmap: bool,
) -> InspectionResult:
    """Check every taught area; ``sensitivity`` may be one value or one per area."""
    import torch

    levels = sensitivity if isinstance(sensitivity, list) else [sensitivity] * len(taught)
    if len(levels) != len(taught):
        raise DefectInputError("Give one sensitivity per taught area.")
    canvas = torch.zeros(photo.height, photo.width) if heatmap else None
    areas, defects = [], []
    for index, item in enumerate(taught):
        # Sensitivity 0.5 uses the taught threshold; 1.0 halves it (strict), 0.0 is 1.5x.
        factor = 1.5 - levels[index]
        box = locate(photo, item.reference, pixel_box(item.area, photo.width, photo.height))
        crop = photo.crop(box)
        with model_lock:
            features = patch_features([crop.resize(item.size, Image.Resampling.BILINEAR)])[0]
            scores = local_distance(features, item.memory)
        heat = smooth_map(scores, crop.size) / (item.threshold * factor)
        worst = float(heat.max())
        if canvas is not None:
            x1, y1, x2, y2 = box
            canvas[y1:y2, x1:x2] = torch.maximum(canvas[y1:y2, x1:x2], heat[: y2 - y1, : x2 - x1])
        found = area_defects(heat.numpy(), box, photo.size, index)
        defects.extend(found)
        x1, y1, x2, y2 = box
        areas.append(
            AreaResult(
                area=index,
                name=item.area.name,
                decision="FAIL" if found else "PASS",
                score=round(worst, 4),
                x1=x1 / photo.width,
                y1=y1 / photo.height,
                x2=x2 / photo.width,
                y2=y2 / photo.height,
            )
        )
    return InspectionResult(
        decision="FAIL" if defects else "PASS",
        score=round(max(area.score for area in areas), 4),
        areas=areas,
        defects=sorted(defects, key=lambda defect: -defect.score),
        heatmap=heatmap_png(canvas.numpy()) if canvas is not None else None,
    )


def area_defects(heat, box, photo_size, index) -> list[Defect]:
    """Boxes around the regions at or above the threshold (heat >= 1).

    Specks smaller than ``MIN_DEFECT_FRACTION`` of the area are not boxed on their own,
    but an area whose worst score crosses the threshold always gets at least one box,
    so its decision (FAIL) and its score (> 1 fails) never disagree.
    """
    import cv2
    import numpy as np

    mask = (heat >= 1.0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x0, y0 = box[0], box[1]
    width, height = photo_size
    minimum = MIN_DEFECT_FRACTION * heat.shape[0] * heat.shape[1]
    kept = [label for label in range(1, count) if stats[label][4] >= minimum]
    if count > 1 and not kept:
        # Only specks crossed the threshold. The area's score is still above 1, so it
        # must not PASS: report the speck holding the worst score as the defect.
        kept = [int(labels[np.unravel_index(int(heat.argmax()), heat.shape)])]
    found = []
    for label in kept:
        left, top, w, h, _ = stats[label]
        region = heat[top : top + h, left : left + w]
        found.append(
            Defect(
                area=index,
                score=round(float(region.max()), 4),
                x1=(x0 + left) / width,
                y1=(y0 + top) / height,
                x2=min(1.0, (x0 + left + w) / width),
                y2=min(1.0, (y0 + top + h) / height),
            )
        )
    return found


def heatmap_png(canvas, max_side: int = 640) -> str:
    """Transparent overlay: invisible where normal, yellow to red as it nears or passes a defect."""
    import cv2
    import numpy as np

    height, width = canvas.shape
    factor = min(1.0, max_side / max(width, height))
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    small = cv2.resize(canvas, size, interpolation=cv2.INTER_AREA)
    level = np.clip((small - 0.5) / 0.7, 0, 1)  # starts showing at half the threshold
    colour = cv2.applyColorMap((255 - level * 170).astype(np.uint8), cv2.COLORMAP_HOT)
    rgba = np.dstack([colour[..., ::-1], (level * 170).astype(np.uint8)])
    buffer = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
