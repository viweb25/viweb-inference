"""Find parts by name: "circuit breaker, busbar, terminal block" -> named boxes.

Uses OWLv2 (google/owlv2-base-patch16-ensemble, Apache-2.0, from Hugging Face), an
open-vocabulary detector: it is given the part names as text and boxes every part that
matches one of them. Unlike FastSAM outlines, OWLv2 boxes whole parts (a circuit breaker,
not its screw, label and lever separately) and says which name fits.

The model runs on this server; photos never leave it. It is slow on CPU (about 30 s
per photo on 4 cores) and is only used while setting up, never on the line.

Scores are relative: a part the model has never seen in this style scores low for
every name, so each name keeps the boxes that score at least half of its best box.
Where boxes for different names overlap, the higher score wins.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from PIL import Image

MIN_SCORE = 0.1  # below this a box is noise for any name
RELATIVE = 0.5  # keep boxes scoring at least this share of the name's best box
SAME_BOX = 0.5  # IoU above which two boxes are the same part
INSIDE = 0.85  # share of a box inside another that counts as "inside"
ROW_FILL = 0.4  # same-named boxes filling this share of a bigger box make it a row, not a part
MAX_NAMES = 20
PROMPT = "a photo of a {}"


def naming_model() -> Path:
    return Path(os.getenv("VI_NAMING_MODEL", "/opt/viweb/owlv2"))


def available() -> bool:
    if not (naming_model() / "config.json").is_file():
        return False
    try:
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=1)
def load(path: str):
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    processor = Owlv2Processor.from_pretrained(path, use_fast=False)
    model = Owlv2ForObjectDetection.from_pretrained(path).eval()
    torch.set_grad_enabled(False)
    return processor, model


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def inside(inner, outer) -> bool:
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    size = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return size > 0 and ix * iy / size >= INSIDE


def keep_best(boxes):
    """Per name, drop weak boxes; then one box per part (highest score across names);
    then drop boxes around a row of parts (a box holding two or more boxes of its own name).

    ``boxes`` are (x1, y1, x2, y2, score, name_index) in pixels.
    """
    best: dict[int, float] = {}
    for box in boxes:
        best[box[5]] = max(best.get(box[5], 0.0), box[4])
    strong = [box for box in boxes if box[4] >= max(MIN_SCORE, RELATIVE * best[box[5]])]
    kept = []
    for box in sorted(strong, key=lambda item: -item[4]):
        if all(box_iou(box, other) < SAME_BOX for other in kept):
            kept.append(box)
    return [box for box in kept if not is_row(box, kept)]


def area(box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def is_row(box, boxes) -> bool:
    """A box around several parts of its own name that fill much of it (a row of
    breakers), not a part with small same-named details (a busbar and its teeth)."""
    inner = [
        other for other in boxes if other is not box and other[5] == box[5] and inside(other, box)
    ]
    return len(inner) >= 2 and sum(area(other) for other in inner) >= ROW_FILL * area(box)


def find_named(photo: Image.Image, names: list[str], lock) -> list[tuple]:
    """Boxes (x1, y1, x2, y2, score, name_index) in pixels for parts matching ``names``."""
    import torch

    processor, model = load(str(naming_model()))
    width, height = photo.size
    side = max(width, height)  # OWLv2 pads the photo to a square
    inputs = processor(
        text=[[PROMPT.format(name) for name in names]], images=photo, return_tensors="pt"
    )
    with lock, torch.no_grad():
        output = model(**inputs)
    result = processor.post_process_object_detection(
        output, threshold=MIN_SCORE, target_sizes=torch.tensor([[side, side]])
    )[0]
    boxes = []
    for (x1, y1, x2, y2), score, label in zip(
        result["boxes"].tolist(), result["scores"].tolist(), result["labels"].tolist(), strict=True
    ):
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(width), x2), min(float(height), y2)
        if x2 - x1 >= 4 and y2 - y1 >= 4:
            boxes.append((x1, y1, x2, y2, float(score), int(label)))
    return keep_best(boxes)
