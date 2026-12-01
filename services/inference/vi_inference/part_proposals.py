"""Find every separate part on a photo and suggest a box for each one.

Used by "Teach from one photo": the operator uploads a photo of a panel, Viweb boxes
every component it can see, groups parts that look alike (all bolts, all switches),
and the operator only has to name one part per group.

1. FastSAM ("segment anything", small model) outlines every object in the photo.
2. Outlines become boxes. Specks, the panel itself (very large boxes) and duplicate
   boxes are removed. A box inside a bigger box (a fan blade inside the fan, the
   lever of a switch) is marked ``inner`` so the screen can hide those details.
3. Each box is described with the same YOLO11 backbone the defect check uses and
   boxes with similar appearance and size share a ``group`` number.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

from PIL import Image

from vi_inference.defect_model import backbone_weights, load_backbone
from vi_inference.proposal_schemas import Proposal

model_lock = Lock()

MIN_AREA = 0.0002  # share of the photo; smaller outlines are specks
MAX_AREA = 0.35  # larger outlines are the panel, the background or a whole cabinet
DUPLICATE_IOU = 0.6
CROSSING = 0.15  # overlap share of the smaller box that counts as cutting through it
MAX_PROPOSALS = 300
EMBED_SIZE = 64
SAME_LOOK = 0.86  # cosine similarity of appearance to share a group
INNER_SHARE = 0.8  # share of a box inside a bigger one that makes it a detail of it
SAME_SIZE = 1.8  # largest size ratio (area, either way) to share a group


def proposal_weights() -> str:
    value = os.getenv("VI_PROPOSAL_WEIGHTS", "/opt/viweb/FastSAM-s.pt")
    return value if Path(value).is_file() else "FastSAM-s.pt"


@lru_cache(maxsize=1)
def load_segmenter(weights: str):
    from ultralytics import FastSAM

    return FastSAM(weights)


def outline_boxes(
    photo: Image.Image, imgsz: int = 1024
) -> list[tuple[float, float, float, float, float]]:
    """FastSAM "everything" mode: one (x1, y1, x2, y2, confidence) box per outline, in pixels."""
    with model_lock:
        result = load_segmenter(proposal_weights())(
            photo, device="cpu", imgsz=imgsz, conf=0.2, iou=0.7, retina_masks=False, verbose=False
        )[0]
    if result.boxes is None:
        return []
    return [
        (*box, score)
        for box, score in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), strict=True)
    ]


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def contains(outer, inner, slack: float = 2.0) -> bool:
    return (
        outer[0] - slack <= inner[0]
        and outer[1] - slack <= inner[1]
        and inner[2] <= outer[2] + slack
        and inner[3] <= outer[3] + slack
    )


def clean_boxes(boxes, width: int, height: int):
    """Drop specks, containers and duplicates; keep the most confident of overlapping boxes."""
    area = float(width * height)
    sized = [
        box
        for box in boxes
        if MIN_AREA <= (box[2] - box[0]) * (box[3] - box[1]) / area <= MAX_AREA
        and box[2] - box[0] >= 4
        and box[3] - box[1] >= 4
    ]
    kept = []
    for box in sorted(sized, key=lambda item: -item[4]):
        if all(iou(box, other) < DUPLICATE_IOU for other in kept):
            kept.append(box)
    return without_merged(kept)


def crosses(a, b) -> bool:
    """Partly overlapping (neither contains the other) by a real amount."""
    if contains(a, b) or contains(b, a):
        return False
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return smaller > 0 and ix * iy / smaller > CROSSING


def without_merged(boxes):
    """Remove outlines that merge several parts.

    A real part either contains another box (fan -> blade) or stays clear of it. A box
    that cuts through several others is usually a few parts merged into one outline,
    so the box cutting through the most others goes first, until none cuts through two.
    """
    boxes = list(boxes)
    while boxes:
        counts = [sum(crosses(box, other) for other in boxes if other is not box) for box in boxes]
        worst = max(range(len(boxes)), key=lambda index: (counts[index], -boxes[index][4]))
        if counts[worst] < 2:
            break
        boxes.pop(worst)
    # A box holding two or more parts that have details of their own (switches with
    # levers) is a group of parts; a fan holding plain blades is still one part.
    composite = [box for box in boxes if children(box, boxes)]
    return [
        box for box in boxes if sum(1 for child in children(box, boxes) if child in composite) < 2
    ]


def children(box, boxes):
    size = (box[2] - box[0]) * (box[3] - box[1])
    return [
        other
        for other in boxes
        if other is not box
        and contains(box, other)
        and (other[2] - other[0]) * (other[3] - other[1]) * 1.5 <= size
    ]


def is_inner(box, boxes) -> bool:
    """True when a clearly bigger box holds (nearly all of) this one."""
    size = (box[2] - box[0]) * (box[3] - box[1])
    for other in boxes:
        if other is box or (other[2] - other[0]) * (other[3] - other[1]) < 1.5 * size:
            continue
        ix = max(0.0, min(box[2], other[2]) - max(box[0], other[0]))
        iy = max(0.0, min(box[3], other[3]) - max(box[1], other[1]))
        if size > 0 and ix * iy / size >= INNER_SHARE:
            return True
    return False


def embeddings(photo: Image.Image, boxes):
    """One appearance vector per box (pooled backbone features), unit length."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    if not boxes:
        return torch.empty(0, 0)
    layers = load_backbone(backbone_weights())
    crops = [
        np.asarray(
            photo.crop(tuple(round(v) for v in box[:4])).resize((EMBED_SIZE, EMBED_SIZE)),
            dtype=np.float32,
        )
        for box in boxes
    ]
    vectors = []
    with model_lock:
        for start in range(0, len(crops), 64):
            x = torch.from_numpy(np.stack(crops[start : start + 64])).permute(0, 3, 1, 2) / 255.0
            pooled = []
            for index, layer in enumerate(layers):
                x = layer(x)
                if index in (4, 6):
                    pooled.append(F.adaptive_avg_pool2d(x, 1).flatten(1))
            vectors.append(torch.cat(pooled, dim=1))
    return F.normalize(torch.cat(vectors), dim=1)


def group_alike(boxes, vectors) -> list[int]:
    """Greedy grouping: a box joins the first group it looks like and is about as big as."""
    groups: list[int] = []
    leaders: list[int] = []
    for index, box in enumerate(boxes):
        size = (box[2] - box[0]) * (box[3] - box[1])
        for group, leader in enumerate(leaders):
            lead = boxes[leader]
            lead_size = (lead[2] - lead[0]) * (lead[3] - lead[1])
            ratio = max(size, lead_size) / max(min(size, lead_size), 1e-6)
            if ratio <= SAME_SIZE and float(vectors[index] @ vectors[leader]) >= SAME_LOOK:
                groups.append(group)
                break
        else:
            groups.append(len(leaders))
            leaders.append(index)
    return groups


def propose(photo: Image.Image, names: list[str] | None = None) -> list[Proposal]:
    """Box every part. With ``names``, parts matching a name come back named (OWLv2);
    FastSAM still boxes everything else, unnamed and grouped by look."""
    width, height = photo.size
    area = float(width * height)
    outlines = clean_boxes(outline_boxes(photo), width, height)
    named = []
    if names:
        from vi_inference import part_naming

        named = [
            box
            for box in part_naming.find_named(photo, names, model_lock)
            if (box[2] - box[0]) * (box[3] - box[1]) / area <= MAX_AREA
        ]
    # An outline that is the same part as a named box adds nothing.
    outlines = [box for box in outlines if all(iou(box, other) < DUPLICATE_IOU for other in named)]
    outlines = sorted(outlines, key=lambda box: -box[4])[: max(0, MAX_PROPOSALS - len(named))]

    label_groups = (
        {name: index for index, name in enumerate(dict.fromkeys(names[b[5]] for b in named))}
        if named
        else {}
    )
    look_groups = group_alike(outlines, embeddings(photo, outlines)) if outlines else []
    items = [(box[:5], names[box[5]], label_groups[names[box[5]]]) for box in named] + [
        (box, None, len(label_groups) + group)
        for box, group in zip(outlines, look_groups, strict=True)
    ]
    items.sort(
        key=lambda item: (round(item[0][1] / max(height, 1) * 20), item[0][0])
    )  # reading order
    boxes = [item[0] for item in items]
    return [
        Proposal(
            x1=max(0.0, box[0] / width),
            y1=max(0.0, box[1] / height),
            x2=min(1.0, box[2] / width),
            y2=min(1.0, box[3] / height),
            score=round(min(1.0, box[4]), 4),
            group=group,
            inner=is_inner(box, boxes),
            label=label,
        )
        for box, label, group in items
    ]
