"""Expand one (or a few) labelled photos into a varied YOLO training set.

One-shot training lets an operator label a single photo and still get a usable
detector. Training directly on one image overfits immediately, so this module
synthesises a few hundred labelled variations of it:

* views     - zoomed, shifted, rotated and flipped framings of the original photo.
              These cover "same camera, same station" with small changes.
* pastes    - every marked part cut out and placed on other backgrounds at new
              sizes and angles. These cover "different setup / new station".
* negatives - the photo with its parts painted out, so the model also learns
              what is *not* a part (fewer false alarms on the empty fixture).

Every sample additionally gets random lighting, colour, blur, noise and JPEG
artefacts. Only Pillow is used so the module runs anywhere the worker runs, and a
fixed seed makes every generated dataset reproducible.

Important for operators: mark *every* instance of the part in the photo.
Unmarked instances become "background" and teach the model to ignore them.
"""

from __future__ import annotations

import io
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageOps, ImageStat

# (class_id, x1, y1, x2, y2) in pixel coordinates of the image it belongs to.
Box = tuple[int, float, float, float, float]
# Affine matrix (a, b, c, d, e, f): x' = a*x + b*y + c, y' = d*x + e*y + f.
Affine = tuple[float, float, float, float, float, float]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_BOX_PX = 4
# A part cut by the frame edge is kept when at least this much stays visible,
# dropped when almost nothing is visible, and the sample is retried in between
# (a half-visible unlabeled part would teach the model the wrong thing).
KEEP_VISIBLE = 0.6
DROP_VISIBLE = 0.15


class OneShotInputError(ValueError):
    """The photos or settings cannot produce a one-shot dataset."""


@dataclass(frozen=True)
class OneShotSettings:
    samples: int = 300
    validation_samples: int = 60
    max_side: int = 960
    max_rotation: float = 15.0
    flip_horizontal: bool = True
    flip_vertical: bool = False
    backgrounds: bool = True
    seed: int = 0

    LIMITS = {
        "samples": (20, 10000),
        "validation_samples": (10, 1000),
        "max_side": (256, 2048),
        "max_rotation": (0.0, 180.0),
    }

    @classmethod
    def from_options(cls, value: object, seed: int | None = None) -> OneShotSettings:
        """Read the job's ``one_shot`` option: ``true`` or a dict of overrides."""
        values: dict = {} if value is True else value if isinstance(value, dict) else None
        if values is None:
            raise OneShotInputError("one_shot must be true or a settings object.")
        known = {field.name: field for field in fields(cls)}
        unknown = set(values) - set(known)
        if unknown:
            raise OneShotInputError(f"Unknown one-shot settings: {', '.join(sorted(unknown))}")
        if seed is not None and "seed" not in values:
            values = {**values, "seed": seed}
        parsed = {}
        for name, raw in values.items():
            default = known[name].default
            if isinstance(default, bool):
                if not isinstance(raw, bool):
                    raise OneShotInputError(f"one_shot.{name} must be true or false.")
                parsed[name] = raw
                continue
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise OneShotInputError(f"one_shot.{name} must be a number.")
            low, high = cls.LIMITS.get(name, (-(2**31), 2**31 - 1))
            if not low <= raw <= high:
                raise OneShotInputError(f"one_shot.{name} must be between {low} and {high}.")
            parsed[name] = type(default)(raw)
        return cls(**parsed)


# --------------------------------------------------------------------------- geometry


def _compose(*matrices: Affine) -> Affine:
    """Compose affine matrices; the last one is applied first."""
    result: Affine = (1, 0, 0, 0, 1, 0)
    for a2, b2, c2, d2, e2, f2 in matrices:
        a1, b1, c1, d1, e1, f1 = result
        result = (
            a1 * a2 + b1 * d2,
            a1 * b2 + b1 * e2,
            a1 * c2 + b1 * f2 + c1,
            d1 * a2 + e1 * d2,
            d1 * b2 + e1 * e2,
            d1 * c2 + e1 * f2 + f1,
        )
    return result


def _invert(matrix: Affine) -> Affine:
    a, b, c, d, e, f = matrix
    det = a * e - b * d
    return (e / det, -b / det, (b * f - c * e) / det, -d / det, a / det, (c * d - a * f) / det)


def _translate(x: float, y: float) -> Affine:
    return (1, 0, x, 0, 1, y)


def _scale(x: float, y: float) -> Affine:
    return (x, 0, 0, 0, y, 0)


def _rotate(degrees: float) -> Affine:
    r = math.radians(degrees)
    return (math.cos(r), -math.sin(r), 0, math.sin(r), math.cos(r), 0)


def _shear(degrees: float) -> Affine:
    return (1, math.tan(math.radians(degrees)), 0, 0, 1, 0)


def _apply(matrix: Affine, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = matrix
    return a * x + b * y + c, d * x + e * y + f


def map_boxes(boxes: Iterable[Box], matrix: Affine, width: int, height: int) -> list[Box] | None:
    """Move boxes through ``matrix`` and clip them to the output frame.

    Returns ``None`` when a part ends up partly visible in an ambiguous way, so the
    caller can try a different framing instead of training on a wrong label.
    """
    mapped: list[Box] = []
    for class_id, x1, y1, x2, y2 in boxes:
        corners = [_apply(matrix, x, y) for x, y in ((x1, y1), (x2, y1), (x1, y2), (x2, y2))]
        xs, ys = [p[0] for p in corners], [p[1] for p in corners]
        left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
        area = (right - left) * (bottom - top)
        cl, ct = max(left, 0.0), max(top, 0.0)
        cr, cb = min(right, float(width)), min(bottom, float(height))
        visible = max(cr - cl, 0.0) * max(cb - ct, 0.0) / area if area > 0 else 0.0
        if visible >= KEEP_VISIBLE and cr - cl >= MIN_BOX_PX and cb - ct >= MIN_BOX_PX:
            mapped.append((class_id, cl, ct, cr, cb))
        elif visible > DROP_VISIBLE:
            return None
    return mapped


def _overlaps(box: Sequence[float], others: Iterable[Sequence[float]], margin: float = 0) -> bool:
    x1, y1, x2, y2 = box
    return any(
        x1 - margin < ox2 and ox1 < x2 + margin and y1 - margin < oy2 and oy1 < y2 + margin
        for ox1, oy1, ox2, oy2 in others
    )


def output_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    factor = min(1.0, max_side / max(width, height))
    return max(32, round(width * factor)), max(32, round(height * factor))


def _noise(size: tuple[int, int], sigma: float, rng: random.Random) -> Image.Image:
    """Zero-mean (around 128) grey noise drawn from ``rng`` so samples stay reproducible."""
    noise = Image.frombytes("L", size, rng.randbytes(size[0] * size[1]))
    gain = sigma / 73.9  # standard deviation of uniform bytes
    return noise.point(lambda p: max(0, min(255, round(128 + (p - 128) * gain))))


# ---------------------------------------------------------------------------- sources


def _mean_colour(image: Image.Image) -> tuple[int, int, int]:
    return tuple(round(channel) for channel in ImageStat.Stat(image).mean[:3])


def _feather_mask(size: tuple[int, int], fraction: float = 0.04,
                  edge: int | None = None) -> Image.Image:
    """Opaque rectangle whose border fades out over ``edge`` pixels."""
    width, height = size
    edge = edge or max(1, round(min(width, height) * fraction))
    mask = Image.new("L", size, 0)
    if width > 2 * edge and height > 2 * edge:
        ImageDraw.Draw(mask).rectangle((edge, edge, width - edge - 1, height - edge - 1), fill=255)
        return mask.filter(ImageFilter.GaussianBlur(edge / 2))
    return Image.new("L", size, 255)


def remove_parts(image: Image.Image, boxes: Sequence[Box]) -> Image.Image:
    """Paint over every labelled part with nearby background ("clean plate")."""
    plate = image.copy()
    width, height = image.size
    taken, fades = [], []
    for _, x1, y1, x2, y2 in boxes:
        pad_x, pad_y = (x2 - x1) * 0.1 + 4, (y2 - y1) * 0.1 + 4
        taken.append((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y))
        # The soft edge must stay inside the padding so the part is fully covered.
        fades.append(max(1, math.floor(min(pad_x, pad_y) / 3)))
    for (left, top, right, bottom), fade in zip(taken, fades):
        left, top = max(0, math.floor(left)), max(0, math.floor(top))
        right, bottom = min(width, math.ceil(right)), min(height, math.ceil(bottom))
        w, h = right - left, bottom - top
        if w <= 0 or h <= 0:
            continue
        patch = None
        for dx, dy in ((-w, 0), (w, 0), (0, -h), (0, h), (-w, -h), (w, h), (w, -h), (-w, h)):
            nl, nt = left + dx, top + dy
            candidate = (nl, nt, nl + w, nt + h)
            if 0 <= nl and 0 <= nt and nl + w <= width and nt + h <= height:
                if not _overlaps(candidate, taken):
                    patch = image.crop(candidate)
                    break
        if patch is None:
            ring = image.crop((max(0, left - w // 2), max(0, top - h // 2),
                               min(width, right + w // 2), min(height, bottom + h // 2)))
            patch = Image.new("RGB", (w, h), _mean_colour(ring))
        plate.paste(patch, (left, top), _feather_mask((w, h), edge=fade))
    return plate


@dataclass
class Source:
    image: Image.Image
    boxes: list[Box]
    plate: Image.Image

    @classmethod
    def build(cls, image: Image.Image, boxes: Sequence[Box]) -> Source:
        image = image.convert("RGB")
        return cls(image, list(boxes), remove_parts(image, boxes) if boxes else image)


def boxes_from_snapshot(photo_boxes: Iterable[dict], class_ids: dict[str, int], part_name: str,
                        width: int, height: int) -> list[Box]:
    """Convert dashboard boxes (normalized ``start``/``end`` corners) to pixel boxes."""
    boxes: list[Box] = []
    for box in photo_boxes:
        a, b = box["start"], box["end"]
        x1, x2 = sorted((float(a["x"]) * width, float(b["x"]) * width))
        y1, y2 = sorted((float(a["y"]) * height, float(b["y"]) * height))
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)
        if x2 - x1 >= MIN_BOX_PX and y2 - y1 >= MIN_BOX_PX:
            boxes.append((class_ids[box.get("label") or part_name], x1, y1, x2, y2))
    return boxes


def load_backgrounds(directory: Path | None, limit: int = 200) -> list[Image.Image]:
    """Optional real backgrounds (other stations, empty fixtures) for paste samples."""
    if directory is None or not directory.is_dir():
        return []
    images = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        try:
            with Image.open(path) as image:
                image.draft("RGB", (1024, 1024))
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail((1024, 1024))
                images.append(image)
        except (OSError, Image.DecompressionBombError):
            continue
        if len(images) >= limit:
            break
    return images


# -------------------------------------------------------------------------- generator


class SampleGenerator:
    """Produce labelled variations of the given sources, one sample per call."""

    def __init__(self, sources: Sequence[Source], settings: OneShotSettings, rng: random.Random,
                 backgrounds: Sequence[Image.Image] = ()):
        if not any(source.boxes for source in sources):
            raise OneShotInputError("Mark at least one part on the photo before training.")
        self.sources = list(sources)
        self.labelled = [source for source in sources if source.boxes]
        self.settings = settings
        self.rng = rng
        self.backgrounds = list(backgrounds)
        self.patches = [
            (class_id, source.image.crop((round(x1), round(y1), round(x2), round(y2))), source)
            for source in self.labelled
            for class_id, x1, y1, x2, y2 in source.boxes
        ]
        recipes = [(self._view, 0.45), (self._whole, 0.15), (self._negative, 0.08)]
        if settings.backgrounds:
            recipes.append((self._paste, 0.32))
        self.recipes, self.weights = zip(*recipes)

    def sample(self) -> tuple[Image.Image, list[Box]]:
        for _ in range(12):
            recipe = self.rng.choices(self.recipes, self.weights)[0]
            result = recipe()
            if result is not None:
                image, boxes = result
                return self._photometric(image), boxes
        image, boxes = self._whole(jitter=False)
        return self._photometric(image), boxes

    # -- recipes ------------------------------------------------------------------

    def _view(self) -> tuple[Image.Image, list[Box]] | None:
        """Zoom into the photo around a part: same station, new framing."""
        return self._frame(self.rng.choice(self.labelled), zoom=(1.1, 3.0), focus_part=True)

    def _whole(self, jitter: bool = True) -> tuple[Image.Image, list[Box]]:
        """The full photo with mild movement, as the camera would normally see it."""
        source = self.rng.choice(self.labelled)
        if not jitter:
            return self._frame(source, zoom=(1.0, 1.0), focus_part=False, still=True)
        return self._frame(source, zoom=(0.8, 1.15), focus_part=False) or self._whole(jitter=False)

    def _negative(self) -> tuple[Image.Image, list[Box]] | None:
        """The station with the parts painted out: teaches what is not a part."""
        source = self.rng.choice(self.sources)
        empty = Source(source.plate, [], source.plate)
        return self._frame(empty, zoom=(1.0, 2.5), focus_part=False)

    def _paste(self) -> tuple[Image.Image, list[Box]] | None:
        """Place cut-out parts on a different background: a new setup."""
        reference = self.rng.choice(self.labelled)
        width, height = output_size(*reference.image.size, self.settings.max_side)
        canvas = self._background(width, height)
        placed: list[Box] = []
        for _ in range(self.rng.randint(1, 4)):
            class_id, patch, source = self.rng.choice(self.patches)
            # Same pixel scale the part has in its own resized photo, then 0.6x-1.6x.
            resized = output_size(*source.image.size, self.settings.max_side)
            working = resized[0] / source.image.width
            factor = working * math.exp(self.rng.uniform(math.log(0.6), math.log(1.6)))
            limit = min(0.9 * width / patch.width, 0.9 * height / patch.height)
            factor = min(factor, limit)
            size = (max(MIN_BOX_PX, round(patch.width * factor)),
                    max(MIN_BOX_PX, round(patch.height * factor)))
            piece = self._light(patch.resize(size, Image.Resampling.BILINEAR))
            mask = _feather_mask(size)
            if self.settings.flip_horizontal and self.rng.random() < 0.5:
                piece, mask = ImageOps.mirror(piece), ImageOps.mirror(mask)
            if self.settings.flip_vertical and self.rng.random() < 0.5:
                piece, mask = ImageOps.flip(piece), ImageOps.flip(mask)
            angle = self.rng.uniform(-self.settings.max_rotation, self.settings.max_rotation)
            if abs(angle) > 0.5:
                piece = piece.rotate(angle, Image.Resampling.BILINEAR, expand=True)
                mask = mask.rotate(angle, Image.Resampling.BILINEAR, expand=True)
            if piece.width >= width or piece.height >= height:
                continue
            for _ in range(15):
                x = self.rng.randint(0, width - piece.width)
                y = self.rng.randint(0, height - piece.height)
                box = (x, y, x + piece.width, y + piece.height)
                if not _overlaps(box, [b[1:] for b in placed], margin=2):
                    canvas.paste(piece, (x, y), mask)
                    placed.append((class_id, *map(float, box)))
                    break
        return (canvas, placed) if placed else None

    # -- building blocks ----------------------------------------------------------

    def _frame(self, source: Source, zoom: tuple[float, float], focus_part: bool,
               still: bool = False) -> tuple[Image.Image, list[Box]] | None:
        settings, rng = self.settings, self.rng
        src_w, src_h = source.image.size
        width, height = output_size(src_w, src_h, settings.max_side)
        z = math.exp(rng.uniform(math.log(zoom[0]), math.log(zoom[1])))
        scale = width / src_w * z
        seen_w, seen_h = width / scale, height / scale
        if focus_part and source.boxes:
            _, x1, y1, x2, y2 = rng.choice(source.boxes)
            # Keep the chosen part inside the frame when it fits; otherwise centre it.
            low_x, high_x = x2 - seen_w / 2, x1 + seen_w / 2
            low_y, high_y = y2 - seen_h / 2, y1 + seen_h / 2
            cx = rng.uniform(low_x, high_x) if low_x < high_x else (x1 + x2) / 2
            cy = rng.uniform(low_y, high_y) if low_y < high_y else (y1 + y2) / 2
        else:
            room_x, room_y = max(src_w - seen_w, 0) / 2, max(src_h - seen_h, 0) / 2
            cx = src_w / 2 + rng.uniform(-room_x, room_x) + rng.uniform(-0.05, 0.05) * src_w
            cy = src_h / 2 + rng.uniform(-room_y, room_y) + rng.uniform(-0.05, 0.05) * src_h
        if still:
            cx, cy = src_w / 2, src_h / 2
        angle = 0.0 if still else rng.uniform(-settings.max_rotation, settings.max_rotation)
        shear = 0.0 if still else rng.uniform(-4, 4)
        flip_x = -1 if not still and settings.flip_horizontal and rng.random() < 0.5 else 1
        flip_y = -1 if not still and settings.flip_vertical and rng.random() < 0.5 else 1
        stretch = 1.0 if still else math.exp(rng.uniform(-0.08, 0.08))
        matrix = _compose(
            _translate(width / 2, height / 2),
            _rotate(angle),
            _shear(shear),
            _scale(scale * flip_x * stretch, scale * flip_y / stretch),
            _translate(-cx, -cy),
        )
        boxes = map_boxes(source.boxes, matrix, width, height)
        if boxes is None or (focus_part and not boxes):
            return None
        image = source.image.transform(
            (width, height), Image.Transform.AFFINE, _invert(matrix),
            Image.Resampling.BILINEAR, fillcolor=self._fill(source.image),
        )
        return image, boxes

    def _fill(self, image: Image.Image) -> tuple[int, int, int]:
        if self.rng.random() < 0.7:
            return _mean_colour(image)
        return tuple(self.rng.randint(0, 255) for _ in range(3))

    def _background(self, width: int, height: int) -> Image.Image:
        roll = self.rng.random()
        if self.backgrounds and roll < 0.4:
            image = self.rng.choice(self.backgrounds)
            return ImageOps.fit(image, (width, height), Image.Resampling.BILINEAR,
                                centering=(self.rng.random(), self.rng.random()))
        if roll < 0.7:
            source = self.rng.choice(self.sources)
            empty = Source(source.plate, [], source.plate)
            image, _ = self._frame(empty, zoom=(1.0, 2.0), focus_part=False)
            image = image.resize((width, height), Image.Resampling.BILINEAR)
            return self._shift_hue(image, self.rng.randint(-60, 60))
        return self._synthetic(width, height)

    def _synthetic(self, width: int, height: int) -> Image.Image:
        """A plain texture standing in for an unknown station surface."""
        rng = self.rng
        dark = tuple(rng.randint(0, 150) for _ in range(3))
        light = tuple(min(255, c + rng.randint(40, 120)) for c in dark)
        kind = rng.choice(("gradient", "blotches", "stripes", "solid"))
        if kind == "gradient":
            grey = Image.linear_gradient("L").rotate(rng.uniform(0, 360), expand=False)
            grey = grey.resize((width, height), Image.Resampling.BILINEAR)
        elif kind == "blotches":
            grey = _noise((max(4, width // 24), max(4, height // 24)), 70, rng)
            grey = grey.resize((width, height), Image.Resampling.BICUBIC)
        elif kind == "stripes":
            grey = Image.new("L", (width, height), 0)
            draw = ImageDraw.Draw(grey)
            step = rng.randint(12, 80)
            for offset in range(0, width + height, step * 2):
                draw.polygon([(offset, 0), (offset + step, 0), (offset + step - height, height),
                              (offset - height, height)], fill=255)
            grey = grey.filter(ImageFilter.GaussianBlur(2))
        else:
            grey = Image.new("L", (width, height), 128)
        image = ImageOps.colorize(grey, dark, light)
        noise = _noise((width, height), rng.uniform(5, 25), rng).convert("RGB")
        return ImageChops.add(image, noise, scale=1, offset=-128)

    def _light(self, image: Image.Image) -> Image.Image:
        """Small lighting change for a single pasted part."""
        image = ImageEnhance.Brightness(image).enhance(self.rng.uniform(0.8, 1.2))
        return ImageEnhance.Contrast(image).enhance(self.rng.uniform(0.85, 1.15))

    @staticmethod
    def _shift_hue(image: Image.Image, shift: int) -> Image.Image:
        if not shift:
            return image
        hue, saturation, value = image.convert("HSV").split()
        hue = hue.point(lambda p: (p + shift) % 256)
        return Image.merge("HSV", (hue, saturation, value)).convert("RGB")

    def _photometric(self, image: Image.Image) -> Image.Image:
        """Camera and lighting differences: exposure, colour, focus, sensor noise, JPEG."""
        rng = self.rng
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.65, 1.35))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.7, 1.3))
        image = ImageEnhance.Color(image).enhance(rng.uniform(0.6, 1.4))
        if rng.random() < 0.25:
            image = self._shift_hue(image, rng.randint(-10, 10))
        if rng.random() < 0.2:
            gamma = rng.uniform(0.7, 1.4)
            image = image.point(lambda p: round(255 * (p / 255) ** gamma))
        roll = rng.random()
        if roll < 0.25:
            image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.6)))
        elif roll < 0.4:
            image = ImageEnhance.Sharpness(image).enhance(rng.uniform(1.5, 2.5))
        if rng.random() < 0.3:
            noise = _noise(image.size, rng.uniform(6, 22), rng).convert("RGB")
            image = ImageChops.add(image, noise, scale=1, offset=-128)
        if rng.random() < 0.25:
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=rng.randint(35, 80))
            buffer.seek(0)
            image = Image.open(buffer).convert("RGB")
        return image


# ---------------------------------------------------------------------------- dataset


def _write_sample(images: Path, labels: Path, stem: str, image: Image.Image,
                  boxes: Sequence[Box]) -> None:
    width, height = image.size
    image.save(images / f"{stem}.jpg", "JPEG", quality=92)
    lines = []
    for class_id, x1, y1, x2, y2 in boxes:
        lines.append(
            f"{class_id} {(x1 + x2) / 2 / width:.9f} {(y1 + y2) / 2 / height:.9f} "
            f"{(x2 - x1) / width:.9f} {(y2 - y1) / height:.9f}\n"
        )
    (labels / f"{stem}.txt").write_text("".join(lines))


def write_dataset(root: Path, sources: Sequence[Source], settings: OneShotSettings,
                  backgrounds: Sequence[Image.Image] = ()) -> dict[str, int]:
    """Write ``train`` and ``valid`` YOLO splits under ``root``; return sample counts.

    Validation samples come from an independently seeded generator, so they are new
    framings rather than copies of training images. With one photo that is the best
    available estimate; add correction photos to make validation more honest.
    """
    counts = {}
    plan = {
        "train": (settings.samples, settings.seed),
        "valid": (settings.validation_samples, settings.seed + 104729),
    }
    for split, (count, seed) in plan.items():
        images, labels = root / split / "images", root / split / "labels"
        images.mkdir(parents=True)
        labels.mkdir()
        generator = SampleGenerator(sources, settings, random.Random(seed), backgrounds)
        written = 0
        if split == "train":
            # The real photos always train as they are (resized to the working size).
            for index, source in enumerate(sources):
                size = output_size(*source.image.size, settings.max_side)
                factor = size[0] / source.image.width
                scaled = [(c, x1 * factor, y1 * factor, x2 * factor, y2 * factor)
                          for c, x1, y1, x2, y2 in source.boxes]
                image = source.image.resize(size, Image.Resampling.BILINEAR)
                _write_sample(images, labels, f"original-{index:03d}", image, scaled)
                written += 1
        for index in range(count):
            image, boxes = generator.sample()
            _write_sample(images, labels, f"{split}-{index:05d}", image, boxes)
            written += 1
        counts[split] = written
    return counts
