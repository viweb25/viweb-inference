"""Turn saved dashboard annotations into YOLO datasets and train queued jobs."""

import asyncio
import errno
import hashlib
import json
import logging
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import asyncpg
from PIL import Image, ImageOps, UnidentifiedImageError

from vi_inference import one_shot

logger = logging.getLogger(__name__)
WORKER_LOCK = 8700419


def split_photos(photos, part_name, options=None):
    """Hold out photos with diverse labels while keeping every class in training."""
    options = options or {}
    seed = options.get("seed")
    validation_percent = options.get("validation_percent", 20)
    test_percent = options.get("test_percent", 10)

    def order(photo):
        digest = photo["digest"]
        return digest if seed is None else hashlib.sha256(f"{seed}:{digest}".encode()).hexdigest()

    ordered = sorted(photos, key=order)
    positive = [photo for photo in ordered if photo["boxes"]]
    negative = [photo for photo in ordered if not photo["boxes"]]
    labels = {
        photo["id"]: {box.get("label") or part_name for box in photo["boxes"]}
        for photo in positive
    }
    remaining = Counter(label for names in labels.values() for label in names)
    def holdout(pool, counts, target):
        selected = []
        covered = set()
        for _ in range(target):
            candidates = [
                photo for photo in pool
                if all(counts[label] > 1 for label in labels[photo["id"]])
            ]
            if not candidates:
                break
            photo = max(candidates, key=lambda item: len(labels[item["id"]] - covered))
            names = labels[photo["id"]]
            covered.update(names)
            counts.subtract(names)
            selected.append(photo)
            pool.remove(photo)
        return selected, covered

    positive_count = len(positive)
    validation_target = max(1, round(positive_count * validation_percent / 100))
    test_target = max(1, round(positive_count * test_percent / 100))
    valid, _ = holdout(positive, remaining, validation_target)
    test = []
    if test_percent and len(photos) >= 5:
        test_candidates = positive.copy()
        test, covered = holdout(test_candidates, remaining.copy(), test_target)
        if covered == set(remaining):
            positive = test_candidates
        else:
            test = []
    negative_count = (
        max(1, round(len(negative) * validation_percent / 100)) if len(negative) >= 2 else 0
    )
    test_negative_count = min(
        len(negative) - negative_count - 1,
        max(1, round(len(negative) * test_percent / 100)),
    ) if test and len(negative) > negative_count + 1 else 0
    end = negative_count + test_negative_count
    splits = {"train": positive + negative[end:], "valid": valid + negative[:negative_count]}
    if test:
        splits["test"] = test + negative[negative_count:end]
    return splits


class TrainingInputError(Exception):
    pass


class TrainerFailed(RuntimeError):
    """The trainer process exited unsuccessfully; ``log`` is the end of its output."""

    def __init__(self, returncode, log=""):
        super().__init__(f"Detector trainer exited with code {returncode}\n{log}")
        self.returncode = returncode
        self.log = log


GENERIC_FAILURE = "The detector could not train on these photos. Check the images and try again."
OUT_OF_MEMORY = (
    "The training server ran out of memory. Try fewer photos, a smaller image size "
    "or a smaller batch."
)
DISK_FULL = "The training server's disk is full. Contact support to free up space."
MISCONFIGURED = "The training server is misconfigured. Contact support."
# Matched against the end of the trainer's log (Python tracebacks end in "Type: message").
MEMORY_SIGNS = re.compile(
    r"^(\w+\.)*\w*(MemoryError|OutOfMemoryError)\b|out of memory|Cannot allocate memory",
    re.MULTILINE | re.IGNORECASE,
)
DISK_SIGNS = re.compile(r"No space left on device")
IMPORT_SIGNS = re.compile(r"^(ModuleNotFoundError|ImportError)\b", re.MULTILINE)
SIGKILL_EXIT = 128 + 9  # how shells report a SIGKILL, e.g. from the kernel OOM killer


def failure_message(exc):
    """Explain why training failed in words an operator can act on.

    The full exception and trainer log stay in the worker log; this only picks the hint.
    """
    chain = []
    while exc is not None and exc not in chain:
        chain.append(exc)
        exc = exc.__cause__ or exc.__context__
    log = "".join(item.log for item in chain if isinstance(item, TrainerFailed))
    killed = any(
        isinstance(item, TrainerFailed) and (item.returncode < 0 or item.returncode == SIGKILL_EXIT)
        for item in chain
    )
    if killed or any(isinstance(item, MemoryError) for item in chain) or MEMORY_SIGNS.search(log):
        return OUT_OF_MEMORY
    if DISK_SIGNS.search(log) or any(
        isinstance(item, OSError) and item.errno == errno.ENOSPC for item in chain
    ):
        return DISK_FULL
    if IMPORT_SIGNS.search(log) or any(isinstance(item, ImportError) for item in chain):
        return MISCONFIGURED
    return GENERIC_FAILURE


def log_tail(path, size=4000):
    try:
        with path.open("rb") as file:
            file.seek(max(0, file.seek(0, os.SEEK_END) - size))
            return file.read().decode(errors="replace")
    except OSError:
        return ""


def photo_path(image_root, job, snapshot, photo):
    suffix = "jpg" if photo["media_type"] == "image/jpeg" else "png"
    return (
        image_root / snapshot["org_id"] / str(job["dataset_id"]) / photo["id"]
        / f"{photo['digest']}.{suffix}"
    )


def check_photo(source, photo):
    """Fail with an operator-friendly message when a saved photo cannot be read."""
    try:
        with Image.open(source) as image:
            image.load()
            # Upright as the browser showed it while the boxes were drawn.
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        name = photo.get("filename") or photo["id"]
        raise TrainingInputError(
            f"Cannot read {name}. Re-upload that photo and try again."
        ) from exc


def class_names(snapshot):
    part_name = snapshot["part_name"]
    return sorted({
        box.get("label") or part_name
        for photo in snapshot["photos"]
        for box in photo["boxes"]
    })


def write_manifest(root, names, counts, evaluation_source):
    manifest = root / "data.yaml"
    manifest.write_text(
        json.dumps(
            {
                "path": ".",
                "train": "train/images",
                "val": "valid/images",
                "names": names,
                **({"test": "test/images"} if counts.get("test") else {}),
            }
        )
    )
    (root / "dataset_report.json").write_text(json.dumps({
        "train_images": counts["train"],
        "validation_images": counts["valid"],
        "test_images": counts.get("test", 0),
        "evaluation_source": evaluation_source,
    }))
    return manifest


def write_annotated_split(directory, photos, image_root, job, snapshot, class_ids):
    images = directory / "images"
    labels = directory / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    for photo in photos:
        stem = photo["id"]
        source = photo_path(image_root, job, snapshot, photo)
        check_photo(source, photo)
        shutil.copyfile(source, images / f"{stem}{source.suffix}")
        lines = []
        for box in photo["boxes"]:
            a, b = box["start"], box["end"]
            x, y = (a["x"] + b["x"]) / 2, (a["y"] + b["y"]) / 2
            width, height = abs(a["x"] - b["x"]), abs(a["y"] - b["y"])
            class_id = class_ids[box.get("label") or snapshot["part_name"]]
            lines.append(f"{class_id} {x:.9f} {y:.9f} {width:.9f} {height:.9f}\n")
        (labels / f"{stem}.txt").write_text("".join(lines))


def make_dataset(root, image_root, job, snapshot):
    """Export named parts and YOLO's normalized center/size coordinates."""
    options = snapshot.get("options") or {}
    training = [photo for photo in snapshot["photos"] if not photo.get("holdout")]
    holdout = [photo for photo in snapshot["photos"] if photo.get("holdout")]
    names = class_names(snapshot)
    class_ids = {name: index for index, name in enumerate(names)}
    if options.get("one_shot"):
        counts = make_one_shot_dataset(root, image_root, job, snapshot, training, class_ids)
        evaluation_source = "synthetic_validation"
    else:
        split_options = {**options, "test_percent": 0} if holdout else options
        splits = split_photos(training, snapshot["part_name"], split_options)
        for split, photos in splits.items():
            write_annotated_split(root / split, photos, image_root, job, snapshot, class_ids)
        counts = {split: len(photos) for split, photos in splits.items()}
        evaluation_source = "automatic_test" if counts.get("test") else "validation"
    if holdout:
        write_annotated_split(root / "test", holdout, image_root, job, snapshot, class_ids)
        counts["test"] = len(holdout)
        evaluation_source = "reserved_test"
    return write_manifest(root, names, counts, evaluation_source)


def make_one_shot_dataset(root, image_root, job, snapshot, photos, class_ids):
    """Expand one (or a few) labelled photos into a generated training set.

    Every photo with parts becomes a source for crops, new framings and cut-out parts;
    photos without parts add empty-station backgrounds. See ``one_shot`` for details.
    """
    options = snapshot.get("options") or {}
    part_name = snapshot["part_name"]
    if not class_ids:
        raise TrainingInputError("Draw a box around the part on the photo before training.")
    try:
        settings = one_shot.OneShotSettings.from_options(options["one_shot"], options.get("seed"))
    except one_shot.OneShotInputError as exc:
        raise TrainingInputError(str(exc)) from exc
    sources = []
    for photo in photos:
        image = check_photo(photo_path(image_root, job, snapshot, photo), photo)
        boxes = one_shot.boxes_from_snapshot(photo["boxes"], class_ids, part_name, *image.size)
        if photo["boxes"] and not boxes:
            name = photo.get("filename") or photo["id"]
            raise TrainingInputError(
                f"The boxes on {name} are too small. Draw them around the part."
            )
        sources.append(one_shot.Source.build(image, boxes))
    background_dir = os.getenv("VI_ONE_SHOT_BACKGROUND_DIR")
    backgrounds = one_shot.load_backgrounds(Path(background_dir)) if background_dir else []
    try:
        counts = one_shot.write_dataset(root, sources, settings, backgrounds)
    except one_shot.OneShotInputError as exc:
        raise TrainingInputError(str(exc)) from exc
    logger.info("Job %s: one-shot dataset %s from %d photo(s)", job["id"], counts, len(sources))
    return counts


async def train(job, image_root, run_root, epochs, connection):
    snapshot = json.loads(job["snapshot"])
    options = snapshot.get("options") or {}
    rtdetr = options.get("engine") == "rtdetr"
    pretrained = os.getenv("VI_TRAINING_WEIGHTS")
    if rtdetr:
        starter = Path(os.getenv("VI_RTDETR_MODEL", "/opt/viweb/rtdetr"))
        if not (starter / "model.safetensors").is_file():
            raise TrainingInputError(
                "Build the current inference image to install the RT-DETR starter weights."
            )
    elif options.get("pretrained", True) and pretrained and not Path(pretrained).is_file():
        raise TrainingInputError(
            "The Hugging Face starter weights are missing from the training worker."
        )
    output = run_root / snapshot["org_id"] / str(job["id"])
    output.mkdir(parents=True)
    weights_cache = run_root / "pretrained"
    weights_cache.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="vi-training-") as directory:
        manifest = await asyncio.to_thread(make_dataset, Path(directory), image_root, job, snapshot)
        if await training_cancelled(connection, job["id"]):
            return
        settings = Path(directory) / "training.json"
        settings.write_text(json.dumps({
            key: value for key, value in options.items() if key not in {
                "version_name", "notes", "max_minutes", "validation_percent", "test_percent",
                "min_box_px", "preset", "one_shot", "engine",
            }
        }))
        with (output / "training.log").open("wb") as log:
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "vi_inference.train_rtdetr" if rtdetr else "vi_inference.train_detector",
                "--data",
                str(manifest),
                "--runs",
                str(output),
                "--epochs",
                str(epochs),
                "--options",
                str(settings),
                # "0" (first GPU) on a GPU server; CPU training suits a few hundred images.
                "--device",
                os.getenv("VI_TRAINING_DEVICE", "cpu"),
                cwd=weights_cache,
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                async with asyncio.timeout(options.get("max_minutes", 120) * 60):
                    while process.returncode is None:
                        if await training_cancelled(connection, job["id"]):
                            return
                        try:
                            await asyncio.wait_for(process.wait(), timeout=2)
                        except TimeoutError:
                            continue
                    if process.returncode != 0:
                        log.flush()
                        raise TrainerFailed(
                            process.returncode, log_tail(output / "training.log")
                        )
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
        if await training_cancelled(connection, job["id"]):
            return
        shutil.copyfile(manifest.parent / "dataset_report.json", output / "dataset_report.json")
        publish_checkpoints(output, rtdetr)


def publish_checkpoints(output, rtdetr):
    """Move the finished trainer's checkpoints to where the API and inference serve them.

    Both trainers write into ``object-detection/weights`` while they run, so a half-trained
    model is never served. ``best.*`` moves last: once it exists, the run is a trained model.
    """
    weights = output / "object-detection" / "weights"
    checkpoint = weights / ("best.zip" if rtdetr else "best.pt")
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise RuntimeError("Detector did not produce a checkpoint")
    if rtdetr and (weights / "last.zip").is_file():
        (weights / "last.zip").replace(output / "last.zip")
    checkpoint.replace(output / checkpoint.name)


async def training_cancelled(connection, job_id):
    status = await connection.fetchval("SELECT status FROM training_jobs WHERE id = $1", job_id)
    return status == "cancelled"


async def run():
    url = os.environ["DATABASE_URL"].replace("postgresql+asyncpg://", "postgresql://", 1)
    image_root = Path(os.environ["VI_TRAINING_IMAGE_DIR"]).resolve()
    run_root = Path(os.environ["VI_TRAINING_RUN_DIR"]).resolve()
    epochs = int(os.getenv("VI_TRAINING_EPOCHS", "20"))
    if epochs < 1:
        raise ValueError("VI_TRAINING_EPOCHS must be positive")
    connection = await asyncpg.connect(url)
    try:
        await connection.execute("SELECT pg_advisory_lock($1::bigint)", WORKER_LOCK)
        await connection.execute("""
            UPDATE training_jobs SET status = 'failed', finished_at = now(),
                error = 'The training worker restarted. Start training again.'
            WHERE status = 'running'
        """)
        while True:
            job = await connection.fetchrow("""
                UPDATE training_jobs SET status = 'running', started_at = now()
                WHERE id = (
                    SELECT id FROM training_jobs WHERE status = 'queued'
                    ORDER BY created_at, id LIMIT 1 FOR UPDATE SKIP LOCKED
                ) RETURNING id, dataset_id, snapshot
            """)
            if not job:
                await asyncio.sleep(2)
                continue
            status, error = "succeeded", None
            try:
                await train(job, image_root, run_root, epochs, connection)
            except TrainingInputError as exc:
                logger.warning("Invalid input for training job %s: %s", job["id"], exc)
                status, error = "failed", str(exc)
            except TimeoutError:
                logger.exception("Training job %s timed out", job["id"])
                status, error = "failed", (
                    "Training reached its time limit. Try a smaller photo set or a longer limit."
                )
            except Exception as exc:
                logger.exception("Training job %s failed", job["id"])
                status, error = "failed", failure_message(exc)
            await connection.execute(
                """
                UPDATE training_jobs SET status = $2, error = $3, finished_at = now()
                WHERE id = $1 AND status = 'running'
            """,
                job["id"],
                status,
                error,
            )
    finally:
        await connection.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run())
