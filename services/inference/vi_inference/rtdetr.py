"""Load a trained, portable RT-DETR checkpoint for local inference."""

from functools import lru_cache
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

MODEL_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
SOURCE = "https://huggingface.co/PekingU/rtdetr_r18vd"
# RT-DETR has no NMS of its own; two queries can land on one part, and the extra box
# could stand in for a missing part when parts are counted.
NMS_IOU = 0.5


def class_nms(boxes, scores, labels, iou=NMS_IOU):
    """Indices (best first) kept by per-class NMS; torchvision when installed."""
    try:
        from torchvision.ops import batched_nms
    except ImportError:
        from vi_inference.detection_metrics import class_nms as numpy_nms

        return torch.as_tensor(numpy_nms(boxes.numpy(), scores.numpy(), labels.numpy(), iou))
    return batched_nms(boxes.float(), scores.float(), labels, iou)


def save_checkpoint(path, model, processor):
    with TemporaryDirectory(dir=path.parent) as directory:
        root = Path(directory)
        model.save_pretrained(root, safe_serialization=True)
        processor.save_pretrained(root)
        archive = root / path.name
        with ZipFile(archive, "w") as bundle:
            for name in MODEL_FILES:
                bundle.write(root / name, name)
            bundle.writestr(
                "README.txt", f"RT-DETR R18 fine-tuned with Vision Studio.\n"
                f"Base checkpoint: {SOURCE}\nBase license: Apache-2.0\n",
            )
        archive.replace(path)


def load_checkpoint(weights):
    """The model and processor in ``weights``; reloaded when the file is replaced."""
    stat = Path(weights).stat()
    return _load_checkpoint(str(weights), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=2)
def _load_checkpoint(weights, mtime_ns, size):
    with TemporaryDirectory() as directory, ZipFile(weights) as bundle:
        root = Path(directory)
        for name in MODEL_FILES:
            with bundle.open(name) as source, (root / name).open("wb") as target:
                copyfileobj(source, target)
        model = RTDetrForObjectDetection.from_pretrained(
            root, local_files_only=True, use_safetensors=True
        )
        processor = RTDetrImageProcessor.from_pretrained(root, local_files_only=True)
    return model.eval(), processor


def predict(weights, frame, target, confidence):
    model, processor = load_checkpoint(weights)
    names = model.config.id2label
    if target is not None and target not in names.values():
        raise ValueError("Target class is missing from the configured model")
    with torch.inference_mode():
        outputs = model(**processor(images=frame, return_tensors="pt"))
    result = processor.post_process_object_detection(
        outputs, threshold=confidence, target_sizes=[(frame.height, frame.width)]
    )[0]
    keep = class_nms(result["boxes"], result["scores"], result["labels"])
    limits = torch.tensor([frame.width, frame.height, frame.width, frame.height])
    boxes = (result["boxes"][keep] / limits).clamp(0, 1).tolist()
    return [
        {"label": names[label], "confidence": score, "x1": x1, "y1": y1, "x2": x2, "y2": y2}
        for (x1, y1, x2, y2), label, score in zip(
            boxes, result["labels"][keep].tolist(), result["scores"][keep].tolist(), strict=True
        )
        if x2 > x1 and y2 > y1 and (target is None or names[label] == target)
    ]
