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


@lru_cache(maxsize=2)
def load_checkpoint(weights):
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
    limits = torch.tensor([frame.width, frame.height, frame.width, frame.height])
    boxes = (result["boxes"] / limits).clamp(0, 1).tolist()
    return [
        {"label": names[label], "confidence": score, "x1": x1, "y1": y1, "x2": x2, "y2": y2}
        for (x1, y1, x2, y2), label, score in zip(
            boxes, result["labels"].tolist(), result["scores"].tolist(), strict=True
        )
        if x2 > x1 and y2 > y1 and (target is None or names[label] == target)
    ]
