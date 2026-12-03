"""Fine-tune Hugging Face RT-DETR on the samples prepared by the training worker."""

import argparse
import csv
import json
import logging
import math
import os
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from transformers import RTDetrConfig, RTDetrForObjectDetection, RTDetrImageProcessor

from vi_inference.detection_metrics import detection_metrics
from vi_inference.rtdetr import class_nms, load_checkpoint, save_checkpoint

# Ultralytics' names, so the API's progress score and the app's quality bar read both engines.
METRICS = ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")
# The detection endpoints' default confidence: precision and recall are reported there.
CONFIDENCE = 0.5
# RT-DETR's own fine-tuning recipe (AdamW). The app's lr0, batch and weight_decay defaults
# are tuned for YOLO's SGD; lr0=0.01 would be ~100x too high here.
DEFAULTS = {"lr": 1e-4, "backbone_lr": 1e-5, "weight_decay": 1e-4, "batch": 4}
SANE_LR = (1e-6, 1e-3)  # an lr0 inside this range was chosen for RT-DETR and is kept
MAX_BATCH = 8
USED_OPTIONS = {
    "epochs", "imgsz", "batch", "patience", "seed", "pretrained", "lr0",
    "rtdetr_lr", "rtdetr_backbone_lr", "rtdetr_weight_decay",
}
logger = logging.getLogger("vi_inference.train_rtdetr")


class LabeledPhotos(Dataset):
    def __init__(self, images):
        self.images = sorted(path for path in images.iterdir() if path.is_file())

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        annotations = []
        label_file = path.parent.parent / "labels" / f"{path.stem}.txt"
        for row in label_file.read_text().splitlines():
            category, x, y, width, height = row.split()
            x, y, width, height = map(float, (x, y, width, height))
            width *= image.width
            height *= image.height
            annotations.append({
                "category_id": int(category),
                "bbox": [x * image.width - width / 2, y * image.height - height / 2, width, height],
                "area": width * height,
                "iscrowd": 0,
            })
        return image, {"image_id": index, "annotations": annotations}


def epoch_loss(model, batches, device, optimizer=None):
    model.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in batches:
            targets = [
                {key: value.to(device) for key, value in row.items()} for row in batch["labels"]
            ]
            loss = model(pixel_values=batch["pixel_values"].to(device), labels=targets).loss
            if not torch.isfinite(loss):
                raise ValueError("RT-DETR returned a non-finite loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += float(loss.detach()) * len(targets)
    return total / len(batches.dataset)


def evaluate(model, batches, device, processor):
    """Loss and YOLO-style precision, recall, mAP50 and mAP50-95 on one split.

    Predictions go through the same per-class NMS as inference; boxes are compared in the
    photos' own pixels.
    """
    model.eval()
    total, predictions, truths = 0.0, [], []
    with torch.no_grad():
        for batch in batches:
            targets = [
                {key: value.to(device) for key, value in row.items()} for row in batch["labels"]
            ]
            outputs = model(pixel_values=batch["pixel_values"].to(device), labels=targets)
            if not torch.isfinite(outputs.loss):
                raise ValueError("RT-DETR returned a non-finite loss")
            total += float(outputs.loss) * len(targets)
            sizes = [tuple(target["orig_size"].tolist()) for target in targets]
            found = processor.post_process_object_detection(
                outputs, threshold=0.0, target_sizes=sizes
            )
            for result, target, (height, width) in zip(found, targets, sizes, strict=True):
                boxes, scores, labels = (result[key].cpu() for key in ("boxes", "scores", "labels"))
                keep = class_nms(boxes, scores, labels)
                predictions.append(
                    (boxes[keep].numpy(), scores[keep].numpy(), labels[keep].numpy())
                )
                # Labels are normalized (centre x, centre y, width, height).
                cx, cy, w, h = (
                    target["boxes"].cpu() * torch.tensor([width, height, width, height])
                ).unbind(-1)
                corners = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)
                truths.append((corners.numpy(), target["class_labels"].cpu().numpy()))
    scores = detection_metrics(predictions, truths, CONFIDENCE)
    return total / len(batches.dataset), scores


def optimizer_settings(options):
    """Learning rates, weight decay and batch size for RT-DETR from the job's options.

    ``rtdetr_*`` options are used as given. ``lr0`` is used only inside ``SANE_LR``; other
    YOLO-only options are ignored, and every change is logged to the training log.
    """
    chosen = dict(DEFAULTS)
    lr0 = options.get("lr0")
    if lr0 is not None and SANE_LR[0] <= lr0 <= SANE_LR[1]:
        chosen["lr"], chosen["backbone_lr"] = lr0, lr0 / 10
    elif lr0 is not None:
        logger.info(
            "Ignoring lr0=%s (tuned for YOLO); RT-DETR uses lr=%s, backbone lr=%s",
            lr0, chosen["lr"], chosen["backbone_lr"],
        )
    for key in ("lr", "backbone_lr", "weight_decay"):
        value = options.get(f"rtdetr_{key}")
        if value is not None and 0 <= value <= 0.01:
            chosen[key] = value
    batch = int(options.get("batch", chosen["batch"]))
    if batch > MAX_BATCH:
        logger.info("Lowering batch from %s to %s for RT-DETR", batch, MAX_BATCH)
    chosen["batch"] = max(1, min(batch, MAX_BATCH))
    ignored = sorted(set(options) - USED_OPTIONS)
    if ignored:
        logger.info("RT-DETR ignores these YOLO options: %s", ", ".join(ignored))
    return chosen


def train(manifest, output, options, epochs, device_name):
    starter = Path(os.getenv("VI_RTDETR_MODEL", "/opt/viweb/rtdetr"))
    data = json.loads(manifest.read_text())
    settings = optimizer_settings(options)
    device = torch.device(f"cuda:{device_name}" if device_name.isdigit() else device_name)
    torch.manual_seed(options.get("seed", 0))
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    labels = dict(enumerate(data["names"]))
    config = RTDetrConfig.from_pretrained(
        starter, id2label=labels, label2id={name: key for key, name in labels.items()},
    )
    model = (
        RTDetrForObjectDetection.from_pretrained(
            starter, config=config, ignore_mismatched_sizes=True, local_files_only=True,
        )
        if options.get("pretrained", True) else RTDetrForObjectDetection(config)
    ).to(device)
    side = options.get("imgsz", 640)
    processor = RTDetrImageProcessor.from_pretrained(starter, size={"height": side, "width": side})

    def collate(samples):
        images, targets = zip(*samples, strict=True)
        return processor(images=list(images), annotations=list(targets), return_tensors="pt")

    def batches(split, shuffle=False):
        photos = LabeledPhotos(manifest.parent / data[split])
        if not photos:
            raise ValueError(f"The {split} split has no images")
        return DataLoader(
            photos, batch_size=settings["batch"], shuffle=shuffle, collate_fn=collate,
        )

    training = batches("train", shuffle=True)
    validation = batches("val")
    # The pretrained backbone learns more slowly than the new detection head.
    backbone = [
        value for name, value in model.named_parameters() if name.startswith("model.backbone.")
    ]
    chosen = {id(value) for value in backbone}
    head = [value for value in model.parameters() if id(value) not in chosen]
    optimizer = torch.optim.AdamW(
        [{"params": head}, {"params": backbone, "lr": settings["backbone_lr"]}],
        lr=settings["lr"], weight_decay=settings["weight_decay"],
    )
    results = output / "object-detection" / "results.csv"
    # Checkpoints stay here while training; the worker moves them next to the run's other
    # files (where they are served) only after the trainer has finished successfully.
    weights = output / "object-detection" / "weights"
    weights.mkdir(parents=True)
    best_loss = math.inf
    best_epoch = 0
    best_scores = {}
    started = time.monotonic()
    with results.open("w", newline="") as file:
        progress = csv.writer(file)
        progress.writerow(["epoch", "time", "train_loss", "validation_loss", *METRICS])
        for epoch in range(1, options.get("epochs", epochs) + 1):
            train_loss = epoch_loss(model, training, device, optimizer)
            validation_loss, scores = evaluate(model, validation, device, processor)
            progress.writerow([
                epoch, time.monotonic() - started, train_loss, validation_loss,
                *(scores.get(key, "") for key in METRICS),
            ])
            file.flush()
            if validation_loss < best_loss:
                best_loss, best_epoch, best_scores = validation_loss, epoch, scores
                save_checkpoint(weights / "best.zip", model, processor)
            patience = options.get("patience", 20)
            if patience and epoch - best_epoch >= patience:
                break
    save_checkpoint(weights / "last.zip", model, processor)
    # Like YOLO, the headline metrics come from the held-out test photos when there are
    # some; otherwise from the validation photos. Validation metrics are always kept too.
    evaluation = {
        "validation_loss": best_loss,
        **best_scores,
        **{f"validation_{key[8:-3]}": best_scores[key] for key in METRICS if key in best_scores},
    }
    if "test" in data:
        (output / "checking").touch()
        best_model, _ = load_checkpoint(str(weights / "best.zip"))
        evaluation["test_loss"], test_scores = evaluate(
            best_model.to(device), batches("test"), device, processor
        )
        evaluation.update(test_scores)
    (output / "evaluation.json").write_text(json.dumps({
        key: value for key, value in evaluation.items() if math.isfinite(value)
    }))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--runs", type=Path, required=True)
    cli.add_argument("--options", type=Path, required=True)
    cli.add_argument("--epochs", type=int, required=True)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    train(args.data, args.runs, json.loads(args.options.read_text()), args.epochs, args.device)
