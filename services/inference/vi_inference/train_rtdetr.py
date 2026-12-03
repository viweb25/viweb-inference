"""Fine-tune Hugging Face RT-DETR on the samples prepared by the training worker."""

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from transformers import RTDetrConfig, RTDetrForObjectDetection, RTDetrImageProcessor

from vi_inference.rtdetr import load_checkpoint, save_checkpoint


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


def train(manifest, output, options, epochs, device_name):
    starter = Path(os.getenv("VI_RTDETR_MODEL", "/opt/viweb/rtdetr"))
    data = json.loads(manifest.read_text())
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
            photos, batch_size=options.get("batch", 4), shuffle=shuffle, collate_fn=collate,
        )

    training = batches("train", shuffle=True)
    validation = batches("val")
    learning_rate = options.get("lr0", 0.0001)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=options.get("weight_decay", 0.0001),
    )
    results = output / "object-detection" / "results.csv"
    # Checkpoints stay here while training; the worker moves them next to the run's other
    # files (where they are served) only after the trainer has finished successfully.
    weights = output / "object-detection" / "weights"
    weights.mkdir(parents=True)
    best_loss = math.inf
    best_epoch = 0
    started = time.monotonic()
    with results.open("w", newline="") as file:
        progress = csv.writer(file)
        progress.writerow(["epoch", "time", "train_loss", "validation_loss"])
        for epoch in range(1, options.get("epochs", epochs) + 1):
            train_loss = epoch_loss(model, training, device, optimizer)
            validation_loss = epoch_loss(model, validation, device)
            progress.writerow([epoch, time.monotonic() - started, train_loss, validation_loss])
            file.flush()
            if validation_loss < best_loss:
                best_loss, best_epoch = validation_loss, epoch
                save_checkpoint(weights / "best.zip", model, processor)
            patience = options.get("patience", 20)
            if patience and epoch - best_epoch >= patience:
                break
    save_checkpoint(weights / "last.zip", model, processor)
    evaluation = {"validation_loss": best_loss}
    if "test" in data:
        (output / "checking").touch()
        best_model, _ = load_checkpoint(str(weights / "best.zip"))
        evaluation["test_loss"] = epoch_loss(best_model.to(device), batches("test"), device)
    (output / "evaluation.json").write_text(json.dumps(evaluation))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--runs", type=Path, required=True)
    cli.add_argument("--options", type=Path, required=True)
    cli.add_argument("--epochs", type=int, required=True)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    train(args.data, args.runs, json.loads(args.options.read_text()), args.epochs, args.device)
