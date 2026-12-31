"""Measure panel scan accuracy, latency and memory on simulated photos of one panel image.

    python panel_scan_benchmark.py PANEL_IMAGE [--json OUT]

Run it with the inference package on PYTHONPATH, before and after an engine change.
The simulation covers exposure, shadows, tilt and part faults. It cannot replace
validation on photos of real assemblies.
"""
import argparse
import json
import resource
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

OVERVIEW, CLOSEUP = "a" * 64, "b" * 64

# angle in degrees, gain, extra processing
CONDITIONS = {
    "same light": (0, 1, None),
    "tilt 2 deg": (2, 1, None),
    "20% brighter": (1, 1.2, None),
    "40% brighter": (1, 1.4, None),
    "25% dimmer": (1, .75, None),
    "50% dimmer": (1, .5, None),
    "gamma 1.5": (1, 1, "gamma"),
    "soft shadow": (1, 1, "soft"),
    "hard shadow": (1, 1, "hard"),
}
FAULTS = ("removed", "wrong part", "displaced", "recoloured", "darker", "partly gone")


def components(size, count, start, step):
    return [dict(id=f"{i}-{j}", name="p", required=True, quantity=1, x=start[0] + i * step[0],
                 y=start[1] + j * step[1], w=size[0], h=size[1])
            for i in range(count[0]) for j in range(count[1])]


def datasets(held_out=False):
    if held_out:  # Other part positions and sizes than the ones used while tuning.
        found = datasets()
        for name, (zones, parts, every) in found.items():
            grow = .8 if name == "large parts" else 1.15
            shift = .035 if zones[0]["photo"] is None else .021
            parts = [dict(p, x=p["x"]+shift, y=p["y"]+shift, w=p["w"]*grow, h=p["h"]*grow)
                     for p in parts]
            found[name] = zones, parts, every
        return found
    grid = dict(count=(3, 3), start=(.12, .15), step=(.27, .27))
    whole = [dict(id="close", photo=CLOSEUP, x=0, y=0, w=1, h=1)]
    areas = [dict(id=f"{r}{c}", photo=None, x=c / 3, y=r / 3, w=1 / 3, h=1 / 3)
             for r in range(3) for c in range(3)]
    fine = dict(count=(9, 6), start=(.06, .1), step=(.1, .14))
    return {
        "large parts": (areas, components((.22, .22), **grid), 4),
        "small parts": (areas, components((.10, .10), **grid), 4),
        # One 1536 px close-up. These parts are 13-18 px high once reduced to 960 px.
        "tiny parts, close-up": (whole, components((.028, .028), **fine), 2),
        "very tiny, close-up": (whole, components((.018, .018), **fine), 2),
    }


def illuminate(photo, kind):
    if kind is None:
        return photo
    h, w = photo.shape[:2]
    if kind == "gamma":
        return 255 * (photo / 255) ** 1.5
    across = np.linspace(0, 1, w)[None, :, None]
    if kind == "soft":
        return photo * (1 - .45 * across)
    return photo * np.where(across + np.linspace(0, .3, h)[:, None, None] > .65, .55, 1)


def shoot(image, zone, condition, rng, scale):
    """Photograph one zone: scale, tilt, light, sensor noise and JPEG compression."""
    angle, gain, light = CONDITIONS[condition]
    height, width = image.shape[:2]
    x, y = int(zone["x"] * width), int(zone["y"] * height)
    w, h = int(zone["w"] * width), int(zone["h"] * height)
    crop = cv2.resize(image[y:y+h, x:x+w], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    matrix = cv2.getRotationMatrix2D((crop.shape[1] / 2, crop.shape[0] / 2), angle, .97)
    matrix[:, 2] += 2 * abs(angle)
    crop = cv2.warpAffine(crop, matrix, crop.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
    lit = illuminate(crop.astype(np.float32), light) * gain + rng.normal(0, 3, crop.shape)
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(np.uint8(np.clip(lit, 0, 255)), cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return data.tobytes()


def damage(image, zone, part, fault):
    """Return None when the fault would not visibly change this location."""
    height, width = image.shape[:2]
    out = image.copy()
    x = int((zone["x"] + part["x"] * zone["w"]) * width)
    y = int((zone["y"] + part["y"] * zone["h"]) * height)
    w, h = int(part["w"] * zone["w"] * width), int(part["h"] * zone["h"] * height)
    around = out[max(0, y-6):y+h+6, max(0, x-6):x+w+6].reshape(-1, 3)
    fill = np.median(around, 0)
    original = image[y:y+h, x:x+w]
    if fault == "removed":
        out[y:y+h, x:x+w] = fill
    elif fault == "wrong part":
        # Another region of the panel at the same size.
        ox, oy = (x + width // 2) % (width - w), (y + height // 2) % (height - h)
        out[y:y+h, x:x+w] = image[oy:oy+h, ox:ox+w]
    elif fault == "displaced":
        dx = round(w * .35)
        out[y:y+h, x:x+w] = fill
        room = min(w, width - x - dx)
        out[y:y+h, x+dx:x+dx+room] = original[:, :room]
    elif fault == "darker":
        out[y:y+h, x:x+w] = original * .5
    elif fault == "partly gone":
        out[y:y+h, x+w-round(w*.4):x+w] = fill
    else:
        hsv = cv2.cvtColor(original, cv2.COLOR_RGB2HSV)
        if np.mean(hsv[..., 1] > 90) < .3:
            return None
        hsv[..., 0] = (hsv[..., 0].astype(int) + 60) % 180
        out[y:y+h, x:x+w] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    changed = np.abs(out[y:y+h, x:x+w].astype(int) - original).mean()
    return out if changed > 12 else None


def prepare(image):
    root = Path(tempfile.mkdtemp())
    for name in (OVERVIEW, CLOSEUP):
        Image.fromarray(image).save(root / f"{name}.jpg", quality=95)
    return root


def run_scan(root, zones, jpeg):
    """Use the service's own decoding path, so frame resolution is measured as deployed."""
    import io

    from vi_inference import panel_scan

    with Image.open(io.BytesIO(jpeg), formats=["JPEG"]) as photo:
        if hasattr(panel_scan, "scan_photo"):
            return panel_scan.scan_photo(root, OVERVIEW, zones, photo)
        return panel_scan.scan(root, OVERVIEW, zones, panel_scan.pixels(photo))


def measure(job):
    path, dataset, condition, held_out = job
    cv2.setNumThreads(1)
    image = np.array(Image.open(path).convert("RGB"))
    if held_out:
        image = np.ascontiguousarray(image[:, ::-1])
    root = prepare(image)
    zones, parts, every = datasets(held_out)[dataset]
    zones = [dict(z, components=parts) for z in zones]
    scale = 1.25 if zones[0]["photo"] else 2
    rng = np.random.default_rng(11 if held_out else 7)
    good, faults, elapsed = Counter(), {f: Counter() for f in FAULTS}, []

    def inspect(photo, zone):
        jpeg = shoot(photo, zone, condition, rng, scale)
        begin = time.perf_counter()
        result = run_scan(root, zones, jpeg)
        elapsed.append(time.perf_counter() - begin)
        if "message" in result or result["zone"] != zone["id"]:
            return None
        return {c["id"]: c["status"] for c in result["checks"]}

    for zone in zones:
        inspect(image, zone)  # warm the reference cache
        elapsed.clear() if zone is zones[0] else None
        statuses = inspect(image, zone)
        good.update(statuses.values() if statuses else ["no scan"] * len(parts))
        for fault in FAULTS:
            # Several separate parts are faulty in the same photo.
            photo, faulty = image, []
            for part in parts[::every]:
                changed = damage(photo, zone, part, fault)
                if changed is not None:
                    photo = changed
                    faulty.append(part["id"])
            if faulty:
                statuses = inspect(photo, zone)
                faults[fault].update(statuses[key] if statuses else "no scan" for key in faulty)
    return dict(dataset=dataset, condition=condition, good=dict(good),
                faults={k: dict(v) for k, v in faults.items()},
                median_ms=round(1000 * float(np.median(elapsed)), 1),
                peak_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))


def report(row):
    cells = []
    for fault in FAULTS:
        found = row["faults"][fault]
        cells.append(f"{found.get('PASS', 0)}/{sum(found.values())}")
    total = sum(row["good"].values())
    print(f"{row['dataset']:21} {row['condition']:13} "
          f"{str(row['good'].get('PASS', 0)) + '/' + str(total):>9}  "
          + "  ".join(f"{cell:>15}" for cell in cells)
          + f"  {row['median_ms']:4.0f} {row['peak_mb']:4}  {row['good']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--json")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--only", default="", help="run jobs whose dataset or condition has this")
    parser.add_argument("--held-out", action="store_true",
                        help="mirror the panel and move the parts")
    args = parser.parse_args()
    jobs = [(args.image, d, c, args.held_out) for d in datasets() for c in CONDITIONS
            if args.only in f"{d} {c}"]
    print(f"{'dataset':21} {'condition':13} {'good PASS':>9}  "
          + "  ".join(f"{f + ' PASS':>15}" for f in FAULTS) + "   ms   MB", flush=True)
    false_passes, rows = Counter(), []
    # One process per job keeps the peak memory figure specific to that job.
    with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
        for row in pool.map(measure, jobs):
            report(row)
            rows.append(row)
            false_passes.update({f: row["faults"][f].get("PASS", 0) for f in FAULTS})
    print("false PASS totals", dict(false_passes))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    sys.exit(main())
