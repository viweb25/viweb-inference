# VI WebSync inference and training

This repository owns the private inference HTTP service, detector training worker,
AI function interfaces and factory edge code. The worker trains YOLO and RT-DETR
from saved dataset revisions and publishes checkpoints for the private inference API.

```bash
docker build -t vi-websync/inference:staging .
```

The backend stack runs this image on its private Docker network. It can reach
Ollama there when the vision profile is enabled. Review the contract at
packages/schemas/openapi/inference.json when changing inference endpoints.

## Hugging Face RT-DETR

The `yolo` Docker target supplies both detector engines. The new training flow
uses [Peking University RT-DETR R18](https://huggingface.co/PekingU/rtdetr_r18vd)
from Hugging Face, published under Apache-2.0. The Dockerfile pins the starter
revision and checksums. Training and prediction run locally, using the saved
dataset labels and bounding boxes. No Hub account or runtime download is needed.

RT-DETR chooses the best checkpoint by validation loss and exports `best.zip`
and `last.zip`. Each bundle contains Safetensors weights, model configuration,
and the Transformers image processor. The inference API serves both these
bundles and existing YOLO checkpoints through the same inspection endpoints.

The worker keeps explicitly reserved test photos out of training, validation and
one-shot augmentation. It evaluates the finished checkpoint on those photos when
available. Each completed run reports how many images were used for training,
validation and testing and identifies the source of the evaluation scores.

## Local object detection pilot

1. In a private JTheta.ai workspace, create an Object Detection dataset such as
   `line-01-part-detection-v1`. Upload full industrial-camera frames. Define the
   object classes, enable AI-assisted pre-labeling where available, and review every
   bounding box before exporting in YOLO detection format.
2. Keep frames from the same capture session or production batch in the same split.
   Check that `data.yaml` points to the training and validation images and maps the
   numeric label IDs to the correct class names.
3. In a Python environment with Ultralytics installed, train a small detector and
   evaluate it on held-out camera frames.

   ```bash
   yolo detect train model=yolo11n.pt data=/absolute/path/to/data.yaml
   ```

4. Start the private inference service with the resulting `best.pt` from your own
   training run. Load checkpoints only from a trusted source. Keep them out of Git.

   ```bash
   VI_YOLO_WEIGHTS=/absolute/path/to/best.pt \
   PYTHONPATH=services/inference:packages/core \
   uv run --with ultralytics uvicorn vi_inference.main:app --port 8001
   ```

5. Start the standalone frontend with Vite. On its inspection screen, select
   **YOLO object count**, enter an exact class from `data.yaml` and the expected
   count, then upload a frame, capture a browser-visible camera, or share the
   camera vendor's viewer. Qwen remains available for text-rule inspections.

   ```bash
   curl -sS -X POST -H 'Content-Type: image/jpeg' --data-binary @frame.jpg \
     'http://127.0.0.1:8001/api/v1/demo/detect?target=cap&expected_count=6'
   ```

The detector returns normalized bounding boxes for the dashboard overlay.
A count match yields PASS, a count mismatch yields FAIL, and a missing model
or processing error yields HOLD. The threshold defaults to 0.5. Validate the
threshold on your own camera data. A count check alone cannot identify an empty
slot or verify placement.

The Vite proxy forwards inspection calls through the business backend. For local
development, run the backend with migrated PostgreSQL and `INFERENCE_URL=http://127.0.0.1:8001`. For Docker deployment,
build the `yolo` target and see the backend setup instructions. Direct
industrial-camera triggering and physical lamp integration require the camera
and controller interfaces.

The local-stack training service runs this module with the dataset mounted
read-only and writes the candidate checkpoint and validation output to the
runs directory. It expects a YOLO export with directory-based splits, and
accepts optional `--epochs`, `--imgsz`, and `--batch` overrides.

```bash
PYTHONPATH=services/inference uv run --with ultralytics --with pyyaml python -m vi_inference.train_detector --help
```

## One-photo (one-shot) training

A training job whose options contain `one_shot` (for example `{"one_shot": {"samples": 300}}`)
does not need the usual four photos. The worker expands every labelled photo into generated
samples before YOLO training (`vi_inference/one_shot.py`):

- **views**: zoomed, shifted, tilted and flipped framings of the photo (same station),
- **pastes**: each marked part cut out and placed on other backgrounds (new stations),
- **negatives**: the photo with its parts painted out (fewer false alarms),

plus random lighting, colour, blur, noise and JPEG artefacts. The original photo always
trains as-is, and validation samples come from an independently seeded generator.

Settings (all optional): `samples` (20–10000, default 300), `validation_samples` (10–1000),
`max_side` (working size in px, default 960), `max_rotation` (degrees, default 15),
`flip_horizontal` (default true), `flip_vertical` (default false), `backgrounds`
(paste parts on other backgrounds, default true).

Set `VI_ONE_SHOT_BACKGROUND_DIR` on the training worker to a folder of JPEG/PNG photos of
other stations or empty fixtures; paste samples then also use those real backgrounds.

Operators must box **every** instance of the part in the photo: unmarked instances are
learned as background. Accuracy on very different setups improves most by adding 3–5
corrected photos from that setup and training again (up to 20 photos in one-shot mode).

## One-photo defect check

`/api/v1/defect-models/{org}/{model}` learns what a GOOD part looks like from one photo and
flags anything different (`vi_inference/defect_model.py`, YOLO image only):

- `PUT ?areas=[{x1,y1,x2,y2,name}]` with a JPEG/PNG body teaches 1–8 areas (10–30 s on CPU).
- `GET` returns the taught areas, or 404.
- `POST /inspect?sensitivity=0.5` with a JPEG body returns `PASS`/`FAIL`, a score per area
  (above 1 is a defect), defect boxes and a transparent PNG heatmap.

Each area is split into shifted, tilted and re-lit variations; the shipped YOLO11 backbone turns
every patch into features, and new photos are compared position by position after the area is
re-located by template matching. Scratches, dents and stains stand out strongly; small missing
details need a higher sensitivity ("Strict" in the UI). Models are stored in
`VI_DEFECT_MODEL_DIR` (default `/var/lib/viweb-defects`), which must be writable and persistent.

Training on thousands of generated images needs a GPU: set `VI_TRAINING_DEVICE=0` on the
training worker (with a CUDA build of torch). On CPU, keep to a few hundred samples.

## Automatic part suggestions

`POST /api/v1/part-proposals` with a JPEG/PNG body boxes every separate part on the photo
(FastSAM-s, `VI_PROPOSAL_WEIGHTS`, shipped in the YOLO image) and returns
`{parts: [{x1, y1, x2, y2, score, group, inner}], groups}`. Parts that look alike share a
`group`, so naming one bolt can name all of them. Outlines that merge several parts are
removed; details inside a bigger part (fan blades, switch levers) are marked `inner`.

### Finding parts by name (Hugging Face OWLv2)

Add `?names=circuit+breaker&names=busbar` (up to 20 names) to find those parts whole and
return them with `label` set; everything else is still boxed by FastSAM, unnamed. The
response has `named: true` when the search ran. The model is
[google/owlv2-base-patch16-ensemble](https://huggingface.co/google/owlv2-base-patch16-ensemble)
(Apache-2.0), downloaded at image build time at a pinned revision with checksums and run
on this server offline (`HF_HUB_OFFLINE=1`); photos never leave it. `VI_NAMING_MODEL`
points at its folder; without it names are ignored.

On 4 CPU cores a search takes about 30 s, so it is for setup, not the line. It works well on
clearly visible parts (8 of 8 circuit breakers on a real test photo) and poorly on dense
cabinets where each part is only a few pixels wide at the model's 960 px input; tiling the
photo would help there but needs a GPU to be fast. Names are suggestions: operators check
them before teaching.

Panel inspection accuracy, model licences and the validation needed before production are in
[docs/panel-inspection.md](docs/panel-inspection.md).
