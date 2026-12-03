"""HTTP routes of golden-reference (ROI) inspection. See ``roi_inspection``."""

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from vi_inference.defect_detection import model_dir, read_photo
from vi_inference.object_detection import trained_weights
from vi_inference.roi_schemas import ReferenceInfo, RoiEngineResult

router = APIRouter(prefix="/api/v1/roi-references", tags=["Golden reference inspection"])
logger = logging.getLogger(__name__)


def engine():
    try:
        from vi_inference import roi_inspection
    except ImportError as exc:
        raise HTTPException(503, "Golden reference inspection needs the YOLO image") from exc
    return roi_inspection


def stored_reference(org_id: UUID, model_id: UUID) -> Path:
    roi = engine()
    return roi.reference_path(roi.defect_model_root(), str(org_id), str(model_id))


@router.put("/{org_id}/{model_id}", response_model=ReferenceInfo)
async def save_reference(org_id: UUID, model_id: UUID, request: Request):
    """Store the golden reference photo new photos are aligned to."""
    photo = await read_photo(request)
    path = stored_reference(org_id, model_id)

    def write():
        # A unique staging file per request, so two saves never write into the same file;
        # the rename is atomic and the last complete photo wins.
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
        staging = Path(name)
        try:
            with os.fdopen(handle, "wb") as file:
                photo.save(file, "PNG")
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)

    await run_in_threadpool(write)
    return ReferenceInfo(width=photo.width, height=photo.height)


@router.post("/{org_id}/{model_id}/inspect", response_model=RoiEngineResult)
async def inspect(
    org_id: UUID,
    model_id: UUID,
    request: Request,
    job_id: UUID | None = None,
    confidence: Annotated[float, Query(ge=0.01, le=1)] = 0.5,
    sensitivities: Annotated[
        str | None, Query(description="JSON list, one per taught area")
    ] = None,
    defects: bool = True,
):
    """Align a photo to the golden reference, then detect parts and check defects."""
    roi = engine()
    reference_file = stored_reference(org_id, model_id)
    if not reference_file.is_file():
        raise HTTPException(404, "Golden reference not found")
    weights = None
    if job_id is not None:
        run_dir = os.getenv("VI_TRAINING_RUN_DIR")
        weights = trained_weights(Path(run_dir) / str(org_id) / str(job_id)) if run_dir else None
        if weights is None:
            raise HTTPException(404, "Trained model unavailable")
    levels = None
    if sensitivities:
        try:
            levels = [float(value) for value in json.loads(sensitivities)]
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, "sensitivities must be a JSON list of numbers") from exc
        if not all(0 <= value <= 1 for value in levels):
            raise HTTPException(422, "Each sensitivity must be between 0 and 1")
    photo = await read_photo(request)

    def run():
        from PIL import Image

        with Image.open(reference_file) as reference:
            reference.load()
            golden = reference.convert("RGB")
        return roi.run_roi_inspection(
            golden,
            photo,
            weights,
            confidence,
            model_dir(str(org_id), str(model_id)) if defects else None,
            levels,
        )

    try:
        return await run_in_threadpool(run)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("Golden reference inspection %s/%s failed", org_id, model_id)
        raise HTTPException(503, "Could not run the golden reference inspection") from exc
