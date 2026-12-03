"""HTTP routes of the one-photo defect check. See ``defect_model`` for how it works.

The model code needs Pillow, torch and OpenCV, which only the YOLO image installs, so
it is imported when a request arrives; the default image still starts without them.
"""

import io
import json
import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from vi_inference.defect_schemas import Area, DefectModelInfo, InspectionResult

router = APIRouter(prefix="/api/v1/defect-models", tags=["Defect check"])
logger = logging.getLogger(__name__)
MAX_BODY_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 25_000_000


def model_dir(org_id: str, model_id: str):
    try:
        return engine().model_dir(org_id, model_id)
    except ValueError as exc:
        raise HTTPException(404, "Defect model not found") from exc


def engine():
    try:
        from vi_inference import defect_model
    except ImportError as exc:
        raise HTTPException(503, "The defect check needs the YOLO inference image") from exc
    return defect_model


async def read_photo(request: Request):
    if request.headers.get("content-type") not in {"image/jpeg", "image/png"}:
        raise HTTPException(415, "Send a JPEG or PNG photo")
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(413, "The photo is larger than 12 MB")
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(body), formats=["JPEG", "PNG"]) as source:
            if source.width * source.height > MAX_PIXELS:
                raise HTTPException(422, "The photo is larger than 25 megapixels")
            # Turn phone photos upright, as browsers and OpenCV show them.
            return ImageOps.exif_transpose(source).convert("RGB")
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - any decode failure (plugins add their own errors)
        raise HTTPException(422, "The photo could not be read") from exc


def parse_areas(raw: str) -> list[Area]:
    try:
        values = json.loads(raw)
        if not isinstance(values, list) or not 1 <= len(values) <= 8:
            raise ValueError
        return [Area.model_validate(value) for value in values]
    except (ValueError, ValidationError) as exc:
        raise HTTPException(422, "Send 1 to 8 inspection areas") from exc


@router.put("/{org_id}/{model_id}", response_model=DefectModelInfo)
async def teach_model(
    org_id: str,
    model_id: str,
    request: Request,
    areas: Annotated[str, Query(description="JSON list of areas in 0-1 coordinates")],
):
    """Teach a defect check from one photo of a GOOD part."""
    model = engine()
    directory = model_dir(org_id, model_id)
    parsed = parse_areas(areas)
    photo = await read_photo(request)
    try:
        taught, seconds = await run_in_threadpool(model.teach, photo, parsed)
        return await run_in_threadpool(model.save, directory, taught, seconds)
    except model.DefectInputError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("Teaching defect model %s/%s failed", org_id, model_id)
        raise HTTPException(503, "The defect check could not be taught") from exc


@router.get("/{org_id}/{model_id}", response_model=DefectModelInfo)
async def model_info(org_id: str, model_id: str):
    model = engine()
    info = model.read_info(model_dir(org_id, model_id))
    if info is None:
        raise HTTPException(404, "Defect model not found")
    return info


@router.post("/{org_id}/{model_id}/inspect", response_model=InspectionResult)
async def inspect_photo(
    org_id: str,
    model_id: str,
    request: Request,
    sensitivity: Annotated[float, Query(ge=0, le=1)] = 0.5,
    heatmap: bool = True,
):
    """Check a new photo against the taught good part."""
    model = engine()
    directory = model_dir(org_id, model_id)
    meta = directory / "model.json"
    if not meta.is_file():
        raise HTTPException(404, "Defect model not found")
    photo = await read_photo(request)
    try:
        taught = await run_in_threadpool(model.load_model, str(directory), meta.stat().st_mtime)
        return await run_in_threadpool(model.inspect, photo, taught, sensitivity, heatmap)
    except model.DefectInputError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("Defect inspection %s/%s failed", org_id, model_id)
        raise HTTPException(503, "Could not run the defect check") from exc
