"""HTTP route for automatic part suggestions. See ``part_proposals`` for how it works."""

import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from vi_inference.defect_detection import read_photo
from vi_inference.proposal_schemas import ProposalResult

router = APIRouter(prefix="/api/v1/part-proposals", tags=["Part suggestions"])
logger = logging.getLogger(__name__)


def clean_names(names: list[str]) -> list[str]:
    """Trimmed, unique (ignoring case), at most 20 names of at most 80 characters."""
    seen: dict[str, str] = {}
    for name in names:
        value = " ".join(name.split())[:80]
        if value and value.lower() not in seen:
            seen[value.lower()] = value
    return list(seen.values())[:20]


@router.post("", response_model=ProposalResult)
async def suggest_parts(request: Request, names: Annotated[list[str], Query()] = []):  # noqa: B006
    """Box every separate part on a JPEG/PNG photo and group parts that look alike.

    With ``names`` (repeat the parameter: ``?names=bolt&names=fan``) parts matching a
    name are found whole and come back named. Without the naming model the names are
    ignored and ``named`` is false.
    """
    try:
        from vi_inference import part_naming, part_proposals
    except ImportError as exc:
        raise HTTPException(503, "Part suggestions need the YOLO inference image") from exc
    photo = await read_photo(request)
    wanted = clean_names(names)
    named = bool(wanted) and part_naming.available()
    try:
        parts = await run_in_threadpool(part_proposals.propose, photo, wanted if named else None)
    except Exception as exc:
        logger.exception("Part suggestions failed")
        raise HTTPException(503, "Could not suggest parts for this photo") from exc
    return ProposalResult(parts=parts, groups=len({part.group for part in parts}), named=named)
