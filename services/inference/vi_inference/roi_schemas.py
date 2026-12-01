"""Shapes returned by golden-reference (ROI) inspection."""

from pydantic import BaseModel, Field

from vi_inference.defect_schemas import InspectionResult


class Alignment(BaseModel):
    ok: bool
    confidence: float = Field(ge=0, le=1, description="Share of matched points that agree")
    inliers: int = Field(ge=0)
    shift_x: float = 0
    shift_y: float = 0
    rotation: float = Field(default=0, description="Degrees")
    scale: float = 1
    reason: str = ""


class RoiDetection(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1)
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)


class ReferenceInfo(BaseModel):
    width: int
    height: int


class RoiEngineResult(BaseModel):
    """Everything measured on the photo after aligning it to the golden reference.

    ``detections`` / ``defects`` are None when that model is not available; coordinates
    are 0-1 in the reference frame.
    """

    alignment: Alignment
    detections: list[RoiDetection] | None = None
    defects: InspectionResult | None = None
    aligned_image: str | None = Field(default=None, description="JPEG data URL, reference frame")
