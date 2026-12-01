"""Request and response shapes of the one-photo defect check."""

from typing import Literal

from pydantic import BaseModel, Field


class Area(BaseModel):
    """An inspection area in normalized (0-1) photo coordinates."""

    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)
    name: str = Field(default="", max_length=80)


class AreaInfo(Area):
    threshold: float
    patches: int


class DefectModelInfo(BaseModel):
    status: Literal["ready"] = "ready"
    areas: list[AreaInfo]
    created_at: float
    teach_seconds: float


class Defect(BaseModel):
    area: int
    score: float = Field(ge=0, description="1.0 is exactly at the threshold; higher is worse")
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)


class AreaResult(BaseModel):
    area: int
    name: str
    decision: Literal["PASS", "FAIL"]
    score: float = Field(description="Worst patch relative to the threshold (>1 fails)")
    x1: float
    y1: float
    x2: float
    y2: float


class InspectionResult(BaseModel):
    decision: Literal["PASS", "FAIL"]
    score: float
    areas: list[AreaResult]
    defects: list[Defect]
    heatmap: str | None = Field(default=None, description="PNG data URL to lay over the photo")
