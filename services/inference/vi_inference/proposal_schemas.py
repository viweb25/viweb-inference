"""Response shape of automatic part suggestions."""

from pydantic import BaseModel, Field


class Proposal(BaseModel):
    """A suggested part box in 0-1 photo coordinates."""

    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)
    score: float = Field(ge=0, le=1)
    group: int = Field(ge=0, description="Boxes with the same group look alike")
    inner: bool = Field(default=False, description="Inside a bigger part (a detail of it)")
    label: str | None = Field(default=None, description="Part name found by name search, if any")


class ProposalResult(BaseModel):
    parts: list[Proposal]
    groups: int
    named: bool = Field(default=False, description="Parts were also searched for by name")
