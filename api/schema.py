"""
Pydantic models mirroring the resume extraction schema.

These serve a dual purpose:
  1. API response contract (FastAPI serialises/validates against them)
  2. Output validation — the model's raw JSON is parsed through these,
     so structurally invalid generations are caught before they reach
     the caller rather than being passed through silently.

This is the same schema the training dataset was labelled against.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class Links(BaseModel):
    linkedin: Optional[str] = None
    github: Optional[str] = None
    portfolio: Optional[str] = None


class Experience(BaseModel):
    company: str
    title: str
    start_date: Optional[str] = None   # "YYYY-MM" | "YYYY" | None
    end_date: Optional[str] = None     # "YYYY-MM" | "YYYY" | "present" | None
    description: Optional[str] = None


class Education(BaseModel):
    institution: str
    degree: str
    field: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None


class ParsedResume(BaseModel):
    """The canonical output schema. Every field is always present;
    missing scalars are null, missing lists are []."""
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    links: Links = Field(default_factory=Links)
    current_title: Optional[str] = None
    skills: List[str] = Field(default_factory=list)
    experience: List[Experience] = Field(default_factory=list)
    education: List[Education] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    languages: List[str] = Field(default_factory=list)


# ---------- Request / response wrappers ----------

class ParseRequest(BaseModel):
    resume_text: str = Field(
        ...,
        min_length=20,
        max_length=50_000,
        description="Raw resume text, as extracted from a PDF or pasted by the user.",
    )
    instruction: Optional[str] = Field(
        default=None,
        description="Optional override for the extraction instruction. "
                    "Defaults to the instruction style used in training.",
    )


class ParseResponse(BaseModel):
    data: ParsedResume
    warnings: List[str] = Field(default_factory=list)
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    model_id: str
    adapter_loaded: bool
    device: str
