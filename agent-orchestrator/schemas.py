
from pydantic import field_validator
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ============================================================
# 1. Audio Engine input
# ============================================================

class AudioPrediction(BaseModel):
    """Validated prediction returned by the Audio Engine."""

    model_config = ConfigDict(extra="forbid")

    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    latency_ms: float | None = None
    model: str | None = None
    n_windows: int | None = None
    window_probabilities: list[float] | None = None


class OrchestratorRequest(BaseModel):
    audio: AudioPrediction

    research_question: str = Field(
        min_length=10,
        max_length=1000,
        description="Research question related to ESC guideline evidence."
    )

    @field_validator("research_question")
    @classmethod
    def validate_research_question(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("Research question cannot be empty.")

        return value



# ============================================================
# 2. RAG retrieved sources
# ============================================================

class GuidelineSource(BaseModel):
    """ESC guideline passage retrieved from Qdrant."""

    content: str
    score: float | None = None
    document_id: str | None = None
    chunk_index: int | None = None
    section_path: str | list[str] | None = None
    pdf_page: int | None = None
    content_type: str | None = None


# ============================================================
# 3. Agent outputs
# ============================================================

class AnalystOutput(BaseModel):
    """Structured output of the Analyst agent."""

    audio_summary: str
    observed_label: str
    confidence: float = Field(ge=0.0, le=1.0)
    observations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class CardiologistOutput(BaseModel):
    """Structured output of the Cardiologist RAG agent."""

    evidence_summary: str
    relevant_sources: list[GuidelineSource] = Field(
        default_factory=list
    )
    evidence_limitations: list[str] = Field(default_factory=list)


class AuditorOutput(BaseModel):
    """Structured output of the Auditor agent."""

    status: Literal["passed", "needs_review"]
    consistency_check: str
    grounding_check: str
    issues: list[str] = Field(default_factory=list)


# ============================================================
# 4. Final report
# ============================================================

class ClinicalReport(BaseModel):
    """
    Structured research-support report.
    It is not an autonomous medical diagnosis.
    """

    audio_analysis: AnalystOutput
    guideline_analysis: CardiologistOutput
    audit: AuditorOutput

    disclaimer: str = (
        "This report is an AI-generated research-support output "
        "and must not be considered a medical diagnosis."
    )


# ============================================================
# 5. Orchestrator response
# ============================================================

class OrchestratorResponse(BaseModel):
    report: ClinicalReport
