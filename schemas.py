"""Pydantic models for API I/O and contradiction analysis."""

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class EvidenceChunk(BaseModel):
    """One retrieved chunk from the vector store (traceable citation unit)."""

    chunk_id: str = Field(..., description="Stable id for this chunk in the current request (e.g. E0, E1).")
    file_id: str
    filename: str
    score: float
    text: str


class ConflictingExcerpt(BaseModel):
    """Verbatim excerpts supporting a contradiction claim."""

    statement_excerpt: str = Field(
        ...,
        description="Short verbatim substring from the hearing statement that conflicts.",
    )
    evidence_chunk_id: str = Field(
        ...,
        description="Must match a chunk_id from the evidence list provided to the model.",
    )
    evidence_excerpt: str = Field(
        ...,
        description="Verbatim substring copied from that evidence chunk's text.",
    )
    source_filename: str


class ContradictionAnalysis(BaseModel):
    """Structured model output — evidence-grounded only."""

    contradiction: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    explanation: str = Field(
        ...,
        description="Why there is or is not a contradiction, referencing chunk ids only.",
    )
    insufficient_evidence: bool = Field(
        ...,
        description="True if retrieved chunks do not speak to the claim or are too weak to decide.",
    )
    conflicting_excerpts: List[ConflictingExcerpt] = Field(default_factory=list)


class StatementResult(BaseModel):
    """Per-statement API response."""

    statement_index: int
    statement_id: Optional[str] = None
    statement_text: str
    speaker: Optional[str] = None
    start_time: Optional[float] = Field(None, description="Seconds from transcript, if provided.")
    end_time: Optional[float] = None
    sentence_class: Optional[str] = None
    contradiction: bool
    confidence: float
    explanation: str
    insufficient_evidence: bool
    conflicting_excerpts: List[ConflictingExcerpt]
    retrieved_evidence: List[EvidenceChunk]


class AnalyzeResponse(BaseModel):
    vector_store_id: str
    results: List[StatementResult]
    utterances_total: int = Field(
        ...,
        description="Non-empty utterances found in the transcript.",
    )
    utterances_analyzed: int = Field(
        ...,
        description="Rows returned (may be less than total if server cap applies).",
    )
    capped: bool = Field(
        False,
        description="True when CASECHECKER_MAX_UTTERANCES truncated the run.",
    )


class UploadFilesResponse(BaseModel):
    vector_store_id: str
    file_batch_id: str
    file_count: int
    status: str


class TranscriptStatement(BaseModel):
    """One entry in transcript JSON (flat array, statements[], transcript[], or events[])."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    text: Optional[str] = None
    statement: Optional[str] = None
    id: Optional[str] = None
    seq_id: Optional[int] = Field(None, alias="seqId")
    speaker: Optional[str] = None
    start_time: Optional[float] = Field(None, alias="startTime")
    end_time: Optional[float] = Field(None, alias="endTime")
    sentence_class: Optional[str] = Field(None, alias="sentenceClass")

    def resolved_text(self) -> str:
        return (self.text or self.statement or "").strip()

    def resolved_id(self) -> Optional[str]:
        if self.id is not None and str(self.id).strip():
            return str(self.id)
        if self.seq_id is not None:
            return str(self.seq_id)
        return None


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    vector_store_configured: bool
    max_utterances_per_request: Optional[int] = Field(
        None,
        description="Server cap per request; None means no cap.",
    )
