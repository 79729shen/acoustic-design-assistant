"""Pydantic models for API requests and for validating LLM structured output."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: List[ChatMessage] = Field(default_factory=list, max_length=20)
    mode: Literal["auto", "offline"] = "auto"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "bm25", "dense"] = "hybrid"
    synonyms: bool = True


class ToolRequest(BaseModel):
    arguments: Dict[str, Any] = Field(default_factory=dict)


class ReviewRequest(BaseModel):
    spec: Dict[str, Any]
    use_llm: bool = True


class FRAnalyzeRequest(BaseModel):
    csv_text: str = Field(min_length=1, max_length=5_000_000)
    normalize_at_hz: Optional[float] = 1000.0
    sensitivity_tolerance_db: float = 3.0
    mask: Optional[List[Dict[str, float]]] = None


class SignalAnalyzeRequest(BaseModel):
    csv_text: str = Field(min_length=1, max_length=20_000_000)
    fs_hz: Optional[float] = None
    column: Optional[str] = None
    n_harmonics: int = Field(default=5, ge=2, le=20)


# ------------------------------------------------- LLM structured output model
class ReviewRisk(BaseModel):
    finding_id: str
    severity: Literal["info", "warning", "error"]
    explanation: str


class ReviewRecommendation(BaseModel):
    action: str
    reason: str
    citations: List[int]


class ReviewNarrative(BaseModel):
    """Must stay in sync with prompts.REVIEW_NARRATIVE_SCHEMA (tested)."""
    summary: str
    risks: List[ReviewRisk]
    recommendations: List[ReviewRecommendation]
    questions_for_engineer: List[str]
    confidence: Literal["high", "medium", "low"]
