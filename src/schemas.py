from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class Paper(BaseModel):
    paper_id: str
    reference: str
    title: str
    abstract: str


class FaveExample(BaseModel):
    example_id: str
    query: str
    papers: list[Paper]


class GeneratedSummary(BaseModel):
    example_id: str
    model_name: str
    prompt_version: str
    summary_text: str


class SentenceClaim(BaseModel):
    example_id: str
    sentence_id: str
    sentence_text: str
    cited_paper_ids: list[str]


class ClaimCheck(BaseModel):
    example_id: str
    sentence_id: str
    sentence_text: str
    cited_paper_ids: list[str]
    critique: str
    supported: bool
    revised_claim: str | None = None
    confidence: float | None = None


class RevisionResult(BaseModel):
    example_id: str
    original_summary: str
    critique_bundle: str
    revised_summary: str


class HaluEvalItem(BaseModel):
    item_id: str
    document: str
    summary_text: str
    label: Literal["faithful", "hallucinated"]


class HaluClaim(BaseModel):
    item_id: str
    claim_id: str
    claim_text: str


class HaluClaimCheck(BaseModel):
    item_id: str
    claim_id: str
    claim_text: str
    supported: bool
    confidence: float
