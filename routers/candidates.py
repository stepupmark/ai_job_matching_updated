"""
Router: /candidates

POST  /candidates/register             — register/update a single candidate
POST  /candidates/register/batch       — register/update up to 1000 candidates
PATCH /candidates/{candidate_id}/score — update a candidate's overall_score (post-interview)
GET   /candidates/count                — total registered
GET   /candidates/{candidate_id}       — fetch one registered candidate (debug/verification)
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from resume_matcher.models.schemas import CandidateIn, CandidateRegisterBatch, CandidateRegistered
from resume_matcher.services.cache import clear_match_cache
from resume_matcher.services.candidate_store import get_candidate_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/candidates", tags=["Candidates"])


@router.post("/register", response_model=CandidateRegistered, status_code=status.HTTP_201_CREATED)
async def register_candidate(payload: CandidateIn):
    """
    Register or update a single candidate. Upsert by candidate_id —
    calling this again with the same ID overwrites the stored record.
    """
    store = get_candidate_store()
    record = await store.upsert(payload)
    await clear_match_cache()
    return CandidateRegistered(candidate_id=record.candidate_id, candidate_name=record.candidate_name)


@router.post("/register/batch", response_model=CandidateRegisterBatch, status_code=status.HTTP_201_CREATED)
async def register_batch(candidates: list[CandidateIn]):
    """
    Register or update up to 1000 candidates in one call.
    Intended for the backend team's periodic sync job.
    """
    if len(candidates) > 1000:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 1000 candidates per batch request.",
        )

    if not candidates:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty candidate list.")

    records = await get_candidate_store().upsert_batch(candidates)
    registered = [
        CandidateRegistered(candidate_id=r.candidate_id, candidate_name=r.candidate_name)
        for r in records
    ]
    await clear_match_cache()
    return CandidateRegisterBatch(registered=registered, failed=[])


class ScoreUpdate(BaseModel):
    overall_score: float = Field(..., ge=0.0, le=100.0, description="Scorecard.overall_score, 0-100 scale")


@router.patch("/{candidate_id}/score")
async def update_score(candidate_id: str, payload: ScoreUpdate):
    """
    Update a candidate's interview score after their Scorecard is finalized.
    Call this whenever Scorecard.overall_score changes for a candidate.
    """
    store = get_candidate_store()
    updated = await store.update_interview_score(candidate_id, payload.overall_score)
    if not updated:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Candidate not found. Register first.")
    await clear_match_cache()
    return {"candidate_id": candidate_id, "overall_score": payload.overall_score, "status": "updated"}


@router.get("/count")
async def get_count():
    return {"registered_candidates": get_candidate_store().total}


@router.get("/{candidate_id}")
async def get_candidate(candidate_id: str):
    rec = get_candidate_store().get(candidate_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Candidate not found.")
    return rec
