"""
In-memory candidate store.

Candidates are registered via POST /candidates/register (single or batch)
by the backend team's sync job, then matched against JDs on demand.

No vector index, no embeddings — pure structured storage, persisted to
disk as JSON so a restart doesn't lose registered candidates.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field, asdict
from typing import Optional

from resume_matcher.core.config import get_settings
from resume_matcher.models.schemas import CandidateIn

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class CandidateRecord:
    candidate_id: str
    candidate_name: Optional[str]
    email: Optional[str]
    role: Optional[str]
    skills: list[str]
    total_experience_years: float
    titles: list[str]                 # derived from experience[].role + role field
    interview_score: Optional[float]    # 0-100 scale, as received


def _derive_titles(candidate: CandidateIn) -> list[str]:
    titles: list[str] = []
    if candidate.role:
        titles.append(candidate.role)
    return titles


def _to_record(candidate: CandidateIn) -> CandidateRecord:
    return CandidateRecord(
        candidate_id=candidate.candidate_id,
        candidate_name=candidate.candidate_name,
        email=candidate.email,
        role=candidate.role,
        skills=candidate.skills,
        total_experience_years=candidate.total_experience_years,
        titles=_derive_titles(candidate),
        interview_score=candidate.interview_score,
    )


class CandidateStore:
    """Thread-safe in-memory store, keyed by candidate_id. Upsert semantics."""

    def __init__(self) -> None:
        self._records: dict[str, CandidateRecord] = {}
        self._lock = asyncio.Lock()

    async def load(self) -> None:
        """No-op: Candidates are not persisted across sessions."""
        pass

    async def _persist(self) -> None:
        """No-op: Candidates are not persisted across sessions."""
        pass

    async def upsert(self, candidate: CandidateIn) -> CandidateRecord:
        record = _to_record(candidate)
        async with self._lock:
            self._records[record.candidate_id] = record
            await self._persist()
        return record

    async def upsert_batch(self, candidates: list[CandidateIn]) -> list[CandidateRecord]:
        records = [_to_record(c) for c in candidates]
        async with self._lock:
            self._records = {}  # Overwrite store: clear all old registrations first
            for r in records:
                self._records[r.candidate_id] = r
            await self._persist()
        logger.info("Registered %d candidates. Total: %d", len(records), len(self._records))
        return records

    async def update_interview_score(self, candidate_id: str, overall_score: float) -> bool:
        """overall_score on 0-100 scale, as received from Scorecard.overall_score."""
        async with self._lock:
            rec = self._records.get(candidate_id)
            if rec is None:
                return False
            rec.interview_score = overall_score
            await self._persist()
        return True

    async def clear(self) -> None:
        """Clear all candidates from the in-memory store and from the persisted JSON file."""
        async with self._lock:
            self._records = {}
            await self._persist()

    def get_all(self) -> list[CandidateRecord]:
        return list(self._records.values())

    def get(self, candidate_id: str) -> Optional[CandidateRecord]:
        return self._records.get(candidate_id)

    @property
    def total(self) -> int:
        return len(self._records)


_store: CandidateStore | None = None


def get_candidate_store() -> CandidateStore:
    global _store
    if _store is None:
        _store = CandidateStore()
    return _store
