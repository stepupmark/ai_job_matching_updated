from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Optional


# ── Candidate registration (input contract from backend team) ─────────────────

class ExperienceEntry(BaseModel):
    """One entry from the candidate's experience[] field."""
    role: Optional[str] = None
    company: Optional[str] = None
    duration: Optional[str] = None
    description: Optional[str] = None


class CandidateIn(BaseModel):
    """
    Candidate payload as sent by the backend team's API/sync job.
    Field names mirror CandidateProfile / Scorecard models directly —
    no parsing or inference required on our side.
    """
    candidate_id: str = Field(..., description="External ID — UUID from CandidateProfile")
    candidate_name: Optional[str] = None
    email: Optional[str] = None

    role: Optional[str] = None                          # CandidateProfile.role
    skills: list[str] = []                               # CandidateProfile.skills
    total_experience_years: float = 0.0                  # CandidateProfile.total_experience_years
    experience: list[ExperienceEntry] = []                # CandidateProfile.experience

    interview_score: Optional[float] = Field(
        default=None, ge=0.0, le=100.0,
        description="Interview score, 0-100 scale. None if not yet interviewed."
    )


class CandidateRegistered(BaseModel):
    candidate_id: str
    candidate_name: Optional[str]
    status: str = "registered"


class CandidateRegisterBatch(BaseModel):
    registered: list[CandidateRegistered]
    failed: list[dict]


# ── Job Description ───────────────────────────────────────────────────────────

class ParsedJD(BaseModel):
    job_title: str = ""
    required_skills: list[str] = []
    preferred_skills: list[str] = []
    min_years_experience: float = 0.0
    max_years_experience: Optional[float] = None
    titles: list[str] = []
    education_level: Optional[str] = None
    raw_text: str


class MatchRequest(BaseModel):
    jd_text: str = Field(..., min_length=50, description="Full job description text")


# ── Scoring ───────────────────────────────────────────────────────────────────

class CandidateScore(BaseModel):
    candidate_id: str
    candidate_name: Optional[str]
    email: Optional[str]
    role: Optional[str]

    # component scores (0.0 – 1.0)
    skills_score: float
    role_score: float
    experience_score: float
    interview_score: Optional[float] = None   # None if candidate hasn't interviewed yet

    # composite (weighted sum of the 4 components above)
    composite_score: float

    # transparency fields
    matched_skills: list[str] = []
    matched_skill_count: int = 0
    is_partial_match: bool = False      # True if only some (not all) required skills matched

    rank: int


class RankedCandidate(BaseModel):
    candidate_id: Optional[str] = None
    name: Optional[str] = None
    role_applied: Optional[str] = None
    interview_score: Optional[int] = None
    skills: list[str] = []
    role_match_score: int
    skills_match_score: int
    ai_matching_score: int
    rationale: str


class MatchResponse(BaseModel):
    job_title: str
    experience_required: str
    ranked_candidates: list[RankedCandidate]


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    registered_candidates: int
    cache: str
