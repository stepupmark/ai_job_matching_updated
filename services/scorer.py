"""
Deterministic 4-factor candidate scorer with multi-layer matching and hard filters.
"""
from __future__ import annotations

import re
import logging
from dataclasses import dataclass

from resume_matcher.core.config import get_settings
from resume_matcher.models.schemas import ParsedJD
from resume_matcher.services.candidate_store import CandidateRecord

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class ScoredCandidate:
    record: CandidateRecord
    skills_score: float
    role_score: float
    experience_score: float
    interview_score: float | None
    composite_score: float
    matched_skills: list[str]
    matched_skill_count: int
    is_partial_match: bool

def _normalise(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _classify_role(role_name: str) -> str:
    if not role_name:
        return "other"
    norm = _normalise(role_name)
    # Unrelated Category (HR, Sales, Recruiter, Marketing, Business Dev)
    if any(w in norm for w in ["hr", "humanresources", "sales", "marketing", "recruiter", "executive", "businessdevelopment"]):
        return "unrelated"
    # AI/ML Category
    if any(w in norm for w in ["ai", "ml", "nlp", "genai", "generative", "machinelearning", "datascientist", "datascience", "deeplearning"]):
        return "ai_ml"
    # Frontend Category
    if any(w in norm for w in ["frontend", "ui", "ux", "react", "angular", "vue"]):
        return "frontend"
    # Full-Stack / Backend Category
    if any(w in norm for w in ["fullstack", "backend", "softwareengineer", "developer", "programmer", "python", "fastapi"]):
        return "fullstack_backend"
    return "other"


def _skills_score(rec: CandidateRecord, jd: ParsedJD) -> tuple[float, list[str], int, bool]:
    """
    Compute skill score as total number of matched candidate skills divided by total number of unique JD skills.
    Direct matching is used (no synonyms, all skills have equal weight 1.0).
    """
    # Normalize candidate skills
    cand_skills_normalized = {}
    for s in rec.skills:
        c_norm = _normalise(s)
        cand_skills_normalized[c_norm] = s

    # Get all unique JD skills (both required and preferred)
    jd_skills_to_check = []
    seen = set()
    for s in jd.required_skills + jd.preferred_skills:
        r_norm = _normalise(s)
        if r_norm and r_norm not in seen:
            seen.add(r_norm)
            jd_skills_to_check.append((s, r_norm))

    total_skills = len(jd_skills_to_check)
    if total_skills == 0:
        return 0.5, [], 0, False

    matched_names = []
    matched_count = 0

    for orig_name, r_norm in jd_skills_to_check:
        # Direct match
        if r_norm in cand_skills_normalized:
            matched_names.append(cand_skills_normalized[r_norm])
            matched_count += 1

    score = matched_count / total_skills
    score = min(1.0, score)

    is_partial = 0 < matched_count < total_skills

    return round(score, 4), matched_names, matched_count, is_partial


def _role_score(rec: CandidateRecord, jd: ParsedJD) -> float:
    """
    Token-overlap similarity between candidate's past titles (role +
    experience[].role) and JD titles. Cheap, deterministic.
    """
    if not jd.titles:
        return 0.5

    jd_tokens: set[str] = set()
    for t in jd.titles:
        jd_tokens |= {_normalise(w) for w in t.lower().split() if len(w) > 2}

    if not jd_tokens:
        return 0.5

    best = 0.0
    for title in rec.titles:
        cand_tokens = {_normalise(w) for w in title.lower().split() if len(w) > 2}
        if not cand_tokens:
            continue
        overlap = len(jd_tokens & cand_tokens) / len(jd_tokens)
        best = max(best, overlap)

    return round(min(1.0, best), 4)


def _experience_score(rec: CandidateRecord, jd: ParsedJD) -> float:
    min_exp = jd.min_years_experience
    max_exp = jd.max_years_experience
    if rec.total_experience_years >= min_exp and (max_exp is None or rec.total_experience_years <= max_exp):
        return 1.0
    if min_exp <= 0:
        return 1.0
    return round(max(0.0, rec.total_experience_years / min_exp) * 0.8, 4)


def _interview_score(rec: CandidateRecord) -> float | None:
    if rec.interview_score is None:
        return None
    return round(max(0.0, min(100.0, rec.interview_score)) / 100.0, 4)


def score_candidates(
    records: list[CandidateRecord],
    jd: ParsedJD,
) -> list[ScoredCandidate]:
    """
    Score every candidate against the JD.
    """
    results: list[ScoredCandidate] = []

    for rec in records:
        # Experience range filtering
        min_exp = jd.min_years_experience
        max_exp = jd.max_years_experience
        if min_exp > 0 and rec.total_experience_years < min_exp:
            continue
        if max_exp is not None and rec.total_experience_years > max_exp:
            continue

        skills_score, matched, matched_count, is_partial = _skills_score(rec, jd)

        # Skip only if genuinely no match (at least 1 matching skill is required)
        if matched_count < 1:
            continue

        role_score = _role_score(rec, jd)
        experience_score = _experience_score(rec, jd)
        interview_score = _interview_score(rec)

        remaining = settings.weight_skills + settings.weight_role + settings.weight_experience
        composite = (
            (settings.weight_skills / remaining) * skills_score
            + (settings.weight_role / remaining) * role_score
            + (settings.weight_experience / remaining) * experience_score
        )

        results.append(ScoredCandidate(
            record=rec,
            skills_score=skills_score,
            role_score=role_score,
            experience_score=experience_score,
            interview_score=interview_score,
            composite_score=round(composite, 4),
            matched_skills=matched,
            matched_skill_count=matched_count,
            is_partial_match=is_partial,
        ))

    # Sort primarily by matched_skill_count (descending), secondarily by composite_score (descending), and lastly by interview_score
    results.sort(key=lambda c: (
        c.matched_skill_count,
        c.composite_score,
        c.interview_score if c.interview_score is not None else -1
    ), reverse=True)
    return results
