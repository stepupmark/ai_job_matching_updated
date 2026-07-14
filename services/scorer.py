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

# Canonical skill synonyms
SYNONYMS = {
    "llm": "generativeai",
    "largelanguagemodels": "generativeai",
    "genai": "generativeai",
    "generativeai": "generativeai",
    
    "nlp": "nlp",
    "naturallanguageprocessing": "nlp",
    
    "transformermodels": "transformermodels",
    "transformers": "transformermodels",
    
    "openaiapi": "openaiapi",
    "openai": "openaiapi",
    
    "fastapi": "fastapi",
    "python": "python",
    
    "machinelearning": "machinelearning",
    "ml": "machinelearning",
}

# Skill weights mapping
SKILL_WEIGHTS = {
    "generativeai": 3.0,
    "nlp": 3.0,
    "openaiapi": 3.0,
    "transformermodels": 3.0,
    "machinelearning": 3.0,
    "python": 3.0,
    "fastapi": 3.0,
    
    "html": 0.5,
    "css": 0.5,
    "javascript": 0.5,
    "js": 0.5,
}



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
    Compute skill score as total weight of matched candidate skills divided by total weight of required JD skills.
    Synonyms are canonicalized.
    """
    # Canonicalize candidate skills
    cand_skills_canonical = {}
    for s in rec.skills:
        c_norm = _normalise(s)
        c_canon = SYNONYMS.get(c_norm, c_norm)
        cand_skills_canonical[c_canon] = s

    # Get required JD skills and their weights
    req_canon_list = []
    req_weights = []
    for s in jd.required_skills:
        r_norm = _normalise(s)
        r_canon = SYNONYMS.get(r_norm, r_norm)
        req_canon_list.append((s, r_canon))
        req_weights.append(SKILL_WEIGHTS.get(r_canon, 1.0))

    total_required_weight = sum(req_weights)
    if total_required_weight == 0:
        # Fallback to preferred skills if no required skills are listed
        pref_canon_list = []
        pref_weights = []
        for s in jd.preferred_skills:
            p_norm = _normalise(s)
            p_canon = SYNONYMS.get(p_norm, p_norm)
            pref_canon_list.append((s, p_canon))
            pref_weights.append(SKILL_WEIGHTS.get(p_canon, 1.0))
        total_required_weight = sum(pref_weights)
        jd_skills_to_check = pref_canon_list
        weights_to_check = pref_weights
    else:
        jd_skills_to_check = req_canon_list
        weights_to_check = req_weights

    if total_required_weight == 0:
        return 0.5, [], 0, False

    matched_weight = 0.0
    matched_names = []
    matched_count = 0
    matched_required_canons = set()

    for (orig_name, r_canon), weight in zip(jd_skills_to_check, weights_to_check):
        # Direct or synonym match
        if r_canon in cand_skills_canonical:
            matched_weight += weight
            matched_names.append(cand_skills_canonical[r_canon])
            matched_count += 1
            matched_required_canons.add(r_canon)

    score = matched_weight / total_required_weight
    score = min(1.0, score)

    is_partial = False
    if len(jd_skills_to_check) > 0:
        matched_len = len(matched_required_canons)
        is_partial = 0 < matched_len < len(jd_skills_to_check)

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
    Score every candidate against the JD, applying hard filters first to exclude unrelated profiles.
    """
    results: list[ScoredCandidate] = []

    # Identify if JD is for a technical role
    jd_categories = {_classify_role(t) for t in jd.titles}
    is_tech_jd = any(c in jd_categories for c in ["ai_ml", "fullstack_backend", "frontend"])

    for rec in records:
        # Hard Filter: Reject Sales / HR for tech JDs
        if is_tech_jd:
            main_cand_category = _classify_role(rec.role)
            cand_categories = {_classify_role(t) for t in rec.titles}
            if main_cand_category == "unrelated" or cand_categories == {"unrelated"}:
                logger.info("Hard filtered candidate %s (%s) for tech JD", rec.candidate_id, rec.role)
                continue

        # Experience range filtering
        min_exp = jd.min_years_experience
        max_exp = jd.max_years_experience
        if min_exp > 0 and rec.total_experience_years < min_exp:
            continue
        if max_exp is not None and rec.total_experience_years > max_exp:
            continue

        skills_score, matched, matched_count, is_partial = _skills_score(rec, jd)

        # Skip only if genuinely no match or if minimum matches setting is not met
        if matched_count < settings.skill_filter_min_matches:
            continue

        role_score = _role_score(rec, jd)
        experience_score = _experience_score(rec, jd)
        interview_score = _interview_score(rec)

        if interview_score is not None:
            composite = (
                settings.weight_skills * skills_score
                + settings.weight_role * role_score
                + settings.weight_experience * experience_score
                + settings.weight_interview * interview_score
            )
        else:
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

    # Sort primarily by matched_skill_count (descending), secondarily by composite_score (descending)
    results.sort(key=lambda c: (c.matched_skill_count, c.composite_score), reverse=True)
    return results
