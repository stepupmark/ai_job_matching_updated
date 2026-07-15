"""
Matching orchestrator — deterministic 4-factor pipeline.

  1. Parse JD          (gpt-4o-mini, extracts skills/titles/experience — cached)
  2. Score candidates  (pure Python, in-process, no embeddings/LLM calls)
  3. Sort & return top-N

Inclusion rule: any candidate with >= settings.skill_filter_min_matches
overlapping skill is included in the ranked list — never hard-excluded.
"""
from __future__ import annotations

import logging
import time

from resume_matcher.core.config import get_settings
from resume_matcher.models.schemas import CandidateScore, MatchResponse, ParsedJD, RankedCandidate
from resume_matcher.services.jd_parser import parse_jd
from resume_matcher.services.scorer import ScoredCandidate, score_candidates
from resume_matcher.services.candidate_store import get_candidate_store

logger = logging.getLogger(__name__)
settings = get_settings()


def get_experience_required_str(min_exp: float, max_exp: float | None) -> str:
    if min_exp > 0 and max_exp is not None:
        if min_exp == max_exp:
            return f"{int(min_exp)} years" if min_exp.is_integer() else f"{min_exp} years"
        min_str = f"{int(min_exp)}" if min_exp.is_integer() else f"{min_exp}"
        max_str = f"{int(max_exp)}" if max_exp.is_integer() else f"{max_exp}"
        return f"{min_str}-{max_str} years"
    elif min_exp > 0 and max_exp is None:
        min_str = f"{int(min_exp)}" if min_exp.is_integer() else f"{min_exp}"
        return f"{min_str}+ years"
    elif min_exp == 0 and max_exp is not None:
        max_str = f"{int(max_exp)}" if max_exp.is_integer() else f"{max_exp}"
        return f"Up to {max_str} years"
    else:
        return "Not specified"


async def match(jd_text: str, top_n: int = 10, cache=None) -> MatchResponse:
    timings: dict[str, float] = {}
    store = get_candidate_store()
    total_pool = store.total

    # Parse JD (cached by hash)
    t0 = time.perf_counter()
    jd: ParsedJD = await parse_jd(jd_text, cache=cache)
    timings["jd_parse_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    # Score every candidate deterministically
    t0 = time.perf_counter()
    all_records = store.get_all()
    scored: list[ScoredCandidate] = score_candidates(all_records, jd)
    timings["scoring_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    after_skill_filter = len(scored)
    top = scored[:top_n]

    from resume_matcher.services.jd_parser import get_llm_match_score
    import asyncio
    
    t_llm = time.perf_counter()
    llm_score_tasks = [get_llm_match_score(jd_text, c.record) for c in top]
    llm_scores = await asyncio.gather(*llm_score_tasks)
    timings["llm_scoring_ms"] = round((time.perf_counter() - t_llm) * 1000, 1)

    results: list[RankedCandidate] = []
    for i, (c, llm_res) in enumerate(zip(top, llm_scores), start=1):
        int_score = c.record.interview_score
        if int_score is not None:
            int_score = round(int_score)

        r_score = int(round(llm_res.get("role_match_score", c.role_score * 100)))
        s_score = int(round(llm_res.get("skills_match_score", c.skills_score * 100)))
        e_score = int(round(c.experience_score * 100))

        if int_score is not None:
            total_w = settings.weight_role + settings.weight_skills + settings.weight_experience + settings.weight_interview
            combined = (
                (settings.weight_role * r_score)
                + (settings.weight_skills * s_score)
                + (settings.weight_experience * e_score)
                + (settings.weight_interview * int_score)
            ) / total_w
        else:
            total_w = settings.weight_role + settings.weight_skills + settings.weight_experience
            combined = (
                (settings.weight_role * r_score)
                + (settings.weight_skills * s_score)
                + (settings.weight_experience * e_score)
            ) / total_w

        results.append(RankedCandidate(
            candidate_id=c.record.candidate_id,
            name=c.record.candidate_name,
            role_applied=c.record.role,
            interview_score=int_score,
            skills=c.record.skills,
            role_match_score=r_score,
            skills_match_score=s_score,
            ai_matching_score=int(round(combined)),
            rationale=llm_res.get("rationale", ""),
        ))

    # Sort candidates by:
    # 1. ai_matching_score (overall match score shown first)
    # 2. matched_skill_count
    # 3. role_match_score
    # 4. skills_match_score
    # 5. experience (e_score)
    # 6. interview_score (least priority)
    paired = list(zip(results, top))
    paired.sort(
        key=lambda pair: (
            pair[0].ai_matching_score,
            pair[1].matched_skill_count,
            pair[0].role_match_score,
            pair[0].skills_match_score,
            pair[1].experience_score,
            pair[0].interview_score if pair[0].interview_score is not None else -1
        ),
        reverse=True
    )
    results = [p[0] for p in paired]

    timings["total_ms"] = round(sum(timings.values()), 1)

    return MatchResponse(
        job_title=jd.job_title,
        experience_required=get_experience_required_str(jd.min_years_experience, jd.max_years_experience),
        ranked_candidates=results,
    )
