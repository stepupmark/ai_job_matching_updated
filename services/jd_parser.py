"""
JD parser — extracts structured fields from raw job description text.
Uses gpt-4o-mini for accuracy; result is cached in Redis by JD hash.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re

from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from resume_matcher.core.config import get_settings
from resume_matcher.models.schemas import ParsedJD

logger = logging.getLogger(__name__)
settings = get_settings()

_client: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client
_JD_PARSE_SYSTEM = """\
Extract structured information from a job description.
Respond ONLY with valid JSON — no markdown, no preamble.

Schema:
{
  "job_title": <string>,                    // primary job title of the position (e.g. "Backend Engineer")
  "required_skills": [<string>, ...],       // must-have technical skills
  "preferred_skills": [<string>, ...],      // nice-to-have skills
  "min_years_experience": <float>,          // minimum years, 0 if not mentioned or no minimum limit
  "max_years_experience": <float|null>,     // maximum years, null if not mentioned or no maximum limit
  "titles": [<string>, ...],                // relevant job titles mentioned
  "education_level": <"phd"|"master"|"bachelor"|"associate"|null>
}

Rules for Experience Extraction:
1. Exact year specifications (e.g., "5 years of experience", "5 years experience", "5 years only") without modifiers like "above/+/at least" or "below/up to/maximum" must be parsed as: min_years_experience = 5.0, max_years_experience = 5.0.
2. Above specifications (e.g., "above 5 years", "more than 5 years", "5+ years", "at least 5 years", "minimum 5 years"): min_years_experience = 5.0, max_years_experience = null.
3. Below specifications (e.g., "below 5 years", "less than 5 years", "up to 5 years", "maximum 5 years"): min_years_experience = 0.0, max_years_experience = 5.0.
4. Range specifications (e.g., "2 to 5 years", "2-5 years"): min_years_experience = 2.0, max_years_experience = 5.0.
"""


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=6))
async def parse_jd(jd_text: str, cache=None) -> ParsedJD:
    """
    Parse a JD into structured fields.
    `cache` is an optional aioredis client for result caching.
    """
    cache_key = "jd_parse:" + hashlib.md5(jd_text.encode()).hexdigest()

    # Try cache first
    if cache is not None:
        cached = await cache.get(cache_key)
        if cached:
            try:
                data = json.loads(cached)
                parsed_obj = ParsedJD(**data, raw_text=jd_text)
                if not parsed_obj.job_title and parsed_obj.titles:
                    parsed_obj.job_title = parsed_obj.titles[0]
                return parsed_obj
            except Exception:
                pass  # cache miss / corrupt → re-parse

    resp = await _get_client().chat.completions.create(
        model=settings.jd_parse_model,
        messages=[
            {"role": "system", "content": _JD_PARSE_SYSTEM},
            {"role": "user", "content": jd_text[:3000]},
        ],
        temperature=0.0,
        max_tokens=300,
        response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content or "{}"

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("JD parse: JSON decode failed, using defaults")
        data = {}

    min_exp_val = data.get("min_years_experience", 0)
    max_exp_val = data.get("max_years_experience", None)

    parsed = ParsedJD(
        job_title=data.get("job_title", ""),
        required_skills=data.get("required_skills", []),
        preferred_skills=data.get("preferred_skills", []),
        min_years_experience=float(min_exp_val) if min_exp_val is not None else 0.0,
        max_years_experience=float(max_exp_val) if max_exp_val is not None else None,
        titles=data.get("titles", []),
        education_level=data.get("education_level"),
        raw_text=jd_text,
    )

    if not parsed.job_title and parsed.titles:
        parsed.job_title = parsed.titles[0]

    # Store in cache
    if cache is not None:
        payload = parsed.model_dump(exclude={"raw_text"})
        await cache.setex(cache_key, settings.cache_ttl_seconds, json.dumps(payload))

    return parsed


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=6))
async def get_llm_match_score(jd_text: str, candidate) -> dict:
    """
    Use GPT-4o-mini to score the candidate's profile against the JD.
    Returns a dict with:
      - role_match_score: float (0.0 to 100.0)
      - skills_match_score: float (0.0 to 100.0)
      - ai_matching_score: float (0.0 to 100.0)
      - rationale: str
    """
    from resume_matcher.services.candidate_store import CandidateRecord
    candidate_rec: CandidateRecord = candidate

    candidate_profile = {
        "name": candidate_rec.candidate_name,
        "role": candidate_rec.role,
        "skills": candidate_rec.skills,
        "total_experience_years": candidate_rec.total_experience_years,
        "titles": candidate_rec.titles,
    }

    prompt = f"""\
Evaluate how well the candidate profile matches the Job Description (JD).
Calculate these 3 factors out of 100%:
1. role_match_score: How well the candidate's roles and job titles align with the JD requirements. Note: This score must depend solely on the candidate's current role and titles, and must be identical/consistent for candidates with the same role and titles regardless of other details like skills or experience.
2. skills_match_score: How well the candidate's skills align with the required and preferred skills in the JD. Note: This score must depend solely on the candidate's skills, and must be identical/consistent for candidates with the same skills regardless of other details like role, titles, or experience.
3. ai_matching_score: The overall matching score showing how well the candidate is suitable for the JD based on their overall profile (combining skills, role, and experience).

Provide a brief, professional rationale (1-2 sentences) justifying the scores.
Be objective and focus on skills, experience level, and role alignment.

Job Description (JD):
{jd_text}

Candidate Profile:
{json.dumps(candidate_profile, indent=2)}

Respond ONLY with a valid JSON object matching this schema:
{{
  "role_match_score": <float between 0.0 and 100.0>,
  "skills_match_score": <float between 0.0 and 100.0>,
  "ai_matching_score": <float between 0.0 and 100.0>,
  "rationale": <string>
}}
Do not return any markdown formatting or extra text.
"""
    try:
        resp = await _get_client().chat.completions.create(
            model=settings.jd_parse_model,
            messages=[
                {"role": "system", "content": "You are a professional technical recruiter."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=300,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content or "{}"
        data = json.loads(content)
        score = data.get("ai_matching_score", data.get("llm_score", 0.0))
        role_score = data.get("role_match_score", 0.0)
        skills_score = data.get("skills_match_score", 0.0)
        rationale = data.get("rationale", "")
        return {
            "role_match_score": round(max(0.0, min(100.0, float(role_score))), 1),
            "skills_match_score": round(max(0.0, min(100.0, float(skills_score))), 1),
            "ai_matching_score": round(max(0.0, min(100.0, float(score))), 1),
            "rationale": str(rationale),
        }
    except Exception as e:
        logger.error(f"Error calling LLM score: {e}")
        return {
            "role_match_score": 0.0,
            "skills_match_score": 0.0,
            "ai_matching_score": 0.0,
            "rationale": f"Scoring failed: {str(e)}",
        }

