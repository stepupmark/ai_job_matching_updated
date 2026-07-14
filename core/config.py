from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # OpenAI — used only to extract structured fields (skills/titles/experience) from JD text
    openai_api_key: str
    jd_parse_model: str = "gpt-4o-mini"

    # Candidate store
    candidate_store_path: str = "./data/candidates.json"

    # Candidate pool sizing
    skill_filter_min_matches: int = 1    # minimum skill overlap to include a candidate at all
    final_top_n: int = 10                # results returned to caller by default

    # Scoring weights (must sum to 1.0) — 4-factor deterministic model
    weight_skills: float = 0.50
    weight_role: float = 0.25
    weight_experience: float = 0.15
    weight_interview: float = 0.10

    # Redis cache (optional — falls back to no caching if unavailable)
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 3600        # 1h TTL on JD match cache

    model_config = {"env_file": ".env", "extra": "ignore"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
