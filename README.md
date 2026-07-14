# Resume Matcher API — Integration Service

Deterministic candidate-to-JD ranking service. The backend team registers candidates (mirroring `CandidateProfile` + `Scorecard.overall_score`), then calls `/match` with a JD to get ranked results in well under a second, even for thousands of candidates.

This service owns **only the matching logic** — no DB access, no auth, no coupling to Django. It's a stateless scoring layer the backend integrates with over HTTP.

## Integration contract

### 1. Register candidates (one-time sync + on create/update)

```bash
POST /candidates/register/batch
Content-Type: application/json

[
  {
    "candidate_id": "1a733bd9-9d14-4cf3-bd74-09ac836d54e5",
    "candidate_name": "Vamshi",
    "email": "masters.vamshi@example.com",
    "role": "Program Manager",
    "skills": ["Business Strategy Development", "Operations Management", "Account Management"],
    "total_experience_years": 14.0,
    "experience": [
      {"role": "Program Manager", "company": "L&T Semiconductor", "duration": "1 year 8 months"}
    ],
    "overall_score": 0.0
  }
]
```

Field mapping from your Django models:

| Our field | Source |
|---|---|
| `candidate_id` | `CandidateProfile.id` (UUID) |
| `role` | `CandidateProfile.role` |
| `skills` | `CandidateProfile.skills` |
| `total_experience_years` | `CandidateProfile.total_experience_years` |
| `experience` | `CandidateProfile.experience` (list of role/company/duration) |
| `overall_score` | `Scorecard.overall_score` (0–100 scale) — omit/null if not yet interviewed |

This is an **upsert** — call it again with the same `candidate_id` to update. Use this for your periodic sync job, or call `/candidates/register` (singular) on individual candidate create/update webhooks.

### 2. Push interview scores as they complete

```bash
PATCH /candidates/{candidate_id}/score
Content-Type: application/json

{ "overall_score": 78.5 }
```

Call this whenever `Scorecard.overall_score` changes for a candidate — no need to re-send the whole profile.

### 3. Match a JD

```bash
POST /match
Content-Type: application/json

{ "jd_text": "Senior Program Manager with 10+ years in operations and strategy...", "top_n": 10 }
```

## Scoring model

```
composite = 0.40 * skills_score
          + 0.20 * role_score
          + 0.20 * experience_score
          + 0.20 * interview_score
```

- **skills_score** — required skills weighted 75%, preferred 25%, as coverage ratios against the JD's extracted skill list.
- **role_score** — token overlap between candidate's `role` + past `experience[].role` and the JD's mentioned titles.
- **experience_score** — 1.0 if `total_experience_years` meets/exceeds the JD minimum (small bonus for excess), tapered below.
- **interview_score** — `overall_score / 100`. If `overall_score` is null (not yet interviewed), this weight (0.20) is redistributed proportionally across the other three so scores stay comparable.

**Inclusion rule:** a candidate appears in results as long as they match **at least one** required or preferred skill — never hard-excluded. Partial matches (some but not all required skills) are flagged `is_partial_match: true` and sink naturally in rank rather than being dropped.

## Response shape

```json
{
  "total_pool": 5000,
  "after_skill_filter": 1240,
  "results": [
    {
      "rank": 1,
      "candidate_id": "comp-001",
      "candidate_name": "Strong Competitor",
      "composite_score": 0.817,
      "skills_score": 0.88,
      "role_score": 0.67,
      "experience_score": 0.82,
      "interview_score": 0.85,
      "matched_skills": ["Program/Project Management", "Operations Management", "..."],
      "matched_skill_count": 4,
      "is_partial_match": false
    },
    {
      "rank": 2,
      "candidate_id": "1a733bd9-9d14-4cf3-bd74-09ac836d54e5",
      "candidate_name": "Vamshi",
      "composite_score": 0.709,
      "skills_score": 1.0,
      "interview_score": 0.0,
      "is_partial_match": false
    }
  ],
  "weights": { "skills": 0.4, "role": 0.2, "experience": 0.2, "interview": 0.2 },
  "latency_ms": { "jd_parse_ms": 320, "scoring_ms": 8, "total_ms": 328 }
}
```

## Setup

```bash
cp .env.example .env
# set OPENAI_API_KEY (used only for JD parsing, not candidate data)

pip install -r requirements.txt
uvicorn resume_matcher.main:app --host 0.0.0.0 --port 8000
```

Swagger UI: http://localhost:8000/docs

## Tested against real data

`services/scorer.py` was validated against the actual `masters.vamshi` candidate from your admin panel — full skills/role/experience match (`total_experience_years=14.0`, `role="Program Manager"`, 16 listed skills) but `overall_score=0.0` (failed interview — gibberish typed answers, dummy audio). Result: candidate is correctly retained in the ranked list, not excluded, but scored down to reflect the failed interview (composite 0.709 vs a hypothetical 0.817 for a candidate with fewer skills but a real 85/100 interview score).

## File structure

```
resume_matcher/
  core/config.py              # Settings incl. scoring weights
  models/schemas.py           # CandidateIn / CandidateScore / MatchResponse contracts
  services/
    candidate_store.py        # In-memory upsert store, persisted to disk
    scorer.py                 # 4-factor deterministic scoring
    matcher.py                # Orchestrates JD parse + scoring
    jd_parser.py               # JD → structured fields (gpt-4o-mini, cached)
    cache.py                   # Redis result cache (optional)
  routers/
    candidates.py               # Register / update score / count
    match.py                    # /match endpoint
  main.py
```
