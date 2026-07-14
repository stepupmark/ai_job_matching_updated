"""
Router: /match

POST /match     — match a JD against all registered candidates
"""
from __future__ import annotations

import io
import logging
import re
import docx

from fastapi import APIRouter, HTTPException, Request, status, File, UploadFile
from pypdf import PdfReader

from resume_matcher.models.schemas import MatchResponse
from resume_matcher.services.cache import get_cached_match, set_cached_match
from resume_matcher.services.matcher import match
from resume_matcher.services.candidate_store import get_candidate_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/match", tags=["Matching"])


@router.post("", response_model=MatchResponse)
async def match_jd(
    request: Request,
    file: UploadFile = File(..., description="Job Description PDF file"),
):
    """
    Match a job description (uploaded as a PDF) against all registered candidates.

    Returns ranked candidates scored on skills, role match, experience, and
    interview score, with per-stage timing.

    The result is cached for 1 hour (Redis). Identical JD + top_n requests
    return immediately without re-running the pipeline.
    """
    store = get_candidate_store()
    if store.total == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No candidates registered yet. POST to /candidates/register first.",
        )

    filename_lower = file.filename.lower()
    allowed_extensions = (".pdf", ".docx", ".doc", ".txt")
    if not filename_lower.endswith(allowed_extensions):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file format. Supported extensions: .pdf, .docx, .doc, .txt",
        )

    # Read and parse PDF
    try:
        contents = await file.read()
        jd_text = ""
        
        if filename_lower.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(contents))
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    jd_text += text + "\n"
        elif filename_lower.endswith(".docx"):
            doc = docx.Document(io.BytesIO(contents))
            jd_text = "\n".join([p.text for p in doc.paragraphs if p.text])
        elif filename_lower.endswith(".txt"):
            try:
                jd_text = contents.decode("utf-8")
            except UnicodeDecodeError:
                jd_text = contents.decode("latin-1")
        elif filename_lower.endswith(".doc"):
            # Fallback text extraction for legacy doc (OLE format)
            try:
                raw_str = contents.decode("utf-16-le", errors="ignore")
                cleaned = "".join(c for c in raw_str if c.isprintable() or c in "\n\r\t")
                cleaned = re.sub(r'\s+', ' ', cleaned)
                if len(cleaned.strip()) > 100:
                    jd_text = cleaned
            except Exception:
                pass
            
            if not jd_text:
                raw_str = contents.decode("utf-8", errors="ignore")
                cleaned = "".join(c for c in raw_str if c.isprintable() or c in "\n\r\t")
                jd_text = cleaned

            # Clean out binary garbage lines
            lines = []
            for line in jd_text.split('\n'):
                line_stripped = line.strip()
                if not line_stripped:
                    continue
                # Keep lines that are mostly printable/readable ASCII/Unicode
                alnum_spaces = sum(1 for c in line_stripped if c.isalnum() or c.isspace() or c in ".,;:!?-()[]{}@#&*'")
                if len(line_stripped) > 0 and (alnum_spaces / len(line_stripped)) > 0.7:
                    lines.append(line_stripped)
            jd_text = "\n".join(lines)

        jd_text = jd_text.strip()
    except Exception as e:
        logger.error("Failed to parse file %s: %s", file.filename, e)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse file {file.filename}: {str(e)}",
        )

    if not jd_text or len(jd_text) < 50:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Extracted text from the file must be at least 50 characters long.",
        )

    top_n_val = store.total

    cached = await get_cached_match(jd_text, top_n_val)
    if cached:
        logger.info("Cache hit for JD (len=%d)", len(jd_text))
        try:
            return MatchResponse(**cached)
        except Exception as e:
            logger.warning("Cache schema mismatch: %s. Re-running match.", e)

    cache_client = getattr(request.app.state, "cache", None)
    result = await match(jd_text, top_n=top_n_val, cache=cache_client)

    await set_cached_match(jd_text, top_n_val, result.model_dump())

    return result
