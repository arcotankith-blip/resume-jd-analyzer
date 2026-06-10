"""Gemini-backed analysis engine using the google-genai SDK.

Uses JSON-mode structured output for analysis so the response is guaranteed
to parse into AnalysisResult, and streaming for the keyword coach feature.
"""

from __future__ import annotations

import json
import os
from typing import Any, Generator

from google import genai
from google.genai import types

from .models import AnalysisResult

DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"

GEMINI_MODELS = [
    "gemini-2.0-flash",
    "gemini-1.5-pro",
    "gemini-1.5-flash",
]

_MAX_CHARS = 60_000

_SYSTEM_PROMPT = """\
You are an expert technical recruiter and ATS (applicant-tracking system) analyst.
Given a candidate's resume and a job description, you must return a JSON object that
exactly matches the schema provided. Be specific, concrete, and actionable.
"""

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "match_score": {
            "type": "integer",
            "description": "Overall fit score, 0–100.",
        },
        "summary": {
            "type": "string",
            "description": "2–4 sentence overview of how well the resume fits the role.",
        },
        "matched_keywords": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Important JD keywords already present in the resume.",
        },
        "missing_keywords": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Important JD keywords absent from the resume.",
        },
        "improvement_areas": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "issue": {"type": "string"},
                    "suggestion": {"type": "string"},
                    "priority": {
                        "type": "string",
                        "enum": ["High", "Medium", "Low"],
                    },
                },
                "required": ["category", "issue", "suggestion", "priority"],
            },
        },
        "ats_tips": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Practical ATS/formatting tips.",
        },
    },
    "required": [
        "match_score",
        "summary",
        "matched_keywords",
        "missing_keywords",
        "improvement_areas",
        "ats_tips",
    ],
}


class GeminiUnavailable(Exception):
    pass


def has_gemini_key() -> bool:
    return bool(os.environ.get("GOOGLE_API_KEY"))


def _client() -> genai.Client:
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise GeminiUnavailable("GOOGLE_API_KEY is not set.")
    return genai.Client(api_key=api_key)


def analyze_with_gemini(
    resume_text: str,
    jd_text: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> AnalysisResult:
    """Analyze a resume against a JD using Gemini structured output."""
    resume_text = resume_text[:_MAX_CHARS]
    jd_text = jd_text[:_MAX_CHARS]

    prompt = (
        f"{_SYSTEM_PROMPT}\n\n"
        f"## RESUME\n{resume_text}\n\n"
        f"## JOB DESCRIPTION\n{jd_text}\n\n"
        "Return a JSON object matching the schema exactly. "
        "match_score must be an integer 0–100. "
        "Priority values must be exactly 'High', 'Medium', or 'Low'."
    )

    try:
        client = _client()
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_SCHEMA,
            ),
        )
        data = json.loads(response.text)
        result = AnalysisResult(**data)
        result.engine = "gemini"
        return result
    except GeminiUnavailable:
        raise
    except Exception as exc:
        raise GeminiUnavailable(f"Gemini call failed: {exc}") from exc


def stream_keyword_statements(
    keyword: str,
    jd_text: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> Generator[str, None, None]:
    """Stream sample resume bullet points that incorporate *keyword*.

    Yields text chunks from Gemini as they arrive so the UI can render them
    progressively with ``st.write_stream``.
    """
    prompt = f"""You are an expert resume writer helping a job seeker strengthen their resume.

The candidate's resume is missing the keyword or skill: "{keyword}"

Job description context (for relevance):
{jd_text[:3000]}

Write exactly 4 strong, specific resume bullet points that naturally incorporate "{keyword}".

Rules:
- Start every bullet with a powerful action verb (e.g. Led, Built, Reduced, Designed)
- Include concrete, quantifiable details (%, $, headcount, time saved, scale) where realistic
- Each bullet must feel authentic — not generic filler
- Format each bullet starting with "•"
- Do not add any explanation, heading, or commentary — just the 4 bullets"""

    try:
        client = _client()
        for chunk in client.models.generate_content_stream(
            model=model,
            contents=prompt,
        ):
            if chunk.text:
                yield chunk.text
    except GeminiUnavailable:
        raise
    except Exception as exc:
        raise GeminiUnavailable(f"Gemini streaming failed: {exc}") from exc
