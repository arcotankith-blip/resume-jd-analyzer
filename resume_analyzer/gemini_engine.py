"""Gemini-backed analysis engine — calls the Generative Language REST API directly.

Uses requests instead of the google-genai SDK so the API key is passed
as a URL query parameter (?key=...), which works for all key formats
including the newer AQ. prefix keys from Google AI Studio.
"""

from __future__ import annotations

import json
import os
from typing import Any

import requests

from .models import AnalysisResult

DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"

GEMINI_MODELS = [
    "gemini-2.0-flash",
    "gemini-1.5-pro",
    "gemini-1.5-flash",
]

_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_MAX_CHARS = 60_000
_TIMEOUT = 90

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


def _post(api_key: str, model: str, payload: dict) -> dict:
    """POST to the Gemini REST endpoint, trying multiple auth methods."""
    url = f"{_BASE_URL}/{model}:generateContent"

    attempts = [
        # Method 1: standard API key as query param (AIza keys)
        dict(params={"key": api_key}),
        # Method 2: x-goog-api-key header (google-genai SDK style)
        dict(headers={"x-goog-api-key": api_key, "Content-Type": "application/json"}),
        # Method 3: Bearer token (AQ. style OAuth-like keys)
        dict(headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}),
    ]

    last_msg = ""
    for kwargs in attempts:
        resp = requests.post(url, json=payload, timeout=_TIMEOUT, **kwargs)
        if resp.ok:
            return resp.json()
        try:
            last_msg = resp.json().get("error", {}).get("message", resp.text)
        except Exception:
            last_msg = resp.text

    raise GeminiUnavailable(f"Gemini API error {resp.status_code}: {last_msg}")


def _extract_text(response: dict) -> str:
    try:
        return response["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError) as exc:
        raise GeminiUnavailable(
            f"Unexpected Gemini response shape: {response}"
        ) from exc


def analyze_with_gemini(
    resume_text: str,
    jd_text: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> AnalysisResult:
    """Analyze a resume against a JD using Gemini structured JSON output."""
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise GeminiUnavailable("GOOGLE_API_KEY is not set.")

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

    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": _SCHEMA,
        },
    }

    try:
        response = _post(api_key, model, payload)
        data = json.loads(_extract_text(response))
        result = AnalysisResult(**data)
        result.engine = "gemini"
        return result
    except GeminiUnavailable:
        raise
    except Exception as exc:
        raise GeminiUnavailable(f"Gemini call failed: {exc}") from exc


def get_keyword_statements(
    keyword: str,
    jd_text: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> str:
    """Return sample resume bullet points that incorporate *keyword*."""
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise GeminiUnavailable("GOOGLE_API_KEY is not set.")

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

    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.8},
    }

    try:
        response = _post(api_key, model, payload)
        return _extract_text(response)
    except GeminiUnavailable:
        raise
    except Exception as exc:
        raise GeminiUnavailable(f"Gemini call failed: {exc}") from exc
