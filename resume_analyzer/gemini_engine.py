"""Gemini-backed analysis engine.

Uses Google's Generative AI SDK with JSON-mode structured output so the
response is guaranteed to parse into AnalysisResult.
"""

from __future__ import annotations

import json
import os
from typing import Any

import google.generativeai as genai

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


def analyze_with_gemini(
    resume_text: str,
    jd_text: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> AnalysisResult:
    """Analyze a resume against a JD using Gemini structured output."""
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

    try:
        genai.configure(api_key=api_key)
        client = genai.GenerativeModel(
            model_name=model,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                response_schema=_SCHEMA,
            ),
        )
        response = client.generate_content(prompt)
        data = json.loads(response.text)
        result = AnalysisResult(**data)
        result.engine = "gemini"
        return result
    except Exception as exc:
        raise GeminiUnavailable(f"Gemini call failed: {exc}") from exc
