"""Engine dispatcher — picks the best available engine.

Priority when prefer_claude=True:  Claude → Gemini → Offline
Priority when prefer_gemini=True:  Gemini → Offline
No AI key set:                     Offline

The UI calls :func:`analyze` and never has to care which engine ran; the chosen
engine is recorded on the returned ``AnalysisResult.engine`` field.
"""

from __future__ import annotations

import logging

from .claude_engine import (
    DEFAULT_MODEL,
    ClaudeUnavailable,
    analyze_with_claude,
    has_api_key,
)
from .gemini_engine import (
    GeminiUnavailable,
    analyze_with_gemini,
    has_gemini_key,
)
from .models import AnalysisResult
from .offline_engine import analyze_offline

logger = logging.getLogger(__name__)


def claude_available() -> bool:
    return has_api_key()


def gemini_available() -> bool:
    return has_gemini_key()


def analyze(
    resume_text: str,
    jd_text: str,
    prefer_claude: bool = False,
    prefer_gemini: bool = False,
    model: str = DEFAULT_MODEL,
    gemini_model: str = "gemini-2.0-flash",
) -> AnalysisResult:
    """Analyze a resume against a JD using the best available engine."""
    if prefer_claude and claude_available():
        try:
            return analyze_with_claude(resume_text, jd_text, model=model)
        except ClaudeUnavailable as exc:
            logger.warning("Claude unavailable, trying next engine: %s", exc)

    if prefer_gemini and gemini_available():
        try:
            return analyze_with_gemini(resume_text, jd_text, model=gemini_model)
        except GeminiUnavailable as exc:
            logger.warning("Gemini unavailable, falling back to offline: %s", exc)

    return analyze_offline(resume_text, jd_text)
