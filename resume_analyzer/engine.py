"""Engine dispatcher — picks Claude when available, else the offline engine.

The UI calls :func:`analyze` and never has to know which path ran; the chosen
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
from .models import AnalysisResult
from .offline_engine import analyze_offline

logger = logging.getLogger(__name__)


def claude_available() -> bool:
    """True if an API key is present (Claude path can be attempted)."""
    return has_api_key()


def analyze(
    resume_text: str,
    jd_text: str,
    prefer_claude: bool = True,
    model: str = DEFAULT_MODEL,
) -> AnalysisResult:
    """Analyze a resume against a JD, falling back to offline NLP on any failure."""
    if prefer_claude and claude_available():
        try:
            return analyze_with_claude(resume_text, jd_text, model=model)
        except ClaudeUnavailable as exc:
            logger.warning("Claude engine unavailable, falling back to offline: %s", exc)

    return analyze_offline(resume_text, jd_text)
