"""Claude-powered analysis engine.

Uses the official Anthropic SDK with structured outputs so the model's response
is validated against the shared ``AnalysisResult`` schema. Requires
``ANTHROPIC_API_KEY`` in the environment.
"""

from __future__ import annotations

import anthropic

from .models import AnalysisResult

# Default to the most capable model. Swap to "claude-sonnet-4-6" to cut cost.
DEFAULT_MODEL = "claude-opus-4-8"

# Cap input so an enormous paste can't blow past the context window / budget.
_MAX_CHARS = 60_000

_SYSTEM_PROMPT = (
    "You are an expert technical recruiter and applicant-tracking-system (ATS) "
    "analyst. You compare a candidate's resume against a specific job description "
    "and produce a precise, honest, and actionable assessment. Base every "
    "judgement only on the two texts provided — do not invent experience the "
    "candidate has not stated. Be specific and constructive."
)

_USER_TEMPLATE = """Compare the RESUME against the JOB DESCRIPTION and produce a structured analysis.

Guidance:
- match_score: an honest 0–100 fit score.
- matched_keywords / missing_keywords: the concrete skills, tools, and "
  qualifications from the job description, split by whether the resume evidences them.
- improvement_areas: prioritized, concrete edits the candidate should make
  (category, issue, suggestion, priority of High/Medium/Low).
- ats_tips: general formatting/keyword tips to pass ATS screening.

=== JOB DESCRIPTION ===
{jd}

=== RESUME ===
{resume}
"""


class ClaudeUnavailable(Exception):
    """Raised when the Claude engine can't run (no key, API error, parse failure)."""


def has_api_key() -> bool:
    import os

    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())


def analyze_with_claude(
    resume_text: str,
    jd_text: str,
    model: str = DEFAULT_MODEL,
) -> AnalysisResult:
    """Run the comparison via Claude. Raises ClaudeUnavailable on any failure."""
    if not has_api_key():
        raise ClaudeUnavailable("ANTHROPIC_API_KEY is not set.")

    resume_text = (resume_text or "")[:_MAX_CHARS]
    jd_text = (jd_text or "")[:_MAX_CHARS]

    try:
        client = anthropic.Anthropic()
        response = client.messages.parse(
            model=model,
            max_tokens=16000,
            system=_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": _USER_TEMPLATE.format(jd=jd_text, resume=resume_text),
                }
            ],
            output_format=AnalysisResult,
        )
    except anthropic.APIError as exc:
        raise ClaudeUnavailable(f"Claude API error: {exc}") from exc
    except Exception as exc:  # network, schema, SDK-version issues
        raise ClaudeUnavailable(f"Claude analysis failed: {exc}") from exc

    result = response.parsed_output
    if result is None:
        raise ClaudeUnavailable("Claude returned a response that did not match the schema.")

    # Stamp the engine and clamp the score defensively.
    result.engine = "claude"
    result.match_score = max(0, min(100, int(result.match_score)))
    return result
