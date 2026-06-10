"""Shared result schema returned by both analysis engines.

Keeping a single schema means the Streamlit UI never has to care which engine
produced the result.
"""

from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field

Priority = Literal["High", "Medium", "Low"]


class ImprovementArea(BaseModel):
    """A single, actionable suggestion for improving the resume vs. the JD."""

    category: str = Field(description="e.g. 'Skills', 'Experience', 'Formatting/ATS', 'Summary'")
    issue: str = Field(description="What is currently missing or weak.")
    suggestion: str = Field(description="Concrete action the candidate should take.")
    priority: Priority = Field(description="High, Medium, or Low impact on match.")


class AnalysisResult(BaseModel):
    """Full comparison report of a resume against a job description."""

    match_score: int = Field(ge=0, le=100, description="Overall fit, 0–100.")
    summary: str = Field(description="2–4 sentence overview of the fit.")
    matched_keywords: List[str] = Field(
        default_factory=list,
        description="Important JD keywords/skills already present in the resume.",
    )
    missing_keywords: List[str] = Field(
        default_factory=list,
        description="Important JD keywords/skills absent from the resume.",
    )
    improvement_areas: List[ImprovementArea] = Field(default_factory=list)
    ats_tips: List[str] = Field(
        default_factory=list,
        description="General applicant-tracking-system / formatting tips.",
    )
    engine: str = Field(default="offline", description="'claude' or 'offline'.")

    _PRIORITY_RANK = {"High": 0, "Medium": 1, "Low": 2}

    def sorted_improvements(self) -> List[ImprovementArea]:
        """Improvement areas ordered High → Medium → Low."""
        return sorted(
            self.improvement_areas,
            key=lambda a: self._PRIORITY_RANK.get(a.priority, 99),
        )

    def to_markdown(self) -> str:
        """Render the report as a Markdown document for export/download."""
        lines: List[str] = []
        lines.append("# Resume vs. Job Description — Analysis Report")
        lines.append("")
        lines.append(f"**Overall match score:** {self.match_score}/100")
        lines.append(f"**Engine:** {self.engine}")
        lines.append("")
        lines.append("## Summary")
        lines.append(self.summary or "_No summary._")
        lines.append("")
        lines.append("## Matched keywords")
        lines.append(", ".join(self.matched_keywords) if self.matched_keywords else "_None._")
        lines.append("")
        lines.append("## Missing keywords")
        lines.append(", ".join(self.missing_keywords) if self.missing_keywords else "_None._")
        lines.append("")
        lines.append("## Improvement guide")
        if self.improvement_areas:
            for area in self.sorted_improvements():
                lines.append(f"### [{area.priority}] {area.category}")
                lines.append(f"- **Issue:** {area.issue}")
                lines.append(f"- **Suggestion:** {area.suggestion}")
                lines.append("")
        else:
            lines.append("_No specific improvements identified._")
            lines.append("")
        lines.append("## ATS tips")
        if self.ats_tips:
            for tip in self.ats_tips:
                lines.append(f"- {tip}")
        else:
            lines.append("_None._")
        lines.append("")
        return "\n".join(lines)
