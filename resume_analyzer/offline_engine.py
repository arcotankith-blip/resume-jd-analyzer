"""Offline analysis engine — no API key required.

Uses TF-IDF cosine similarity for the overall match score and TF-IDF-weighted
keyword extraction from the JD to compute matched/missing keywords. Improvement
areas are derived with simple rules from those gaps.
"""

from __future__ import annotations

import re
from typing import List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import AnalysisResult, ImprovementArea

# A few resume/JD-specific noise terms on top of sklearn's English stop words.
_EXTRA_STOP = {
    "experience", "experiences", "work", "working", "ability", "skills", "skill",
    "team", "teams", "role", "roles", "job", "responsibilities", "responsibility",
    "looking", "candidate", "candidates", "year", "years", "strong", "good",
    "knowledge", "including", "etc", "using", "use", "used", "preferred", "plus",
    "required", "requirements", "must", "ideal", "company", "join", "new",
}
_STOP_WORDS = set(ENGLISH_STOP_WORDS) | _EXTRA_STOP

_TOP_KEYWORDS = 40

_ATS_TIPS = [
    "Use a single-column, text-based layout — avoid tables, text boxes, and "
    "graphics that ATS parsers often drop.",
    "Mirror the exact wording of key skills from the job description (e.g. "
    "'Python' and 'PostgreSQL' rather than vague paraphrases).",
    "Include a clearly labelled 'Skills' section so keyword scanners find your "
    "technologies quickly.",
    "Quantify achievements with numbers (%, $, time saved) to stand out to both "
    "the parser and the recruiter.",
    "Save and submit as a text-based PDF (not a scanned image) unless the "
    "posting asks for .docx.",
]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _present_in(keyword: str, resume_lower: str) -> bool:
    """Word-boundary, case-insensitive containment check."""
    return re.search(r"\b" + re.escape(keyword.lower()) + r"\b", resume_lower) is not None


def _top_jd_keywords(jd_text: str) -> List[tuple[str, float]]:
    """Rank salient JD terms by TF-IDF weight; return ``(term, weight)`` pairs.

    Unigrams only — without a curated skills dictionary, bigrams from running
    prose ('hiring senior', 'designing scalable') add more noise than signal,
    which is the wrong trade-off for a fallback engine.
    """
    try:
        vec = TfidfVectorizer(
            ngram_range=(1, 1),
            stop_words=list(_STOP_WORDS),
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9+#.\-]{2,}\b",
            max_features=400,
        )
        matrix = vec.fit_transform([jd_text])
    except ValueError:
        # Empty vocabulary (e.g. JD was all stop words / punctuation).
        return []

    weights = matrix.toarray()[0]
    terms = vec.get_feature_names_out()
    ranked = sorted(zip(terms, weights), key=lambda t: t[1], reverse=True)

    keywords: List[tuple[str, float]] = []
    for term, weight in ranked:
        if weight <= 0:
            break
        keywords.append((term.strip(), float(weight)))
        if len(keywords) >= _TOP_KEYWORDS:
            break
    return keywords


def _cosine_score(resume_text: str, jd_text: str) -> float:
    try:
        vec = TfidfVectorizer(stop_words=list(_STOP_WORDS))
        matrix = vec.fit_transform([resume_text, jd_text])
    except ValueError:
        return 0.0
    return float(cosine_similarity(matrix[0], matrix[1])[0][0])


def _build_improvements(
    score: int, missing: List[str], matched: List[str]
) -> List[ImprovementArea]:
    areas: List[ImprovementArea] = []

    if missing:
        top_missing = ", ".join(missing[:8])
        areas.append(
            ImprovementArea(
                category="Skills & Keywords",
                issue=f"{len(missing)} important keyword(s) from the job description "
                f"are not in your resume (e.g. {top_missing}).",
                suggestion="Where you genuinely have this experience, add these exact "
                "terms to your Skills section and weave them into bullet points.",
                priority="High" if len(missing) >= 5 else "Medium",
            )
        )

    if score < 50:
        areas.append(
            ImprovementArea(
                category="Overall Alignment",
                issue="The resume's overall similarity to the job description is low.",
                suggestion="Rewrite your professional summary and top bullets to "
                "directly target this role's core responsibilities and tech stack.",
                priority="High",
            )
        )
    elif score < 75:
        areas.append(
            ImprovementArea(
                category="Overall Alignment",
                issue="The resume is a moderate match but could be tightened.",
                suggestion="Reorder bullets so the most JD-relevant achievements appear "
                "first, and trim unrelated content.",
                priority="Medium",
            )
        )

    areas.append(
        ImprovementArea(
            category="Impact & Metrics",
            issue="Recruiters and ATS scoring favour quantified, outcome-focused bullets.",
            suggestion="Add numbers to your achievements (%, $, volume, time saved) and "
            "lead each bullet with a strong action verb.",
            priority="Medium",
        )
    )

    return areas


def analyze_offline(resume_text: str, jd_text: str) -> AnalysisResult:
    """Compare resume vs. JD using local NLP only (no network/API)."""
    resume_text = _normalize(resume_text)
    jd_text = _normalize(jd_text)
    resume_lower = resume_text.lower()

    weighted_keywords = _top_jd_keywords(jd_text)
    jd_keywords = [term for term, _ in weighted_keywords]

    matched = [k for k in jd_keywords if _present_in(k, resume_lower)]
    missing = [k for k in jd_keywords if not _present_in(k, resume_lower)]

    # Score blends TF-IDF cosine similarity with TF-IDF-weighted keyword
    # coverage. Coverage (how many of the *important* JD terms the resume hits)
    # is the more intuitive signal for resume matching, so it's weighted higher.
    total_weight = sum(w for _, w in weighted_keywords)
    matched_weight = sum(
        w for term, w in weighted_keywords if _present_in(term, resume_lower)
    )
    coverage = (matched_weight / total_weight) if total_weight else 0.0
    cosine = _cosine_score(resume_text, jd_text)
    score = max(0, min(100, round(100 * (0.65 * coverage + 0.35 * cosine))))

    if score >= 75:
        verdict = "a strong match"
    elif score >= 50:
        verdict = "a moderate match"
    else:
        verdict = "a weak match"
    summary = (
        f"Based on keyword and text-similarity analysis, this resume is {verdict} "
        f"for the role ({score}/100). It already covers {len(matched)} of the "
        f"{len(jd_keywords)} key terms detected in the job description; addressing "
        f"the {len(missing)} missing term(s) and the suggestions below should improve fit."
    )

    return AnalysisResult(
        match_score=score,
        summary=summary,
        matched_keywords=matched,
        missing_keywords=missing,
        improvement_areas=_build_improvements(score, missing, matched),
        ats_tips=_ATS_TIPS,
        engine="offline",
    )
