"""Resume ↔ Job Description Analyzer — Streamlit UI.

Run with:  streamlit run app.py
"""

from __future__ import annotations

from dotenv import load_dotenv

# Load .env before importing the engine so ANTHROPIC_API_KEY is visible to it.
load_dotenv()

import streamlit as st

from resume_analyzer import analyze, claude_available
from resume_analyzer.claude_engine import DEFAULT_MODEL
from resume_analyzer.models import AnalysisResult
from resume_analyzer.parsing import ExtractionError, extract_text_from_pdf, extract_text_from_upload

CLAUDE_MODELS = ["claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5"]

st.set_page_config(page_title="Resume ↔ JD Analyzer", page_icon="📄", layout="wide")


# --------------------------------------------------------------------------- #
# Sidebar — engine status, model choice, how-to
# --------------------------------------------------------------------------- #
def render_sidebar() -> tuple[bool, str]:
    st.sidebar.header("⚙️ Engine")
    key_present = claude_available()

    if key_present:
        st.sidebar.success("🟢 Claude analysis enabled")
        model = st.sidebar.selectbox(
            "Model",
            CLAUDE_MODELS,
            index=CLAUDE_MODELS.index(DEFAULT_MODEL) if DEFAULT_MODEL in CLAUDE_MODELS else 0,
            help="claude-opus-4-8 is most capable; sonnet/haiku are cheaper.",
        )
        use_claude = st.sidebar.toggle("Use Claude (uncheck for offline)", value=True)
    else:
        st.sidebar.info(
            "⚪ Offline NLP engine\n\n"
            "Set `ANTHROPIC_API_KEY` (env or a `.env` file) and restart for the "
            "richer, Claude-powered analysis."
        )
        model = DEFAULT_MODEL
        use_claude = False

    st.sidebar.divider()
    st.sidebar.markdown(
        "**How to use**\n"
        "1. Upload your resume (PDF).\n"
        "2. Paste *or* upload the job description.\n"
        "3. Click **Analyze**.\n\n"
        "You'll get a match score, missing keywords, and a prioritized "
        "improvement guide you can download."
    )
    return use_claude, model


# --------------------------------------------------------------------------- #
# Results rendering
# --------------------------------------------------------------------------- #
def _score_color(score: int) -> str:
    if score >= 75:
        return "#1a7f37"  # green
    if score >= 50:
        return "#bf8700"  # amber
    return "#cf222e"  # red


def _chips(items: list[str], color: str) -> str:
    if not items:
        return "_None_"
    style = (
        f"display:inline-block;padding:3px 10px;margin:3px;border-radius:14px;"
        f"background:{color};color:#fff;font-size:0.85rem;"
    )
    return " ".join(f"<span style='{style}'>{st_escape(i)}</span>" for i in items)


def st_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def render_results(result: AnalysisResult) -> None:
    engine_label = "Claude" if result.engine == "claude" else "Offline NLP"
    st.caption(f"Analysis engine: **{engine_label}**")

    col_score, col_summary = st.columns([1, 2])
    with col_score:
        color = _score_color(result.match_score)
        st.markdown(
            f"<div style='text-align:center'>"
            f"<div style='font-size:3.5rem;font-weight:700;color:{color}'>"
            f"{result.match_score}<span style='font-size:1.5rem'>/100</span></div>"
            f"<div style='color:#666'>Match score</div></div>",
            unsafe_allow_html=True,
        )
        st.progress(result.match_score / 100)
    with col_summary:
        st.subheader("Summary")
        st.write(result.summary)

    st.divider()

    col_match, col_miss = st.columns(2)
    with col_match:
        st.markdown("#### ✅ Matched keywords")
        st.markdown(_chips(result.matched_keywords, "#1a7f37"), unsafe_allow_html=True)
    with col_miss:
        st.markdown("#### ❌ Missing keywords")
        st.markdown(_chips(result.missing_keywords, "#cf222e"), unsafe_allow_html=True)

    st.divider()

    st.subheader("📝 Improvement guide")
    if result.improvement_areas:
        badge = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}
        for area in result.sorted_improvements():
            icon = badge.get(area.priority, "•")
            with st.expander(f"{icon} [{area.priority}] {area.category}", expanded=area.priority == "High"):
                st.markdown(f"**Issue:** {area.issue}")
                st.markdown(f"**Suggestion:** {area.suggestion}")
    else:
        st.write("No specific improvements identified.")

    if result.ats_tips:
        st.subheader("📌 ATS tips")
        for tip in result.ats_tips:
            st.markdown(f"- {tip}")

    st.divider()
    st.download_button(
        "⬇️ Download report (Markdown)",
        data=result.to_markdown(),
        file_name="resume_jd_analysis.md",
        mime="text/markdown",
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    use_claude, model = render_sidebar()

    st.title("📄 Resume ↔ Job Description Analyzer")
    st.write(
        "Compare a resume against a job description to see how well they match, "
        "which keywords are missing, and how to improve."
    )

    col_resume, col_jd = st.columns(2)

    with col_resume:
        st.subheader("1. Resume")
        resume_file = st.file_uploader("Upload resume (PDF)", type=["pdf"], key="resume")

    with col_jd:
        st.subheader("2. Job description")
        tab_paste, tab_upload = st.tabs(["📋 Paste JD", "📎 Upload JD"])
        with tab_paste:
            jd_pasted = st.text_area(
                "Paste the job description text",
                height=220,
                key="jd_text",
                placeholder="Paste the full job description here…",
            )
        with tab_upload:
            jd_file = st.file_uploader(
                "Upload job description (PDF / TXT / MD)",
                type=["pdf", "txt", "md"],
                key="jd_file",
            )

    analyze_clicked = st.button("🔍 Analyze", type="primary", use_container_width=True)

    if analyze_clicked:
        # Resolve resume text.
        resume_text = ""
        if resume_file is not None:
            try:
                resume_text = extract_text_from_pdf(resume_file)
            except ExtractionError as exc:
                st.error(f"Resume: {exc}")

        # Resolve JD text — pasted text takes priority, else the uploaded file.
        jd_text = (jd_pasted or "").strip()
        if not jd_text and jd_file is not None:
            try:
                jd_text = extract_text_from_upload(jd_file)
            except ExtractionError as exc:
                st.error(f"Job description: {exc}")

        # Validate.
        if not resume_text:
            st.warning("Please upload a resume PDF with selectable text.")
        elif not jd_text:
            st.warning("Please paste or upload a job description.")
        else:
            with st.spinner("Analyzing…"):
                result = analyze(
                    resume_text, jd_text, prefer_claude=use_claude, model=model
                )
            st.session_state["result"] = result

    if "result" in st.session_state:
        st.divider()
        render_results(st.session_state["result"])


if __name__ == "__main__":
    main()
