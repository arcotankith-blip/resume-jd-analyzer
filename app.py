"""Resume ↔ Job Description Analyzer — Streamlit UI.

Run with:  streamlit run app.py
"""

from __future__ import annotations

from dotenv import load_dotenv

# Load .env before importing the engine so API keys are visible to it.
load_dotenv()

import streamlit as st

from resume_analyzer import analyze, claude_available, gemini_available
from resume_analyzer.claude_engine import DEFAULT_MODEL
from resume_analyzer.gemini_engine import DEFAULT_GEMINI_MODEL, GEMINI_MODELS, GeminiUnavailable, get_keyword_statements
from resume_analyzer.models import AnalysisResult
from resume_analyzer.parsing import ExtractionError, extract_text_from_pdf, extract_text_from_upload

CLAUDE_MODELS = ["claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5"]

st.set_page_config(page_title="Resume ↔ JD Analyzer", page_icon="📄", layout="wide")


# --------------------------------------------------------------------------- #
# Sidebar — engine status, model choice, how-to
# --------------------------------------------------------------------------- #
def render_sidebar() -> tuple[str, str, str]:
    """Return (engine_choice, claude_model, gemini_model)."""
    st.sidebar.header("⚙️ Engine")

    has_claude = claude_available()
    has_gemini = gemini_available()

    # Build engine options based on what keys are available.
    engine_options = []
    if has_claude:
        engine_options.append("🟢 Claude")
    if has_gemini:
        engine_options.append("🟣 Gemini")
    engine_options.append("⚪ Offline NLP")

    if not has_claude and not has_gemini:
        st.sidebar.info(
            "⚪ Running in offline mode.\n\n"
            "Set `ANTHROPIC_API_KEY` for Claude or `GOOGLE_API_KEY` for Gemini "
            "in your `.env` file and restart for AI-powered analysis."
        )

    engine_choice = st.sidebar.radio("Analysis engine", engine_options)

    claude_model = DEFAULT_MODEL
    gemini_model = DEFAULT_GEMINI_MODEL

    if "Claude" in engine_choice:
        claude_model = st.sidebar.selectbox(
            "Claude model",
            CLAUDE_MODELS,
            index=CLAUDE_MODELS.index(DEFAULT_MODEL) if DEFAULT_MODEL in CLAUDE_MODELS else 0,
            help="claude-opus-4-8 is most capable; sonnet/haiku are cheaper.",
        )
    elif "Gemini" in engine_choice:
        gemini_model = st.sidebar.selectbox(
            "Gemini model",
            GEMINI_MODELS,
            index=0,
            help="gemini-2.0-flash is fast and free-tier friendly.",
        )

    st.sidebar.divider()
    st.sidebar.markdown(
        "**How to use**\n"
        "1. Upload your resume (PDF).\n"
        "2. Paste *or* upload the job description.\n"
        "3. Click **Analyze**.\n\n"
        "You'll get a match score, missing keywords, and a prioritized "
        "improvement guide you can download."
    )
    return engine_choice, claude_model, gemini_model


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
    engine_labels = {"claude": "Claude", "gemini": "Gemini", "offline": "Offline NLP"}
    engine_label = engine_labels.get(result.engine, result.engine)
    st.caption(f"Analysis engine: **{engine_label}**")

    # Warn if the user picked an AI engine but it fell back to offline.
    chosen = st.session_state.get("_engine_choice", "")
    if result.engine == "offline" and ("Gemini" in chosen or "Claude" in chosen):
        st.warning(
            f"⚠️ {chosen.split()[-1]} encountered an error and the analysis fell back to "
            "Offline NLP. Check that your API key is valid and the Generative Language API "
            "is enabled in Google Cloud Console."
        )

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

    # ------------------------------------------------------------------ #
    # Keyword Coach — interactive Gemini-powered bullet point generator
    # ------------------------------------------------------------------ #
    if result.missing_keywords:
        st.divider()
        st.subheader("💡 Keyword coach")

        if not gemini_available():
            st.info(
                "Set `GOOGLE_API_KEY` in your `.env` file and restart to enable "
                "AI-generated sample resume statements."
            )
        else:
            st.caption(
                "Select a missing keyword and Gemini will write sample resume "
                "bullet points showing how to use it naturally."
            )
            col_kw, col_btn = st.columns([3, 1])
            with col_kw:
                selected_kw = st.selectbox(
                    "keyword",
                    result.missing_keywords,
                    key="_kw_selector",
                    label_visibility="collapsed",
                )
            with col_btn:
                generate = st.button(
                    "✨ Generate", type="primary", use_container_width=True, key="_kw_gen"
                )

            # Clear cached output when the user picks a different keyword.
            if st.session_state.get("_kw_last") != selected_kw:
                st.session_state.pop("_kw_output", None)
                st.session_state["_kw_last"] = selected_kw

            if generate:
                jd_text_ctx = st.session_state.get("_jd_text", "")
                gemini_mdl = st.session_state.get("_gemini_model", DEFAULT_GEMINI_MODEL)
                try:
                    with st.spinner(f"Generating sample statements for '{selected_kw}'…"):
                        output = get_keyword_statements(selected_kw, jd_text_ctx, model=gemini_mdl)
                    st.session_state["_kw_output"] = output
                    st.markdown(output)
                except GeminiUnavailable as exc:
                    st.error(f"Gemini error: {exc}")
            elif "_kw_output" in st.session_state:
                st.markdown(st.session_state["_kw_output"])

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
    engine_choice, claude_model, gemini_model = render_sidebar()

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
        resume_text = ""
        if resume_file is not None:
            try:
                resume_text = extract_text_from_pdf(resume_file)
            except ExtractionError as exc:
                st.error(f"Resume: {exc}")

        jd_text = (jd_pasted or "").strip()
        if not jd_text and jd_file is not None:
            try:
                jd_text = extract_text_from_upload(jd_file)
            except ExtractionError as exc:
                st.error(f"Job description: {exc}")

        if not resume_text:
            st.warning("Please upload a resume PDF with selectable text.")
        elif not jd_text:
            st.warning("Please paste or upload a job description.")
        else:
            with st.spinner("Analyzing…"):
                result = analyze(
                    resume_text,
                    jd_text,
                    prefer_claude="Claude" in engine_choice,
                    prefer_gemini="Gemini" in engine_choice,
                    model=claude_model,
                    gemini_model=gemini_model,
                )
            st.session_state["result"] = result
            st.session_state["_jd_text"] = jd_text
            st.session_state["_gemini_model"] = gemini_model
            st.session_state["_engine_choice"] = engine_choice
            # Clear any previous keyword coach output when a new analysis runs.
            st.session_state.pop("_kw_output", None)
            st.session_state.pop("_kw_last", None)

    if "result" in st.session_state:
        st.divider()
        render_results(st.session_state["result"])


if __name__ == "__main__":
    main()
