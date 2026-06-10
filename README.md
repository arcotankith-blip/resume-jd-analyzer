# 📄 Resume ↔ Job Description Analyzer

A Streamlit app that compares a candidate's **resume (PDF)** against a **job
description** and produces an actionable report:

- An overall **match score** (0–100)
- **Matched** and **missing** keywords
- A prioritized **improvement guide**
- **ATS** (applicant-tracking-system) tips
- A downloadable Markdown report

The job description can be **pasted** or **uploaded** (PDF / TXT / MD).

## Hybrid analysis engine

| Condition | Engine used | Quality |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` is set | **Claude** (structured output) | Richest, most specific |
| No key | **Offline NLP** (TF-IDF + keyword diff) | Works fully offline |

If a Claude call fails for any reason, the app silently falls back to the
offline engine, so it always returns a result.

## Setup

```bash
pip install -r requirements.txt
```

(Optional) enable the Claude engine:

```bash
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY=sk-ant-...
```

## Run

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (default http://localhost:8501).

## How to use

1. Upload your resume as a **text-based PDF** (scanned/image PDFs aren't OCR'd).
2. **Paste** the job description, or switch to the **Upload JD** tab.
3. Click **Analyze**.
4. Review the score, keywords, and improvement guide — and download the report.

## Project layout

```
app.py                       # Streamlit UI
resume_analyzer/
  models.py                  # AnalysisResult schema (shared by both engines)
  parsing.py                 # PDF / text extraction
  engine.py                  # dispatcher: Claude → offline fallback
  claude_engine.py           # Claude-backed analysis (structured output)
  offline_engine.py          # TF-IDF + keyword-diff fallback
```

## Notes

- Scanned image-only PDFs have no embedded text and are rejected with a clear
  message (OCR is out of scope).
- To reduce cost, pick `claude-sonnet-4-6` or `claude-haiku-4-5` in the sidebar
  model selector.
- DOCX resumes and resume-paste are not included but are straightforward to add.
