import io
from pathlib import Path

import streamlit as st
from pypdf import PdfReader

from analyzer import AnalyzerError, analyze

SAMPLES = Path(__file__).parent / "samples"

st.set_page_config(page_title="Resume vs Job Description Analyzer", page_icon="📄", layout="wide")
st.title("📄 Resume vs Job Description Analyzer")
st.caption("Paste a resume and a job description. Get a match score, missing skills and suggestions.")


def read_pdf(uploaded) -> str:
    reader = PdfReader(io.BytesIO(uploaded.getvalue()))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def load_sample():
    st.session_state["resume"] = (SAMPLES / "resume_aarav.txt").read_text(encoding="utf-8")
    st.session_state["jd"] = (SAMPLES / "jd_python_ml_intern.txt").read_text(encoding="utf-8")


with st.sidebar:
    st.header("How it works")
    st.write(
        "1. Your texts are sent to Gemini with strict rules.\n"
        "2. Gemini must reply in a fixed JSON format.\n"
        "3. The app validates the JSON and double-checks the skills it lists as missing."
    )
    st.button("Try with sample data", on_click=load_sample)
    st.caption("Do not paste private data you are not comfortable sending to an AI service.")

left, right = st.columns(2)
with left:
    st.subheader("Resume")
    pdf = st.file_uploader("Upload a PDF resume (optional)", type="pdf")
    if pdf is not None and st.session_state.get("_pdf_name") != pdf.name:
        st.session_state["resume"] = read_pdf(pdf)
        st.session_state["_pdf_name"] = pdf.name
    resume = st.text_area("Or paste the resume text", key="resume", height=380)
with right:
    st.subheader("Job description")
    jd = st.text_area("Paste the job description", key="jd", height=380)

if st.button("Analyze", type="primary"):
    try:
        with st.spinner("Analyzing..."):
            result = analyze(resume, jd)
        st.session_state["result"] = result
    except AnalyzerError as exc:
        st.session_state.pop("result", None)
        st.error(str(exc))

result = st.session_state.get("result")
if result:
    st.divider()
    c1, c2 = st.columns([1, 3])
    c1.metric("Match score", f"{result.match_score}/100")
    c1.write(f"**{result.verdict}**")
    c2.progress(result.match_score / 100)
    c2.write(result.summary)

    a, b = st.columns(2)
    with a:
        st.subheader("✅ Skills you already show")
        st.write(", ".join(result.matched_skills) or "None found")
    with b:
        st.subheader("❌ Missing skills")
        if result.missing_skills:
            for gap in result.missing_skills:
                st.markdown(f"**{gap.skill}** ({gap.importance})  \n{gap.tip}")
        else:
            st.write("No important skills missing.")

    st.subheader("💡 Suggestions for this resume")
    for s in result.resume_suggestions:
        st.markdown(f"- {s}")

    if result.improved_bullets:
        st.subheader("✍️ Stronger bullet points")
        for item in result.improved_bullets:
            st.markdown(f"**Before:** {item.original}  \n**After:** {item.improved}")
        st.caption("Replace any [X] with your real number. Never add a fact that is not true.")

    with st.expander("Raw JSON output"):
        st.json(result.model_dump())
    st.download_button(
        "Download result as JSON",
        data=result.model_dump_json(indent=2),
        file_name="analysis.json",
        mime="application/json",
    )
