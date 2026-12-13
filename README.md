# 📄 Resume vs Job Description Analyzer

An LLM app that compares a resume with a job description and returns a **match score, matched skills, missing skills, suggestions and stronger bullet points** as structured JSON.

**Live demo:** https://resume-jd-analyzer-mqkenhxfzxmgaaxgiu2uy9.streamlit.app/

![App screenshot](docs/screenshot.png)

## What it does
- Paste a resume (or upload a PDF) and a job description.
- Gemini returns a fixed JSON format: score, summary, matched skills, missing skills (must-have / nice-to-have, each with a tip), resume suggestions and rewritten bullets.
- Results are shown in a clean page and can be downloaded as JSON.

## How it works
1. **Prompt engineering:** a role prompt with strict rules: use only the given texts, never invent facts or numbers, a score guide (0-100), and a rule to treat the pasted text as data, not instructions (basic prompt-injection defence).
2. **Structured output:** Gemini is forced to reply in a schema (`ModelAnswer`, a Pydantic model), so the app never has to parse free text. Temperature is 0 for stable results.
3. **Validation + retry:** the JSON is validated with Pydantic. If it is broken, the app retries once, then shows a friendly error.
4. **Guard checks in plain Python:**
   - the score is clamped to 0-100,
   - the verdict (Strong / Good / Partial / Weak match) is set by code from the score, so it can never disagree with it,
   - a skill the model calls "missing" is removed if the resume literally contains it.
5. **Friendly errors** for rate limits, wrong model name and API key problems.

## Tests
`python test_analyzer.py` runs 13 checks with a fake model (no internet, no key): JSON parsing, score clamping, retry on broken JSON, code-fence handling, short input, rate-limit message, and the false-"missing" guard.

`python run_samples.py` runs 3 sample pairs against the real model and checks the order *good fit > partial fit > bad fit*.

Sample results (run on my machine, model `gemini-3.5-flash-lite`):

| Resume vs. job | Score | Verdict |
|---|---|---|
| Python / ML intern | 88 | Strong match |
| Java backend | 35 | Weak match |
| Marketing manager | 10 | Weak match |

The same pair can move by a few points between runs (the Python / ML pair scored 85 in the app and 88 in this test), so treat the score as an estimate.

## Honest limitations
- The score comes from an LLM, so it is an **estimate, not an official ATS score**. Different wording can move it by a few points.
- It checks skills from the text only. It does not verify experience, formatting or ATS parsing.
- Only 3 sample pairs were tested, so this is a sanity check, not a benchmark.
- Resume text is sent to the Gemini API. Do not paste private data you don't want to share.

## Run it yourself
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy env.example .env      # then put your Gemini key inside .env
streamlit run app.py
```

## Tech
Python, Gemini API (`google-genai`) with structured output, Pydantic, Streamlit, pypdf.