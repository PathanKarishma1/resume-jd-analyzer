"""Run the analyzer on 3 sample pairs and check the scores make sense.

Usage:  python run_samples.py
Needs a real GEMINI_API_KEY in .env
"""
from pathlib import Path

from analyzer import analyze

S = Path(__file__).parent / "samples"
resume = (S / "resume_aarav.txt").read_text(encoding="utf-8")

cases = [
    ("Python/ML intern (good fit)", "jd_python_ml_intern.txt"),
    ("Java backend (partial fit)", "jd_java_backend.txt"),
    ("Marketing manager (bad fit)", "jd_marketing_manager.txt"),
]

scores = []
for name, file in cases:
    r = analyze(resume, (S / file).read_text(encoding="utf-8"))
    scores.append(r.match_score)
    print(f"{name:32} score={r.match_score:3}  {r.verdict:14} missing={len(r.missing_skills)}")

ok = scores[0] > scores[1] > scores[2]
print("\nOrder good > partial > bad:", "PASS" if ok else "FAIL")
