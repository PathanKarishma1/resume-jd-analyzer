"""Tests that need NO internet and NO API key. Run:  python test_analyzer.py"""
import json
from types import SimpleNamespace

from analyzer import Analysis, AnalyzerError, analyze, verdict_for, _mentioned

RESUME = ("Python developer. Skills: Python, SQL, Pandas, Docker, Git, Streamlit. " * 6)
JD = ("We need Python, SQL, Docker, AWS and Kubernetes. Nice to have Kafka. " * 6)


def fake_reply(**override):
    data = {
        "match_score": 72,
        "verdict": "",
        "summary": "Good fit.",
        "matched_skills": ["Python", "SQL"],
        "missing_skills": [
            {"skill": "AWS", "importance": "must-have", "tip": "Do a free-tier tutorial."},
            {"skill": "Docker", "importance": "must-have", "tip": "Wrongly listed."},
        ],
        "resume_suggestions": ["Add metrics."],
        "improved_bullets": [],
    }
    data.update(override)
    return SimpleNamespace(parsed=None, text=json.dumps(data))


def check(name, condition):
    print(("PASS  " if condition else "FAIL  ") + name)
    return condition


results = []

# 1. normal answer is parsed
r = analyze(RESUME, JD, generate=lambda p: fake_reply())
results.append(check("valid JSON is parsed", isinstance(r, Analysis) and r.match_score == 72))

# 2. verdict is set by our code from the score
results.append(check("verdict comes from score", r.verdict == "Good match"))

# 3. skill the resume literally contains is removed from 'missing'
names = [g.skill for g in r.missing_skills]
results.append(check("false 'missing' skill (Docker) removed", names == ["AWS"]))
results.append(check("...and moved to matched", "Docker" in r.matched_skills))

# 4. score is clamped to 0-100
r = analyze(RESUME, JD, generate=lambda p: fake_reply(match_score=250))
results.append(check("score above 100 clamped", r.match_score == 100))
r = analyze(RESUME, JD, generate=lambda p: fake_reply(match_score=-5))
results.append(check("score below 0 clamped", r.match_score == 0))

# 5. broken JSON is retried once, then succeeds
calls = {"n": 0}
def flaky(p):
    calls["n"] += 1
    return SimpleNamespace(parsed=None, text="not json at all") if calls["n"] == 1 else fake_reply()
r = analyze(RESUME, JD, generate=flaky)
results.append(check("broken JSON retried once", calls["n"] == 2 and r.match_score == 72))

# 6. JSON wrapped in ``` fences still works
fenced = SimpleNamespace(parsed=None, text="```json\n" + fake_reply().text + "\n```")
r = analyze(RESUME, JD, generate=lambda p: fenced)
results.append(check("```json fences handled", r.match_score == 72))

# 7. always-broken JSON -> friendly error
try:
    analyze(RESUME, JD, generate=lambda p: SimpleNamespace(parsed=None, text="nope"))
    results.append(check("bad format raises AnalyzerError", False))
except AnalyzerError:
    results.append(check("bad format raises AnalyzerError", True))

# 8. too-short input is rejected before calling the AI
try:
    analyze("hi", JD, generate=lambda p: fake_reply())
    results.append(check("short resume rejected", False))
except AnalyzerError:
    results.append(check("short resume rejected", True))

# 9. API errors become friendly messages
def boom(p):
    raise RuntimeError("429 RESOURCE_EXHAUSTED")
try:
    analyze(RESUME, JD, generate=boom)
    results.append(check("rate limit -> friendly message", False))
except AnalyzerError as e:
    results.append(check("rate limit -> friendly message", "busy" in str(e)))

# 10. helpers
results.append(check("verdict bands", [verdict_for(s) for s in (90, 65, 45, 10)] ==
                     ["Strong match", "Good match", "Partial match", "Weak match"]))
results.append(check("whole-word match (C vs C++/Scala)", _mentioned("c++", "I know C++ well")
                     and not _mentioned("java", "I know javascript")))

print(f"\n{sum(results)}/{len(results)} passed")
raise SystemExit(0 if all(results) else 1)
