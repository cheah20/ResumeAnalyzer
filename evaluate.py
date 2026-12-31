"""Test the Resume Analyzer on the sample files and print the results.

Run with:  python evaluate.py
"""

from pathlib import Path

from analyzer import analyze, extract_skills
from career import predict_careers
from chatbot import reply
from extractor import extract_text

SAMPLES = Path(__file__).parent / "samples"

RESUMES = {
    "data_analyst": "resume_data_analyst.pdf",
    "web_developer": "resume_web_developer.docx",
    "ml_engineer": "resume_ml_engineer.pdf",
    "marketing": "resume_marketing.pdf",
    "fresh_graduate": "resume_fresh_graduate.docx",
}
JOBS = ["data_analyst", "web_developer", "ml_engineer"]

# TODO: read the resumes yourselves and rank them for each job, best first,
# BEFORE looking at the system ranking. Example:
# "data_analyst": ["data_analyst", "ml_engineer", ...],
HAND_RANKING = {}

# New wordings that are NOT in chatbot.py: (message, FAQ tab that is expected).
# None means the chatbot should say it is not sure.
CHAT_TESTS = [
    ("what is this website for", "home"),
    ("how can I use this analyzer", "analyzer"),
    ("can I submit a PDF file", "analyzer"),
    ("how do you calculate my score", "about"),
    ("which NLP method did you use", "about"),
    ("what does missing skills mean", "analyzer"),
    ("any tips to improve my resume", "analyzer"),
    ("do you keep my resume", "about"),
    ("what are the weaknesses", "about"),
    ("who developed this", "about"),
    ("which career suits my resume", "about"),
    ("Tell me a joke", None),
    ("what is the weather today", None),
]


def rank_table():
    """Score every resume against every job and compare with the hand ranking."""
    texts = {name: extract_text(SAMPLES / file) for name, file in RESUMES.items()}
    for job in JOBS:
        jd = (SAMPLES / f"jd_{job}.txt").read_text(encoding="utf-8")
        results = {name: analyze(text, jd) for name, text in texts.items()}
        ranking = sorted(results, key=lambda name: results[name]["score"], reverse=True)

        print(f"\nJob: {job}")
        print(f"  {'Rank':<5}{'Resume':<16}{'Score':>6}{'Skill':>7}{'Text':>6}")
        for position, name in enumerate(ranking, 1):
            r = results[name]
            print(f"  {position:<5}{name:<16}{r['score']:>6}{r['skill_score']:>7}{r['text_score']:>6}")

        hand = HAND_RANKING.get(job)
        if hand:
            same = sum(a == b for a, b in zip(hand, ranking))
            print(f"  Same position as our hand ranking: {same} of {len(ranking)}")
        else:
            print("  (No hand ranking yet. See HAND_RANKING in evaluate.py.)")


def check(description, passed):
    """Print one test result and return True if it passed."""
    print(f"  {'PASS' if passed else 'FAIL'}  {description}")
    return passed


def basic_tests():
    """Run the test cases from the project plan."""
    jd = (SAMPLES / "jd_data_analyst.txt").read_text(encoding="utf-8")
    web_jd = (SAMPLES / "jd_web_developer.txt").read_text(encoding="utf-8")
    pdf = extract_text(SAMPLES / "resume_data_analyst.pdf")
    docx = extract_text(SAMPLES / "resume_data_analyst.docx")

    good = analyze(pdf, jd)["score"]
    unrelated = analyze(pdf, web_jd)["score"]
    other_format = analyze(docx, jd)["score"]

    print("\nBasic tests")
    return [
        check(f"Matching job scores much higher ({good} vs {unrelated})", good - unrelated >= 25),
        check(f"PDF and DOCX give a similar score ({good} vs {other_format})", abs(good - other_format) <= 3),
        check("Scanned PDF gives no text and no crash", extract_text(SAMPLES / "resume_scanned.pdf") == ""),
        check("Missing file gives no text and no crash", extract_text(None) == ""),
        check("Job with no known skill still gives a score", analyze(pdf, "We need a chef.")["skill_score"] is None),
        check("'JavaScript' is not detected as 'Java'", "Java" not in extract_skills("JavaScript only")),
        check("Career model puts the data analyst in Data Science", predict_careers(pdf)[0][0] == "Data Science"),
        check("Empty text gives no career field", predict_careers("") == []),
    ]


def chatbot_tests():
    """Ask the chatbot new wordings and check which tab it suggests."""
    print("\nChatbot tests")
    return [check(f"{message!r} -> {reply(message)[1]}", reply(message)[1] == tab) for message, tab in CHAT_TESTS]


if __name__ == "__main__":
    rank_table()
    results = basic_tests() + chatbot_tests()
    print(f"\nPassed {sum(results)} of {len(results)} tests.")
