"""The NLP part of the Resume Analyzer.

Pipeline:
    1. Find skills in the raw text with the skill dictionary (skills.py).
    2. Preprocess both texts: lowercase, remove emails and links, tokenize,
       remove stopwords, lemmatize.
    3. Compare the two texts with TF-IDF and cosine similarity.
    4. Score = 70% skill match + 30% text similarity.
"""

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from skills import SKILLS

# Weights of the final score. These are our own design choice, not trained.
SKILL_WEIGHT = 0.7
TEXT_WEIGHT = 0.3

# A required skill counts twice as much as a nice-to-have skill.
REQUIRED_POINTS = 2
NICE_POINTS = 1

# Words that mark a skill as optional, or that start a required section again.
NICE_MARKERS = re.compile(
    r"nice[\s-]to[\s-]have|good[\s-]to[\s-]have|preferred|bonus|\ba plus\b|advantage|optional",
    re.IGNORECASE,
)
REQUIRED_MARKERS = re.compile(
    r"require|must[\s-]have|responsibilit|qualification|what you|job description",
    re.IGNORECASE,
)


def _load_nltk_data():
    """Download the NLTK data on the first run (needs internet once)."""
    resources = {
        "punkt_tab": "tokenizers/punkt_tab",
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
    }
    for name, location in resources.items():
        for candidate in (location, location + ".zip"):
            try:
                nltk.data.find(candidate)
                break
            except LookupError:
                continue
        else:
            if not nltk.download(name, quiet=True):
                raise RuntimeError(
                    f"Could not download the NLTK data '{name}'. "
                    "Connect to the internet and run the program again."
                )


_load_nltk_data()
STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def preprocess(text):
    """Clean a text for TF-IDF and return it as one string of words."""
    text = text.lower()
    text = re.sub(r"\S+@\S+", " ", text)  # emails
    text = re.sub(r"(https?://|www\.)\S+", " ", text)  # links
    text = re.sub(r"[/|\-_]", " ", text)  # "python/java" -> two words
    tokens = word_tokenize(text)
    words = [t for t in tokens if t.isalpha() and t not in STOPWORDS]
    return " ".join(LEMMATIZER.lemmatize(w) for w in words)


def _skill_pattern(skill, aliases):
    """Build one regular expression that finds any spelling of a skill.

    The checks before and after stop partial matches, so "java" is not found
    inside "javascript" and "sql" is not found inside "mysql".
    """
    options = []
    for alias in sorted(aliases, key=len, reverse=True):
        words = [re.escape(word) for word in alias.split()]
        options.append(r"[\s\-]+".join(words))
    pattern = r"(?<![\w+#])(?:" + "|".join(options) + r")(?![\w+#])"
    if skill == "Excel":
        pattern += r"(?!\s+(?:at|in)\b)"  # "excel at teamwork" is not Excel
    return re.compile(pattern, re.IGNORECASE)


SKILL_PATTERNS = {skill: _skill_pattern(skill, aliases) for skill, aliases in SKILLS.items()}


def extract_skills(text):
    """Find known skills in a raw text.

    Returns a dict: skill name -> the first line where it was found.
    """
    found = {}
    for line in text.splitlines():
        for skill, pattern in SKILL_PATTERNS.items():
            if skill not in found and pattern.search(line):
                found[skill] = line.strip()
    return found


def split_job_skills(jd):
    """Split the skills of a job description into (required, nice_to_have) sets.

    A short heading such as "Nice to have:" changes the section for the lines
    below it. A marker inside a sentence ("Docker is a plus") only changes that
    one line. A skill found in both groups counts as required.
    """
    required, nice = set(), set()
    in_nice_section = False
    for line in jd.splitlines():
        skills = set(extract_skills(line))
        is_heading = not skills and (line.strip().endswith(":") or len(line.split()) <= 5)
        if is_heading:
            if NICE_MARKERS.search(line):
                in_nice_section = True
            elif REQUIRED_MARKERS.search(line):
                in_nice_section = False
            continue
        if in_nice_section or NICE_MARKERS.search(line):
            nice |= skills
        else:
            required |= skills
    return required, nice - required


def similarity(text_a, text_b):
    """Return the TF-IDF cosine similarity of two texts, from 0.0 to 1.0."""
    documents = [preprocess(text_a), preprocess(text_b)]
    if not all(documents):
        return 0.0
    try:
        matrix = TfidfVectorizer().fit_transform(documents)
    except ValueError:  # no usable words, for example only single letters
        return 0.0
    return min(float(cosine_similarity(matrix[0], matrix[1])[0][0]), 1.0)


def score_label(score):
    """Turn a score into a short description."""
    if score >= 70:
        return "Strong match"
    if score >= 45:
        return "Partial match"
    return "Weak match"


def check_resume(text):
    """Run simple checks on the resume and return a list of tips."""
    tips = []
    if not re.search(r"[\w.+-]+@[\w-]+\.\w+", text):
        tips.append("Add an email address.")
    if not re.search(r"\+?\d[\d\s\-()]{7,}\d", text):
        tips.append("Add a phone number.")
    sections = {
        "Education": r"education|academic",
        "Experience or Projects": r"experience|employment|internship|project",
        "Skills": r"skill|competenc",
    }
    for name, pattern in sections.items():
        if not re.search(pattern, text, re.IGNORECASE):
            tips.append(f"Add a section for {name}.")
    word_count = len(text.split())
    if word_count < 100:
        tips.append(f"The resume is very short ({word_count} words). Add more detail.")
    elif word_count > 900:
        tips.append(f"The resume is long ({word_count} words). Try to keep it to two pages.")
    if not re.search(r"\d+\s?%|\b\d+\+?\s+(users|customers|clients|records|projects|members)", text, re.IGNORECASE):
        tips.append("Show results with numbers, for example 'reduced report time by 30%'.")
    return tips


def _suggestions(missing_required, missing_nice, text_score, has_job_skills):
    """Write short advice based on what is missing."""
    tips = []
    if not has_job_skills:
        tips.append(
            "No skill from our list was found in the job description, "
            "so the score only uses text similarity."
        )
    if missing_required:
        tips.append(
            "Required skills not found in your resume: "
            + ", ".join(missing_required)
            + ". Add them only if you really have them."
        )
    if missing_nice:
        tips.append("Nice-to-have skills you could add or learn: " + ", ".join(missing_nice) + ".")
    if text_score < 30:
        tips.append("Describe your experience using words from the job description.")
    if has_job_skills and not missing_required and not missing_nice:
        tips.append("All listed skills were found. Support each one with a project or result.")
    return tips


def analyze(resume, jd):
    """Compare a resume with a job description.

    Args:
        resume: plain text of the resume.
        jd: plain text of the job description.

    Returns:
        A dict. The main keys are "score" (0-100), "matched", "missing" and
        "extra" (lists of skills). The other keys give detail for the website.

    Raises:
        ValueError: if one of the texts is empty.
    """
    if not resume or not resume.strip():
        raise ValueError("The resume text is empty.")
    if not jd or not jd.strip():
        raise ValueError("The job description is empty.")

    resume_skills = extract_skills(resume)
    required, nice = split_job_skills(jd)
    job_skills = required | nice

    matched = sorted(job_skills & set(resume_skills))
    missing = sorted(job_skills - set(resume_skills))
    extra = sorted(set(resume_skills) - job_skills)

    text_score = similarity(resume, jd) * 100
    skill_score = None
    if job_skills:
        points = {skill: REQUIRED_POINTS for skill in required}
        points.update({skill: NICE_POINTS for skill in nice})
        skill_score = 100 * sum(points[s] for s in matched) / sum(points.values())
        score = SKILL_WEIGHT * skill_score + TEXT_WEIGHT * text_score
    else:
        score = text_score

    score = round(score)
    missing_required = [s for s in missing if s in required]
    missing_nice = [s for s in missing if s in nice]
    return {
        "score": score,
        "matched": matched,
        "missing": missing,
        "extra": extra,
        "label": score_label(score),
        "skill_score": None if skill_score is None else round(skill_score),
        "text_score": round(text_score),
        "required": sorted(required),
        "nice": sorted(nice),
        "evidence": resume_skills,
        "suggestions": _suggestions(missing_required, missing_nice, text_score, bool(job_skills)),
        "checks": check_resume(resume),
    }
