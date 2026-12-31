"""A retrieval chatbot that answers questions about this website.

How it works:
    1. Every FAQ has several example wordings.
    2. The user's message and the wordings are turned into TF-IDF vectors.
    3. The FAQ with the closest wording (cosine similarity) is chosen.
    4. If nothing is close enough, the chatbot says it is not sure.
"""

import re

from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from analyzer import LEMMATIZER  # importing analyzer also loads the NLTK data

# Below this similarity the chatbot does not answer.
THRESHOLD = 0.35

# Small words that carry no meaning for matching. Question words such as
# "how" and "who" are kept, because they change what is being asked.
FILLER = {
    "a", "an", "the", "is", "are", "am", "be", "do", "does", "did", "i", "me",
    "my", "we", "you", "your", "it", "its", "this", "that", "to", "of", "in",
    "on", "for", "and", "or", "can", "could", "would", "will", "please",
    "tell", "about", "with", "there",
}
QUESTION_WORDS = {"what", "how", "who", "why", "which", "when", "where"}

UNSURE = (
    "Sorry, I am not sure about that. You can ask me how to use the analyzer, "
    "which files are accepted, how the score is calculated, or who made this project."
)

FAQS = [
    {
        "question": "What does this website do?",
        "variants": [
            "what is resume analyzer", "what does this website do", "what is this project",
            "purpose of this system", "what can this app do", "introduce this portal",
        ],
        "answer": (
            "Resume Analyzer compares your resume with a job description. It gives a match "
            "score, shows matched, missing and extra skills, and suggests improvements."
        ),
        "tab": "home",
    },
    {
        "question": "How do I use it?",
        "variants": [
            "how to use", "how do i analyze my resume", "how to start", "where do i upload my resume",
            "i want to check my cv", "steps to use the analyzer", "upload resume",
        ],
        "answer": (
            "Open the Analyzer tab, upload your resume, paste the job description, "
            "then click Analyze."
        ),
        "tab": "analyzer",
    },
    {
        "question": "Which file types are accepted?",
        "variants": [
            "which file types are accepted", "what format can i upload", "can i upload pdf",
            "do you support word docx", "supported files", "can i upload an image or scanned resume",
        ],
        "answer": (
            "PDF and DOCX files are accepted. Scanned resumes (pictures) cannot be read, "
            "and old .doc files must be saved as .docx first."
        ),
        "tab": "analyzer",
    },
    {
        "question": "How is the score calculated?",
        "variants": [
            "how is the score calculated", "how do you compute the match score",
            "what does the score mean", "scoring formula", "why is my score low", "how you give marks",
        ],
        "answer": (
            "Score = 70% skill match + 30% text similarity. Required skills count twice as much "
            "as nice-to-have skills. Text similarity uses TF-IDF and cosine similarity. "
            "The 70/30 weights are our design choice."
        ),
        "tab": "about",
    },
    {
        "question": "Which NLP techniques are used?",
        "variants": [
            "which nlp techniques are used", "what algorithm do you use", "what is tf idf",
            "what is cosine similarity", "do you use machine learning model",
            "how does the system work", "text preprocessing method",
        ],
        "answer": (
            "Skill matching with a skill dictionary and synonyms, tokenization, stopword removal, "
            "lemmatization, TF-IDF and cosine similarity. A linear SVM model predicts the career field."
        ),
        "tab": "about",
    },
    {
        "question": "What are matched, missing and extra skills?",
        "variants": [
            "what are matched skills", "what are missing skills", "what are extra skills",
            "meaning of the skill table", "where can i see my missing skills",
            "which skills do i lack",
        ],
        "answer": (
            "Matched: asked by the job and found in your resume. Missing: asked by the job but "
            "not found. Extra: in your resume but not asked by this job."
        ),
        "tab": "analyzer",
    },
    {
        "question": "How can I improve my score?",
        "variants": [
            "how to improve my score", "how to get a higher score", "make my resume better",
            "give me tips for my resume", "suggestions to improve", "how to increase match",
        ],
        "answer": (
            "Read the suggestions under your result. Add missing skills only if you really have "
            "them, use words from the job description, and show results with numbers."
        ),
        "tab": "analyzer",
    },
    {
        "question": "Is my resume saved?",
        "variants": [
            "is my resume saved", "do you store my data", "is it safe to upload", "privacy",
            "who can see my resume", "will you keep my file",
        ],
        "answer": (
            "There is no database and your resume is not sent to any outside service. The web server "
            "keeps a temporary copy of the upload, which is deleted automatically."
        ),
        "tab": "about",
    },
    {
        "question": "What are the limitations?",
        "variants": [
            "what are the limitations", "weakness of the system", "how accurate is it",
            "can the result be wrong", "can it read malay or chinese resume", "what can it not do",
        ],
        "answer": (
            "Only skills in our list are detected, it cannot judge how good you are at a skill, "
            "it works with English only, and it cannot read scanned files."
        ),
        "tab": "about",
    },
    {
        "question": "What is the predicted career field?",
        "variants": [
            "what is the predicted career field", "which job suits my resume", "what career fits me",
            "how accurate is the career model", "what dataset did you train on", "which model did you train",
        ],
        "answer": (
            "A trained model (TF-IDF and linear SVM) guesses which of 45 career fields your resume "
            "looks like. Its test accuracy is 81.5%. It does not change the match score."
        ),
        "tab": "about",
    },
    {
        "question": "Who made this project?",
        "variants": [
            "who made this project", "who are the developers", "group members",
            "who created this website", "which course is this for", "about your team",
            "who developed the system",
        ],
        "answer": (
            "A group of four students built it for BAXI 3413 Natural Language Processing at "
            "UTeM. The names are in the About tab."
        ),
        "tab": "about",
    },
]


def _tokens(text):
    """Lowercase, tokenize, drop filler words and lemmatize a short message."""
    words = word_tokenize(re.sub(r"[^a-z0-9\s]", " ", text.lower()))
    # Lemmatize as a noun, then as a verb: "skills" -> "skill", "used" -> "use".
    return [
        LEMMATIZER.lemmatize(LEMMATIZER.lemmatize(w), pos="v") for w in words if w not in FILLER
    ]


# Build the TF-IDF vectors of all example wordings once, when the app starts.
_VARIANTS = [(index, wording) for index, faq in enumerate(FAQS) for wording in faq["variants"]]
_VECTORIZER = TfidfVectorizer(tokenizer=_tokens, lowercase=False, token_pattern=None, ngram_range=(1, 2))
_MATRIX = _VECTORIZER.fit_transform([wording for _, wording in _VARIANTS])
_VOCABULARY = set(_VECTORIZER.vocabulary_)


def reply(message):
    """Answer a user message.

    Args:
        message: what the user typed.

    Returns:
        (answer, tab_id). tab_id is "home", "analyzer", "about" or "chatbot",
        or None when the chatbot is not sure.
    """
    message = (message or "").strip()
    if re.fullmatch(r"(hi|hello|hey|hai|good (morning|afternoon|evening))[\s!.]*", message.lower()):
        return "Hello! Ask me anything about Resume Analyzer.", None

    tokens = _tokens(message)
    # At least one meaningful word must be known to the chatbot.
    if not any(t in _VOCABULARY for t in tokens if t not in QUESTION_WORDS):
        return UNSURE, None

    scores = cosine_similarity(_VECTORIZER.transform([message]), _MATRIX)[0]
    # TF-IDF ignores unknown words, so lower the score when there are many.
    known_share = sum(t in _VOCABULARY for t in tokens) / len(tokens)
    best = scores.argmax()
    if scores[best] * known_share**0.5 < THRESHOLD:
        return UNSURE, None

    faq = FAQS[_VARIANTS[best][0]]
    return faq["answer"], faq["tab"]
