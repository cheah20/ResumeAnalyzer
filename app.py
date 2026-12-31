"""Resume Analyzer website, built with Gradio.

Run with:  python app.py
"""

from pathlib import Path

import gradio as gr

import analyzer
import career
import chatbot
from extractor import SUPPORTED_TYPES, extract_text
from skills import SKILLS

MEMBERS = [
    ("LEW HONG LIANG", "B032410978"),
    ("LAW ZIN CHEN", "B032410940"),
    ("CHEAH CHEE FOONG", "B032410933"),
    ("HUSSAM ALDIN MAHMOUD", "B032410993"),
]

SAMPLES = Path(__file__).parent / "samples"
TABLE_HEADERS = ["Skill", "Result", "Importance", "Where it was found in your resume"]

HOME_TEXT = """
This system compares your resume with a job description.

**How to use**
1. Go to the Analyzer tab.
2. Upload your resume (PDF or DOCX).
3. Paste the job description and click Analyze.

You also see which career field your resume looks like.

If you have a question, ask in the Chatbot tab.
"""

ABOUT_TEXT = f"""
## About this project

Group project for **BAXI 3413 Natural Language Processing**, UTeM, session 2026/2027.

### How it works
| Step | Technique |
|---|---|
| 1. Read the resume | `pdfplumber` for PDF, `python-docx` for DOCX |
| 2. Find skills | Dictionary of {len(SKILLS)} skills with synonyms |
| 3. Preprocess | Lowercase, remove emails and links, tokenize, remove stopwords, lemmatize (NLTK) |
| 4. Compare texts | TF-IDF and cosine similarity (scikit-learn) |
| 5. Score | 70% skill match + 30% text similarity |
| 6. Predict career field | TF-IDF and linear SVM, trained model (45 fields) |

Required skills count twice as much as nice-to-have skills. The 70/30 weights
are our design choice and were not learned from data.

### Career field model
Trained on two public resume datasets (resume-atlas-v1, MIT licence, and a Kaggle
resume dataset, CC0) with 11,264 resumes for training and 2,817 for testing.
On the test set the accuracy is 81.5% and the correct field is in the top 3 for
93.8%. It was chosen over Logistic Regression, Random Forest and KNN.

### Limitations
- The career field model learned mostly from US resumes, and some fields such as
  Management are often predicted wrongly.
- Skills that are not in our list are not detected.
- It checks whether a skill is mentioned, not how well you know it.
- A sentence such as "no Python experience" still counts as Python.
- TF-IDF matches words and does not understand meaning.
- English only. Scanned resumes cannot be read.

### Your data
There is no database and nothing is sent to any outside service. The server keeps a
temporary copy of each upload and deletes it automatically.

### Team
| Name | Matric number |
|---|---|
""" + "\n".join(f"| {name} | {matric} |" for name, matric in MEMBERS)


def run_analysis(file_path, job_description):
    """Handle the Analyze button.

    Returns the summary text, the skill table and the suggestion text.
    Shows a popup message if the input cannot be used.
    """
    if not file_path:
        raise gr.Error("Please upload your resume first.")
    if not job_description or not job_description.strip():
        raise gr.Error("Please paste the job description.")
    if Path(file_path).suffix.lower() not in SUPPORTED_TYPES:
        raise gr.Error("Only PDF and DOCX files are supported.")

    resume = extract_text(file_path)
    if not resume:
        raise gr.Error(
            "No text could be read from this file. It may be a scanned picture, "
            "password protected or damaged. Try a PDF or DOCX with selectable text."
        )

    result = analyzer.analyze(resume, job_description)
    result["careers"] = career.predict_careers(resume)
    return _summary(result), _skill_table(result), _advice(result)


def _summary(result):
    """Markdown for the score and the list of skills."""
    lines = [f"## Score: {result['score']} / 100 ({result['label']})"]
    if result["skill_score"] is not None:
        lines.append(f"Skill match: {result['skill_score']}% (70% of the score)")
    lines.append(f"Text similarity: {result['text_score']}% (30% of the score)")
    for title, key in [("Matched", "matched"), ("Missing", "missing"), ("Extra", "extra")]:
        lines.append(f"**{title} skills:** {', '.join(result[key]) or 'none'}")
    if result["careers"]:
        lines.append("### Predicted career field")
        lines.append("\n".join(f"{n}. {name} ({p:.0%})" for n, (name, p) in enumerate(result["careers"], 1)))
        lines.append("This is a suggestion from the resume only. It does not change the score.")
    return "\n\n".join(lines)


def _skill_table(result):
    """Rows of the skill table: matched first, then missing, then extra."""
    rows = []
    groups = [("Matched", result["matched"]), ("Missing", result["missing"]), ("Extra", result["extra"])]
    for status, skills in groups:
        for skill in skills:
            if skill in result["required"]:
                importance = "Required"
            elif skill in result["nice"]:
                importance = "Nice to have"
            else:
                importance = "-"
            line = result["evidence"].get(skill, "-")
            rows.append([skill, status, importance, line[:120]])
    return gr.Dataframe(value=rows or [["-", "-", "-", "-"]], headers=TABLE_HEADERS)


def _advice(result):
    """Markdown list of suggestions and resume checks."""
    text = "### Suggestions\n" + "\n".join(f"- {tip}" for tip in result["suggestions"])
    if result["checks"]:
        text += "\n\n### Resume checks\n" + "\n".join(f"- {tip}" for tip in result["checks"])
    return text


def chat(message, history):
    """Add the question and answer to the chat, and set up the "Go to" button."""
    history = history or []
    if not message or not message.strip():
        return history, "", None, gr.Button(visible=False)

    answer, tab_id = chatbot.reply(message)
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    if tab_id is None:
        button = gr.Button(visible=False)
    else:
        button = gr.Button(f"Go to the {tab_id.title()} tab", visible=True)
    return history, "", tab_id, button


def go_to_tab(tab_id):
    """Switch to the tab suggested by the chatbot."""
    return gr.Tabs(selected=tab_id or "home")


def build_app():
    """Create the four tabs and connect the buttons."""
    # delete_cache removes uploaded files older than one hour, checked hourly.
    with gr.Blocks(title="Resume Analyzer", analytics_enabled=False, delete_cache=(3600, 3600)) as demo:
        gr.Markdown("# Resume Analyzer")

        with gr.Tabs() as tabs:
            with gr.Tab("Home", id="home"):
                gr.Markdown(HOME_TEXT)

            with gr.Tab("Analyzer", id="analyzer"):
                with gr.Row():
                    resume_file = gr.File(label="Resume (PDF or DOCX)", file_types=list(SUPPORTED_TYPES), type="filepath")
                    job_box = gr.Textbox(label="Job description", lines=10, placeholder="Paste the job description here")
                analyze_button = gr.Button("Analyze", variant="primary")
                summary = gr.Markdown()
                table = gr.Dataframe(headers=TABLE_HEADERS, interactive=False, wrap=True)
                advice = gr.Markdown()
                analyze_button.click(run_analysis, [resume_file, job_box], [summary, table, advice])

                if SAMPLES.is_dir():
                    examples = [
                        [str(SAMPLES / resume), (SAMPLES / job).read_text(encoding="utf-8")]
                        for resume, job in [
                            ("resume_data_analyst.pdf", "jd_data_analyst.txt"),
                            ("resume_web_developer.docx", "jd_web_developer.txt"),
                            ("resume_marketing.pdf", "jd_data_analyst.txt"),
                        ]
                    ]
                    gr.Examples(examples, [resume_file, job_box], label="Try a made-up sample", cache_examples=False)

            with gr.Tab("About", id="about"):
                gr.Markdown(ABOUT_TEXT)

            with gr.Tab("Chatbot", id="chatbot"):
                history = gr.Chatbot(label="Project assistant", height=350)
                message = gr.Textbox(label="Your question", placeholder="Type a question and press Enter")
                send_button = gr.Button("Send", variant="primary")
                target = gr.State(None)
                go_button = gr.Button(visible=False)
                gr.Examples([faq["question"] for faq in chatbot.FAQS], message, label="Common questions")

                for trigger in (message.submit, send_button.click):
                    trigger(chat, [message, history], [history, message, target, go_button])
                go_button.click(go_to_tab, target, tabs)

    return demo


if __name__ == "__main__":
    build_app().launch(inbrowser=True)
