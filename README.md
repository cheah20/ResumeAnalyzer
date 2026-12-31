# Resume Analyzer

A website that checks how well a resume fits a job. Upload a resume, paste the job
description, and see which skills match, which are missing and what to improve.

Group project for BAXI 3413 Natural Language Processing, UTeM, session 2026/2027.

![Analyzer tab with a sample resume](docs/screenshot.png)

## Try it yourself

You need [Python 3.13](https://www.python.org/downloads/) (tick **Add Python to PATH**
when installing) and an internet connection for the first run.

**1. Download.** On this GitHub page, click **Code**, then **Download ZIP**, and unzip it.

**2. Open PowerShell in the folder.** Open the unzipped folder that contains `app.py`,
click the address bar, type `powershell` and press Enter.

**3. Install.** This is only needed once and takes a few minutes.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

**4. Run.**

```powershell
.\.venv\Scripts\python app.py
```

Your browser opens the website. If it does not, go to <http://127.0.0.1:7860>.

**5. Test it.**

| Try this | You should see |
|---|---|
| Analyzer tab: click the first sample, then **Analyze** | A score of 82, one missing skill (Tableau) and Data Science as the first career field |
| Analyzer tab: upload your own resume and paste any English job advertisement | Your score, skills and suggestions |
| Chatbot tab: ask `how is the score calculated` | An answer and a **Go to the About tab** button |

Press `Ctrl+C` in PowerShell to stop. Problems? See [Common problems](#7-common-problems).

## Overview

- **Match score** from 0 to 100, with matched, missing and extra skills
- **Suggestions** and simple resume checks
- **Career field:** the three fields the resume looks most like, out of 45
- **Chatbot** that answers common questions and opens the right tab
- Reads PDF and DOCX, and runs on your own computer

### How it works

1. Read the text from the resume (`pdfplumber`, `python-docx`).
2. Find skills with a skill list that includes other spellings, such as "ml".
3. Clean both texts and compare them with TF-IDF and cosine similarity.
4. Score = 70% skill match + 30% text similarity. We chose these weights ourselves.
5. Predict the career field with a linear SVM trained on resume text.

### Career field model

The data is two public resume datasets (resume-atlas-v1, MIT, and a Kaggle resume
dataset, CC0), split into 11,264 resumes for training and 2,817 for testing.

| Model | Test accuracy | Test F1 (macro) |
|---|---|---|
| **Linear SVM (used)** | **81.5%** | **0.809** |
| Logistic Regression | 80.9% | 0.802 |
| Random Forest | 79.5% | 0.788 |
| KNN | 67.6% | 0.671 |

The correct field is in the top 3 for 93.8% of the test resumes.

# System manual

## 1. Requirements

| Item | Requirement |
|---|---|
| Operating system | Windows 10 or 11 (macOS and Linux also work) |
| Python | 3.13 |
| Internet | Needed for installation and for the first run (NLTK data) |
| Browser | Any modern browser |

Libraries (in `requirements.txt`): Gradio, scikit-learn, NLTK, pdfplumber, python-docx.

## 2. Installation (Windows PowerShell)

Open PowerShell in the folder that contains `app.py`, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

On macOS or Linux, use `.venv/bin/python` instead of `.\.venv\Scripts\python`.

## 3. Run

```powershell
.\.venv\Scripts\python app.py
```

The browser opens automatically. If it does not, open the address shown in the terminal,
usually <http://127.0.0.1:7860>. Press `Ctrl+C` in the terminal to stop.

The first run downloads three NLTK resources (`punkt_tab`, `stopwords`, `wordnet`).

## 4. How to use

| Tab | What it does |
|---|---|
| Home | Short introduction and steps |
| Analyzer | Upload a resume (PDF or DOCX), paste a job description, click **Analyze** |
| About | Techniques, limitations, data handling and team |
| Chatbot | Ask a question, then click **Go to the ... tab** |

To try it quickly, click a row under **Try a made-up sample** in the Analyzer tab, then
click **Analyze**.

### Reading the result

- **Score:** 70% skill match + 30% text similarity. Required skills count twice as much
  as nice-to-have skills. 70 and above is a strong match, 45 to 69 is partial, below 45
  is weak.
- **Matched:** asked by the job and found in the resume.
- **Missing:** asked by the job but not found.
- **Extra:** in the resume but not asked by this job.

## 5. Testing

```powershell
.\.venv\Scripts\python evaluate.py
```

This scores the sample resumes against the sample job descriptions and runs the basic
tests and chatbot tests. All sample people are made up.

## 6. Project files

| File | Content |
|---|---|
| `app.py` | Website with the four tabs |
| `analyzer.py` | Preprocessing, skill extraction, TF-IDF, score, suggestions |
| `extractor.py` | Reads text from PDF and DOCX |
| `skills.py` | Skill dictionary with synonyms |
| `chatbot.py` | 11 FAQs and TF-IDF question matching |
| `career.py` | Predicts the career field with the trained model |
| `model/` | Trained model (67 MB) and its test results |
| `evaluate.py` | Tests |
| `samples/` | Made-up resumes and job descriptions |

To add a skill, add one line to `SKILLS` in `skills.py`. To teach the chatbot a new
wording, add it to the `variants` list of the matching FAQ in `chatbot.py`.

## 7. Common problems

| Problem | Solution |
|---|---|
| `python` is not recognised | Install Python 3.13 and tick **Add Python to PATH** |
| `No module named gradio` | Run the program with `.\.venv\Scripts\python`, as in section 3 |
| "Could not download the NLTK data" | Connect to the internet and run again |
| "No text could be read from this file" | The file is scanned, locked or damaged. Use a file with selectable text |
| Old `.doc` file is rejected | Save it as `.docx` in Word |
| Port 7860 is busy | Gradio picks the next free port; use the address shown in the terminal |

## 8. Limitations

The career field model learned mostly from US resumes. Its test accuracy is 81.5%,
and it is weak for some fields such as Management.

Only skills in the list are detected, mentioning a skill is not proof of ability,
"no Python experience" still counts as Python, TF-IDF does not understand meaning,
and only English, text-based files are supported.
