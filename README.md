# 🎓 PSM Smart Hub

**A Bilingual AI-Powered Faculty Information and Student Support System**
Centre for Mathematical Sciences (PSM), UMPSA · BSD3513 Introduction to Artificial Intelligence

PSM Smart Hub helps new students learn about the faculty: programmes, course
structure, fees, the dean, lecturers, academic advisors, facilities and getting
around campus. Students can ask in **English or Bahasa Melayu** and get replies in
the same language.

**Live app:** <your Streamlit URL>

## Features
- **Home dashboard**: faculty introduction, vision and mission, programmes, leadership,
  lecturers' expertise chart, location map and downloadable official documents.
- **AI assistant**: bilingual chatbot that answers from written answers and from
  the faculty's official PDFs, with page citations.
- **Poster reader**: upload an event poster or PDF, get its key details, add it
  to your calendar and ask follow-up questions.
- **How the AI works**: model comparison, evaluation results and a live demo of
  every pipeline step.

## AI techniques
| Step | Technique |
|---|---|
| Language detection | Rule-based classifier using Malay word frequencies |
| Topic understanding | Intent classification: TF-IDF (word + character n-grams) with the best of Logistic Regression, Linear SVM, Naive Bayes and k-NN (5-fold CV) |
| Answers from PDFs | Retrieval-augmented generation: TF-IDF page retrieval with BM↔EN query expansion, then Gemini answers from the retrieved pages only |
| Lecturer search | Fuzzy string matching on names and expertise |
| Poster reader | Multimodal LLM information extraction into a fixed JSON schema |
| Guardrails | Confidence threshold, retrieval similarity threshold, NOT_FOUND fallback, file-grounded answers |

## Project structure
```
app.py                  Streamlit app (4 pages)
chatbot.py              Intent classifier, evaluation, lecturer search
language.py             Language detection, BM/EN interface text, glossary
doc_rag.py              PDF indexing, retrieval and grounded answering
poster_reader.py        Gemini poster/PDF extraction and Q&A
train.py                Chatbot evaluation, saves charts to reports/
data/faculty_profile.json   Home page content (bilingual)
data/intents.json       Topics, training phrases, written answers (EN + BM)
data/lecturers.csv      Lecturer directory
data/documents/         Official PDFs (course structure, fees, handbook...)
evaluation/             Poster test set + evaluate_posters.py
```

## Adding your faculty's information
| What | Where |
|---|---|
| Home page text, programmes, leadership, map location | `data/faculty_profile.json` |
| Course structure, fee schedule, handbook | PDFs in `data/documents/` |
| Short answers (dean, buses, facilities, contact) | `responses.en` / `responses.ms` in `data/intents.json` |
| Lecturers | `data/lecturers.csv` |

Topics marked `"use_documents": true` in `intents.json` are answered from the PDFs
first. If the PDFs don't cover a question, the written answer is used.
Restart the app after changing data files.

## Run locally
```bash
python -m venv venv
venv\Scripts\activate            # Mac: source venv/bin/activate
pip install -r requirements.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # then paste your key
python train.py
streamlit run app.py
```
Get a free Gemini API key at https://aistudio.google.com. Without a key the app
still runs, but PDF answers and the poster reader are disabled.
`secrets.toml` is in `.gitignore`, so never commit your key.

## Evaluate the poster reader
Put real posters in `evaluation/posters/`, fill in `evaluation/poster_ground_truth.csv`,
then run `python evaluation/evaluate_posters.py`.

## Deploy
Push to GitHub, then on https://share.streamlit.io create an app from the repo
with `app.py`. Under **Advanced settings**, choose Python 3.12 and add
`GEMINI_API_KEY = "your-key"` to **Secrets**.
