"""
Core engine for the Faculty Chatbot.

AI technique: supervised intent classification (NLP).
  1. Text preprocessing (normalisation, slang/short-form expansion)
  2. Feature extraction with TF-IDF (word n-grams + character n-grams,
     so the bot tolerates typos like "fess" or "lectrer")
  3. Several classifiers are trained and compared with stratified
     k-fold cross-validation; the best one powers the chatbot
  4. A confidence threshold rejects questions the bot is unsure about
  5. A lecturer directory is searched with fuzzy matching for
     questions such as "who teaches data mining?"
"""

import json
import random
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import (StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from language import UI, detect_language

DATA_DIR = Path(__file__).parent / "data"
RANDOM_STATE = 42
CONFIDENCE_THRESHOLD = 0.45

# Short forms common in Malaysian student chat -> full words
SHORT_FORMS = {
    "u": "you", "ur": "your", "pls": "please", "plz": "please",
    "tq": "thank you", "thx": "thanks", "sub": "subject", "subj": "subject",
    "lect": "lecturer", "lec": "lecturer", "pa": "academic advisor",
    "info": "information", "fac": "faculty", "yr": "year", "sem": "semester",
    "rm": "ringgit", "brp": "berapa", "mcm mana": "macam mana",
}

STOP_WORDS = {"the", "a", "an", "is", "are", "of", "to", "in", "for", "and",
              "do", "does", "can", "i", "me", "my", "what", "who", "which",
              "how", "please", "about", "there", "any", "with", "this"}


# ---------------------------------------------------------------- data
def load_intents(path=DATA_DIR / "intents.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_lecturers(path=DATA_DIR / "lecturers.csv"):
    return pd.read_csv(path)


def build_dataset(intents_data):
    """Flatten intents.json into (text, label) pairs."""
    rows = [(normalise(p), it["tag"])
            for it in intents_data["intents"] for p in it["patterns"]]
    return pd.DataFrame(rows, columns=["text", "intent"])


# ------------------------------------------------------- preprocessing
def normalise(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    words = [SHORT_FORMS.get(w, w) for w in text.split()]
    return " ".join(words)


def make_features():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                 sublinear_tf=True)),
    ])


def candidate_models():
    """Models compared in the evaluation step."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=10),
        "Linear SVM": CalibratedClassifierCV(LinearSVC(C=1), cv=3),
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "k-Nearest Neighbours": KNeighborsClassifier(
            n_neighbors=3, metric="cosine", weights="distance"),
    }


def make_pipeline(model):
    return Pipeline([("features", make_features()), ("clf", model)])


# ---------------------------------------------------------- evaluation
def evaluate_models(df, n_splits=5):
    """Cross-validate every candidate model, then test the best one on a
    held-out split. Returns a dict used by train.py and the Streamlit app."""
    X, y = df["text"], df["intent"]
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                         random_state=RANDOM_STATE)

    comparison = []
    for name, model in candidate_models().items():
        scores = cross_validate(make_pipeline(model), X, y, cv=cv,
                                scoring=["accuracy", "f1_macro"])
        comparison.append({
            "model": name,
            "cv_accuracy": scores["test_accuracy"].mean(),
            "cv_accuracy_std": scores["test_accuracy"].std(),
            "cv_f1_macro": scores["test_f1_macro"].mean(),
        })
    comparison = pd.DataFrame(comparison).sort_values(
        "cv_f1_macro", ascending=False).reset_index(drop=True)
    best_name = comparison.loc[0, "model"]

    # Held-out test for the best model
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)
    pipe = make_pipeline(candidate_models()[best_name]).fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)
    labels = sorted(y.unique())

    return {
        "comparison": comparison,
        "best_model": best_name,
        "test_accuracy": accuracy_score(y_te, y_pred),
        "test_f1_macro": f1_score(y_te, y_pred, average="macro"),
        "report": pd.DataFrame(classification_report(
            y_te, y_pred, output_dict=True, zero_division=0)).T,
        "confusion": pd.DataFrame(confusion_matrix(y_te, y_pred, labels=labels),
                                  index=labels, columns=labels),
        "n_samples": len(df),
        "n_intents": len(labels),
    }


# ------------------------------------------------------------- chatbot
class FacultyBot:
    def __init__(self, model_name="Logistic Regression",
                 threshold=CONFIDENCE_THRESHOLD):
        self.data = load_intents()
        self.lecturers = load_lecturers()
        self.responses = {it["tag"]: it["responses"]
                          for it in self.data["intents"]}
        self.use_documents = {it["tag"]: it.get("use_documents", False)
                              for it in self.data["intents"]}
        df = build_dataset(self.data)
        self.model_name = model_name
        self.pipeline = make_pipeline(candidate_models()[model_name]).fit(
            df["text"], df["intent"])
        self.threshold = threshold

    def predict(self, text):
        """Return the top-3 (intent, probability) pairs."""
        probs = self.pipeline.predict_proba([normalise(text)])[0]
        classes = self.pipeline.classes_
        top = np.argsort(probs)[::-1][:3]
        return [(classes[i], float(probs[i])) for i in top]

    def search_lecturers(self, text):
        """Fuzzy-match words in the question against names and expertise."""
        words = [w for w in normalise(text).split()
                 if w not in STOP_WORDS and len(w) > 2]
        generic = {"lecturer", "lecturers", "teach", "teaches", "expert",
                   "list", "contact", "email", "office", "staff",
                   "faculty", "find", "pensyarah", "senarai", "pakar", "ajar",
                   "mengajar", "bidang", "yang", "siapa", "emel", "bilik"}
        words = [w for w in words if w not in generic]
        if not words:
            return self.lecturers

        def score(row):
            haystack = f"{row['name']} {row['expertise']}".lower()
            tokens = re.findall(r"[a-z]+", haystack)
            best = [max(SequenceMatcher(None, w, t).ratio() for t in tokens)
                    for w in words]
            return sum(b >= 0.82 for b in best)  # number of words that match

        scored = self.lecturers.assign(
            score=self.lecturers.apply(score, axis=1))
        top = scored["score"].max()
        matches = scored[(scored["score"] == top) & (top > 0)]
        return matches.drop(columns="score") if len(matches) else self.lecturers

    @staticmethod
    def format_lecturers(df):
        lines = [f"- **{r['name']}** ({r['position']}) — {r['expertise']}  \n"
                 f"  📧 {r['email']}" for _, r in df.iterrows()]
        return "\n".join(lines)

    def respond(self, text, default_lang="en"):
        """Classify the question and build a reply in the student's language.

        Returns a dict with:
          intent, confidence, top  - classifier output
          lang                     - 'en' or 'ms', detected from the question
          answer                   - written answer from intents.json
          try_documents            - True if the PDFs should be checked first
        """
        lang = detect_language(text, default_lang)
        top = self.predict(text)
        intent, conf = top[0]
        result = {"intent": intent, "confidence": conf, "top": top,
                  "lang": lang, "try_documents": False}

        if conf < self.threshold:
            result.update(intent=None, answer=UI[lang]["fallback"],
                          try_documents=True)
            return result

        options = self.responses[intent]
        if isinstance(options, dict):  # bilingual {"en": [...], "ms": [...]}
            options = options.get(lang) or options.get("en")
        answer = random.choice(options)

        if intent == "lecturers":
            found = self.search_lecturers(text)
            if len(found) < len(self.lecturers):
                answer = ("Pensyarah yang sepadan dengan soalan anda:" if lang == "ms"
                          else "These lecturers match your question:")
            answer += "\n\n" + self.format_lecturers(found)

        result["answer"] = answer
        result["try_documents"] = self.use_documents.get(intent) or "[EDIT]" in answer
        return result
