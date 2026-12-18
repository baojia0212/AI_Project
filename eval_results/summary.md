# PSM Smart Hub: evaluation summary

## Data

327 phrases, 21 intents (min 6 [surau], max 40 [balik_kampung_bus] per intent).

## 1. Model selection (no leakage)

Held-out test: 82 phrases (25%). Cross-validation: 5-fold x 3 repeats on the other 245 phrases only.

| model | cv_accuracy | cv_accuracy_std | cv_f1_macro | cv_f1_macro_std |
|---|---|---|---|---|
| Logistic Regression (balanced) | 0.744 | 0.063 | 0.706 | 0.066 |
| Logistic Regression | 0.736 | 0.058 | 0.697 | 0.063 |
| Linear SVM (balanced) | 0.733 | 0.060 | 0.694 | 0.067 |
| Linear SVM | 0.733 | 0.060 | 0.694 | 0.067 |
| Naive Bayes | 0.684 | 0.065 | 0.621 | 0.062 |
| k-Nearest Neighbours | 0.630 | 0.057 | 0.562 | 0.076 |

Selected model: **Logistic Regression (balanced)**. Held-out accuracy **69.5%** (95% bootstrap CI 59.8% to 79.3%), macro F1 0.666, 25 misclassified (see 1_misclassified.csv).

Caution: these intents have fewer than 3 test phrases, so their scores are unreliable: wifi, cafeteria, surau. Prefer the cross-validation figures.

Note: 'Logistic Regression (balanced)' is defined only in evaluate.py. Add it to candidate_models() in chatbot.py before using it in the app.

## 2. Independent test set

31 in-scope and 12 out-of-scope questions from test_questions.csv.

- Classifier-only accuracy on in-scope questions (ignoring the threshold): **93.5%**
- At the current threshold 0.45: answered correctly 80.6%, answered wrongly 3.2%, rejected 16.1%; out-of-scope rejected **91.7%**
- Threshold with the best balance: **0.30**

Caution: fewer than 15 out-of-scope questions, so the rejection rate is only a rough estimate.

Note: a rejected in-scope question is not always a failure, because the app then tries the PDF documents.

| threshold | answered_correctly | answered_wrongly | in_scope_rejected | oos_rejected |
|---|---|---|---|---|
| 0.05 | 0.94 | 0.06 | 0.00 | 0.00 |
| 0.10 | 0.94 | 0.06 | 0.00 | 0.00 |
| 0.15 | 0.94 | 0.06 | 0.00 | 0.25 |
| 0.20 | 0.94 | 0.06 | 0.00 | 0.33 |
| 0.25 | 0.94 | 0.06 | 0.00 | 0.75 |
| 0.30 | 0.94 | 0.06 | 0.00 | 0.92 |
| 0.35 | 0.90 | 0.06 | 0.03 | 0.92 |
| 0.40 | 0.87 | 0.06 | 0.06 | 0.92 |
| 0.45 | 0.81 | 0.03 | 0.16 | 0.92 |
| 0.50 | 0.74 | 0.00 | 0.26 | 0.92 |
| 0.55 | 0.71 | 0.00 | 0.29 | 0.92 |
| 0.60 | 0.68 | 0.00 | 0.32 | 0.92 |
| 0.65 | 0.68 | 0.00 | 0.32 | 0.92 |
| 0.70 | 0.55 | 0.00 | 0.45 | 1.00 |
| 0.75 | 0.45 | 0.00 | 0.55 | 1.00 |
| 0.80 | 0.35 | 0.00 | 0.65 | 1.00 |
| 0.85 | 0.19 | 0.00 | 0.81 | 1.00 |
| 0.90 | 0.10 | 0.00 | 0.90 | 1.00 |
| 0.95 | 0.00 | 0.00 | 1.00 | 1.00 |

## 3. RAG retrieval

22 questions over 3 PDF(s), 6 text pages. Pages sent to Gemini per question: up to 4.

| retrieval | n_answerable | hit@1 | hit@2 | hit@4 | MRR | unanswerable_rejected |
|---|---|---|---|---|---|---|
| with BM<->EN glossary | 17 | 0.88 | 1.00 | 1.00 | 0.94 | 0.20 |
| without glossary | 17 | 0.88 | 1.00 | 1.00 | 0.94 | 0.20 |

By question language (with glossary):

| lang | n | hit@1 | hit@4 |
|---|---|---|---|
| en | 9 | 0.89 | 1.00 |
| ms | 8 | 0.88 | 1.00 |
