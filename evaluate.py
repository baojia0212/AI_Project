"""
Evaluation script for PSM Smart Hub.

Run it from the project folder (next to chatbot.py):

    python evaluate.py                    # everything that has data
    python evaluate.py --skip-rag         # classifier only
    python evaluate.py --splits 4 --repeats 5 --test-size 0.2

What it does
------------
1. MODEL SELECTION WITHOUT LEAKAGE
   A stratified test set is held out FIRST. Models are compared with repeated
   stratified k-fold cross-validation on the training part only. The winner
   is fitted once and scored once on the held-out set, with a bootstrap 95%
   confidence interval (the test set is small, so one number is misleading).

2. INDEPENDENT TEST SET        data/test_questions.csv   (text,intent)
   Questions written by OTHER people. Use the tag  out_of_scope  for questions
   the bot should refuse. Reports accuracy and out-of-scope rejection, and
   sweeps the confidence threshold to justify CONFIDENCE_THRESHOLD.

3. RAG RETRIEVAL (optional)    data/rag_test.csv
   Columns: question, doc, pages  [, answerable] [, lang]
     doc        part of the PDF file name
     pages      correct page(s), e.g. 12 or 12|13
     answerable 1 (default) or 0 if the PDFs do NOT contain the answer
     lang       en or ms (optional, for a per-language breakdown)
   Reports hit@1/2/4 and MRR, with and without the BM<->EN glossary.
   Retrieval only: it does not call Gemini, so it costs no quota.

Everything is saved to eval_results/ (CSV, PNG and summary.md) for the report.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import (RepeatedStratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.svm import LinearSVC

from chatbot import (CONFIDENCE_THRESHOLD, RANDOM_STATE, build_dataset,
                     candidate_models, load_intents, make_pipeline, normalise)

HERE = Path(__file__).parent
DATA = HERE / "data"
OOS = "out_of_scope"
RAG_K = 4

warnings.filterwarnings("ignore", message=".*least populated class.*")


# ------------------------------------------------------------- helpers
def models_to_compare():
    """The app's models plus class-balanced variants (the data is imbalanced)."""
    models = dict(candidate_models())
    models["Logistic Regression (balanced)"] = LogisticRegression(
        max_iter=2000, C=10, class_weight="balanced")
    models["Linear SVM (balanced)"] = CalibratedClassifierCV(
        LinearSVC(C=1, class_weight="balanced"), cv=3)
    return models


def bootstrap_ci(correct, n_boot=2000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n = len(correct)
    stats = [correct[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
    return np.percentile(stats, [2.5, 97.5])


def md_table(df, digits=3):
    def fmt(v):
        return f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(cm)), cm.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(cm)), cm.index)
    for i in range(len(cm)):
        for j in range(len(cm)):
            if cm.values[i, j]:
                ax.text(j, i, cm.values[i, j], ha="center", va="center")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (held-out test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------- 1. model selection / test
def stage1(df, args, out):
    S = []
    counts = df["intent"].value_counts()
    counts.rename("n_phrases").to_csv(out / "0_class_balance.csv")
    S.append(f"## Data\n\n{len(df)} phrases, {df['intent'].nunique()} intents "
             f"(min {counts.min()} [{counts.idxmin()}], max {counts.max()} "
             f"[{counts.idxmax()}] per intent).\n")

    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["intent"], test_size=args.test_size,
        stratify=df["intent"], random_state=RANDOM_STATE)

    cv = RepeatedStratifiedKFold(n_splits=args.splits, n_repeats=args.repeats,
                                 random_state=RANDOM_STATE)
    rows = []
    for name, model in models_to_compare().items():
        print(f"  cross-validating {name} ...")
        try:
            s = cross_validate(make_pipeline(clone(model)), X_tr, y_tr, cv=cv,
                               scoring=["accuracy", "f1_macro"],
                               error_score="raise")
        except ValueError as e:
            print(f"    skipped: {e}")
            continue
        rows.append({"model": name,
                     "cv_accuracy": s["test_accuracy"].mean(),
                     "cv_accuracy_std": s["test_accuracy"].std(),
                     "cv_f1_macro": s["test_f1_macro"].mean(),
                     "cv_f1_macro_std": s["test_f1_macro"].std()})
    comp = (pd.DataFrame(rows).sort_values("cv_f1_macro", ascending=False)
            .reset_index(drop=True))
    comp.to_csv(out / "1_model_comparison.csv", index=False)
    best = comp.loc[0, "model"]

    # fitted once, scored once
    pipe = make_pipeline(clone(models_to_compare()[best])).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    correct = (pred == y_te.to_numpy()).astype(float)
    acc = correct.mean()
    lo, hi = bootstrap_ci(correct)

    labels = sorted(df["intent"].unique())
    report = pd.DataFrame(classification_report(
        y_te, pred, labels=labels, output_dict=True, zero_division=0)).T
    report.to_csv(out / "1_per_class_report.csv")
    cm = pd.DataFrame(confusion_matrix(y_te, pred, labels=labels),
                      index=labels, columns=labels)
    plot_confusion(cm, out / "1_confusion_matrix.png")
    errs = pd.DataFrame({"text": X_te.to_numpy(), "true": y_te.to_numpy(),
                         "predicted": pred})
    errs = errs[errs["true"] != errs["predicted"]]
    errs.to_csv(out / "1_misclassified.csv", index=False)

    low_support = y_te.value_counts()
    low_support = low_support[low_support < 3].index.tolist()
    f1_macro = report.loc["macro avg", "f1-score"]

    S.append(f"## 1. Model selection (no leakage)\n\n"
             f"Held-out test: {len(X_te)} phrases ({args.test_size:.0%}). "
             f"Cross-validation: {args.splits}-fold x {args.repeats} repeats on "
             f"the other {len(X_tr)} phrases only.\n\n{md_table(comp)}\n")
    S.append(f"Selected model: **{best}**. Held-out accuracy "
             f"**{acc:.1%}** (95% bootstrap CI {lo:.1%} to {hi:.1%}), "
             f"macro F1 {f1_macro:.3f}, {len(errs)} misclassified "
             f"(see 1_misclassified.csv).\n")
    if low_support:
        S.append(f"Caution: these intents have fewer than 3 test phrases, so "
                 f"their scores are unreliable: {', '.join(low_support)}. "
                 f"Prefer the cross-validation figures.\n")
    if best not in candidate_models():
        S.append(f"Note: '{best}' is defined only in evaluate.py. Add it to "
                 f"candidate_models() in chatbot.py before using it in the app.\n")
    print(f"  best = {best}; held-out accuracy {acc:.1%} "
          f"(95% CI {lo:.1%}-{hi:.1%})")
    return best, S


# ------------------------------------- 2. independent test + threshold
def stage2(df, best, path, out):
    S = []
    ext = pd.read_csv(path)
    if not {"text", "intent"} <= set(ext.columns):
        sys.exit(f"{path.name} needs the columns: text,intent")
    ext = ext.dropna(subset=["text", "intent"]).copy()
    ext["intent"] = ext["intent"].str.strip()
    unknown = sorted(set(ext["intent"]) - set(df["intent"]) - {OOS})
    if unknown:
        sys.exit(f"Unknown intent tags in {path.name}: {unknown}\n"
                 f"Valid: {sorted(df['intent'].unique())} + '{OOS}'")

    ext["norm"] = ext["text"].map(normalise)
    leaked = ext["norm"].isin(set(df["text"]))
    if leaked.any():
        print(f"  dropped {leaked.sum()} test question(s) that already appear "
              f"in intents.json (not independent)")
    ext = ext[~leaked].reset_index(drop=True)

    is_oos = (ext["intent"] == OOS).to_numpy()
    n_in, n_oos = int((~is_oos).sum()), int(is_oos.sum())
    if n_in == 0:
        print("  no in-scope questions left; skipping stage 2")
        return S, None

    pipe = make_pipeline(clone(models_to_compare()[best])).fit(df["text"], df["intent"])
    probs = pipe.predict_proba(ext["norm"])
    pred = pipe.classes_[probs.argmax(1)]
    conf = probs.max(1)
    true = ext["intent"].to_numpy()

    def at(t):
        accept = conf >= t
        ins = ~is_oos
        row = {
            "threshold": t,
            "answered_correctly": (accept & (pred == true))[ins].sum() / n_in,
            "answered_wrongly": (accept & (pred != true))[ins].sum() / n_in,
            "in_scope_rejected": (~accept)[ins].sum() / n_in,
            "oos_rejected": (~accept)[is_oos].sum() / n_oos if n_oos else np.nan,
        }
        parts = [row["answered_correctly"]] + ([row["oos_rejected"]] if n_oos else [])
        row["balanced"] = float(np.mean(parts))
        return row

    grid = sorted(set(np.round(np.arange(0.05, 0.96, 0.05), 2)) | {CONFIDENCE_THRESHOLD})
    sweep = pd.DataFrame([at(t) for t in grid])
    sweep.to_csv(out / "2_threshold_sweep.csv", index=False)
    best_val = sweep["balanced"].max()
    recommended = float(sweep.loc[sweep["balanced"] == best_val, "threshold"].median())

    ext.assign(predicted=pred, confidence=conf.round(3),
               accepted=conf >= CONFIDENCE_THRESHOLD,
               correct=(pred == true)).drop(columns="norm").to_csv(
        out / "2_independent_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sweep["threshold"], sweep["answered_correctly"], label="in-scope answered correctly")
    ax.plot(sweep["threshold"], sweep["answered_wrongly"], label="in-scope answered wrongly")
    if n_oos:
        ax.plot(sweep["threshold"], sweep["oos_rejected"], label="out-of-scope rejected")
    ax.axvline(CONFIDENCE_THRESHOLD, ls="--", c="gray", label=f"current ({CONFIDENCE_THRESHOLD})")
    ax.axvline(recommended, ls=":", c="red", label=f"best balance ({recommended:.2f})")
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Share of questions")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    ax.set_title("Threshold trade-off on the independent test set")
    fig.tight_layout()
    fig.savefig(out / "2_threshold_sweep.png", dpi=150)
    plt.close(fig)

    raw_acc = (pred == true)[~is_oos].mean()
    cur = sweep.loc[sweep["threshold"] == CONFIDENCE_THRESHOLD].iloc[0]
    S.append(f"## 2. Independent test set\n\n{n_in} in-scope and {n_oos} "
             f"out-of-scope questions from {path.name}.\n")
    S.append(f"- Classifier-only accuracy on in-scope questions (ignoring the "
             f"threshold): **{raw_acc:.1%}**\n"
             f"- At the current threshold {CONFIDENCE_THRESHOLD}: answered "
             f"correctly {cur['answered_correctly']:.1%}, answered wrongly "
             f"{cur['answered_wrongly']:.1%}, rejected {cur['in_scope_rejected']:.1%}"
             + (f"; out-of-scope rejected **{cur['oos_rejected']:.1%}**" if n_oos else "")
             + f"\n- Threshold with the best balance: **{recommended:.2f}**\n")
    if n_oos < 15:
        S.append("Caution: fewer than 15 out-of-scope questions, so the "
                 "rejection rate is only a rough estimate.\n")
    S.append("Note: a rejected in-scope question is not always a failure, "
             "because the app then tries the PDF documents.\n")
    S.append(md_table(sweep[["threshold", "answered_correctly", "answered_wrongly",
                             "in_scope_rejected", "oos_rejected"]], 2) + "\n")
    print(f"  independent set: classifier-only accuracy {raw_acc:.1%}; "
          f"recommended threshold {recommended:.2f}")
    return S, recommended


# --------------------------------------------------- 3. RAG retrieval
def stage3(path, out):
    S = []
    try:
        import doc_rag
    except ImportError as e:
        print(f"  skipped RAG ({e}). pip install pypdf google-genai")
        return S
    lib = doc_rag.DocumentLibrary()
    if not lib.pages:
        print("  skipped RAG: no text found in data/documents/*.pdf")
        return S

    qs = pd.read_csv(path, dtype=str).dropna(subset=["question"])
    if "answerable" not in qs:
        qs["answerable"] = "1"
    qs["answerable"] = qs["answerable"].fillna("1").str.strip() != "0"

    def run(use_glossary):
        original = doc_rag.expand_query
        if not use_glossary:
            doc_rag.expand_query = lambda t: t
        try:
            rows = []
            for _, r in qs.iterrows():
                hits = lib.search(r["question"], k=RAG_K)
                rank = None
                if r["answerable"]:
                    want_doc = str(r.get("doc", "")).lower()
                    want_pages = {int(p) for p in str(r.get("pages", "")).split("|")
                                  if p.strip().isdigit()}
                    for i, (d, p, _) in enumerate(hits, start=1):
                        if want_doc in d.lower() and p in want_pages:
                            rank = i
                            break
                best_score = hits[0][2] if hits else 0.0
                rows.append({
                    "question": r["question"], "lang": r.get("lang", ""),
                    "answerable": r["answerable"], "rank": rank,
                    "best_score": round(best_score, 3),
                    "top_hits": "; ".join(f"{d} p{p} ({s:.2f})" for d, p, s in hits),
                    "correctly_rejected": (best_score < doc_rag.MIN_SIMILARITY)
                                          if not r["answerable"] else None,
                })
            return pd.DataFrame(rows)
        finally:
            doc_rag.expand_query = original

    def metrics(res):
        a = res[res["answerable"]]
        if a.empty:
            return {}
        rk = a["rank"].astype(float)
        m = {"n_answerable": len(a)}
        for k in (1, 2, 4):
            m[f"hit@{k}"] = float((rk <= k).mean())
        m["MRR"] = float((1 / rk).fillna(0).mean())
        u = res[~res["answerable"]]
        if len(u):
            m["unanswerable_rejected"] = float(u["correctly_rejected"].astype(bool).mean())
        return m

    with_g, without_g = run(True), run(False)
    with_g.to_csv(out / "3_rag_retrieval_details.csv", index=False)
    table = pd.DataFrame([{"retrieval": "with BM<->EN glossary", **metrics(with_g)},
                          {"retrieval": "without glossary", **metrics(without_g)}])
    table.to_csv(out / "3_rag_retrieval.csv", index=False)
    S.append(f"## 3. RAG retrieval\n\n{len(qs)} questions over "
             f"{len(lib)} PDF(s), {len(lib.pages)} text pages. Pages sent to "
             f"Gemini per question: up to {RAG_K}.\n\n{md_table(table, 2)}\n")

    if "lang" in qs and qs["lang"].notna().any():
        by_lang = []
        for lg, g in with_g[with_g["answerable"]].groupby("lang"):
            rk = g["rank"].astype(float)
            by_lang.append({"lang": lg, "n": len(g), "hit@1": float((rk <= 1).mean()),
                            "hit@4": float((rk <= 4).mean())})
        if by_lang:
            S.append("By question language (with glossary):\n\n"
                     + md_table(pd.DataFrame(by_lang), 2) + "\n")
    if lib.scanned:
        S.append(f"Scanned (no text) PDFs, not searchable: {', '.join(lib.scanned)}\n")
    print("  RAG: " + "; ".join(f"{r['retrieval']} hit@1={r.get('hit@1', float('nan')):.2f} "
                                f"hit@4={r.get('hit@4', float('nan')):.2f}"
                                for _, r in table.iterrows()))
    return S


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", type=int, default=5, help="CV folds")
    ap.add_argument("--repeats", type=int, default=3, help="CV repeats")
    ap.add_argument("--test-size", type=float, default=0.25)
    ap.add_argument("--external", default=str(DATA / "test_questions.csv"))
    ap.add_argument("--rag", default=str(DATA / "rag_test.csv"))
    ap.add_argument("--out", default="eval_results")
    ap.add_argument("--skip-rag", action="store_true")
    args = ap.parse_args()

    out = HERE / args.out
    out.mkdir(exist_ok=True)
    df = build_dataset(load_intents())
    summary = ["# PSM Smart Hub: evaluation summary\n"]

    print("1/3 Model selection and held-out test")
    best, S = stage1(df, args, out)
    summary += S

    print("2/3 Independent test set")
    ext_path = Path(args.external)
    if ext_path.exists():
        S, _ = stage2(df, best, ext_path, out)
        summary += S
    else:
        print(f"  skipped: {ext_path} not found (columns: text,intent)")
        summary.append("## 2. Independent test set\n\nNot run: "
                       "data/test_questions.csv is missing.\n")

    print("3/3 RAG retrieval")
    rag_path = Path(args.rag)
    if args.skip_rag:
        print("  skipped (--skip-rag)")
    elif rag_path.exists():
        summary += stage3(rag_path, out)
    else:
        print(f"  skipped: {rag_path} not found (columns: question,doc,pages)")
        summary.append("## 3. RAG retrieval\n\nNot run: data/rag_test.csv is missing.\n")

    (out / "summary.md").write_text("\n".join(summary), encoding="utf-8")
    (out / "run_config.json").write_text(json.dumps(
        {**vars(args), "threshold_in_chatbot_py": CONFIDENCE_THRESHOLD,
         "random_state": RANDOM_STATE}, indent=2), encoding="utf-8")
    print(f"\nDone. Results saved in {out}/ (start with summary.md)")


if __name__ == "__main__":
    main()
