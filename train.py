"""
Run model comparison + evaluation and save outputs for the project report.

    python train.py

Outputs (in reports/):
    model_comparison.csv / .png   - cross-validation results per model
    classification_report.csv     - precision / recall / F1 per intent
    confusion_matrix.png          - held-out test confusion matrix
    metrics.json                  - summary numbers
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from chatbot import FacultyBot, build_dataset, evaluate_models, load_intents

OUT = Path(__file__).parent / "reports"
OUT.mkdir(exist_ok=True)


def main():
    df = build_dataset(load_intents())
    print(f"Dataset: {len(df)} training phrases, {df['intent'].nunique()} intents\n")

    res = evaluate_models(df)
    comp = res["comparison"]
    print("5-fold cross-validation:")
    print(comp.to_string(index=False, float_format="%.3f"), "\n")
    print(f"Best model: {res['best_model']}")
    print(f"Held-out test accuracy: {res['test_accuracy']:.3f}")
    print(f"Held-out test macro F1: {res['test_f1_macro']:.3f}\n")

    comp.to_csv(OUT / "model_comparison.csv", index=False)
    res["report"].to_csv(OUT / "classification_report.csv")

    # Model comparison chart
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(comp["model"], comp["cv_f1_macro"], xerr=comp["cv_accuracy_std"],
            color="#2f6f8f")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean macro F1 (5-fold CV)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=150)

    # Confusion matrix
    cm = res["confusion"]
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(cm)), cm.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(cm)), cm.index)
    for i in range(len(cm)):
        for j in range(len(cm)):
            v = cm.values[i, j]
            if v:
                ax.text(j, i, v, ha="center", va="center",
                        color="white" if v > cm.values.max() / 2 else "black")
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("True intent")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=150)

    json.dump({
        "n_samples": res["n_samples"], "n_intents": res["n_intents"],
        "best_model": res["best_model"],
        "test_accuracy": res["test_accuracy"],
        "test_f1_macro": res["test_f1_macro"],
    }, open(OUT / "metrics.json", "w"), indent=2)

    # Quick sanity check with unseen questions
    bot = FacultyBot(res["best_model"])
    print("Sample predictions:")
    for q in ["how much is the yuran per sem", "who teaches data mining",
              "what time does the last bus leave", "siapa dekan",
              "what's the weather on mars"]:
        r = bot.respond(q)
        print(f"  {q!r:40} -> {r['intent']} ({r['confidence']:.2f})")
    print(f"\nSaved outputs to {OUT}/")


if __name__ == "__main__":
    main()
