"""
Evaluate the poster reader's information extraction.

1. Put 15-20 real faculty posters/PDFs in evaluation/posters/
2. Fill evaluation/poster_ground_truth.csv with the correct values
   (leave a cell empty if the poster doesn't state it)
3. Run:  GEMINI_API_KEY=your-key python evaluation/evaluate_posters.py

A field counts as correct if the extracted value matches the expected one
(fuzzy text match >= 0.7, or exact for dates), or if both are empty, meaning
the model correctly reported the detail as not stated instead of inventing it.
"""

import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from poster_reader import PosterReader, get_api_key  # noqa: E402

FIELDS = ["title", "start_date", "time", "venue", "organiser", "fee", "registration"]
SECONDS_BETWEEN_CALLS = 13  # stay inside the free-tier requests-per-minute limit


def norm(s):
    return " ".join(str(s or "").lower().replace("nan", "").split())


def is_match(field, expected, got):
    e, g = norm(expected), norm(got)
    if not e:
        return not g  # should not invent a value
    if field == "start_date":
        return e == g
    return e in g or (g != "" and g in e) or SequenceMatcher(None, e, g).ratio() >= 0.7


def main():
    truth = pd.read_csv(ROOT / "poster_ground_truth.csv", dtype=str).fillna("")
    reader = PosterReader(get_api_key())
    print(f"Model: {reader.model}  |  {len(truth)} files\n")

    rows = []
    for i, row in truth.iterrows():
        path = ROOT / "posters" / row["file"]
        if not path.exists():
            print(f"skip (missing file): {row['file']}")
            continue
        t0 = time.time()
        got = reader.extract_details(path.read_bytes(), path.name)
        latency = time.time() - t0
        result = {"file": row["file"], "latency_s": round(latency, 1)}
        for f in FIELDS:
            result[f] = is_match(f, row[f], got.get(f, ""))
            result[f"{f}_extracted"] = got.get(f, "")
        rows.append(result)
        print(f"{row['file']:30} {sum(result[f] for f in FIELDS)}/{len(FIELDS)} fields correct")
        if i < len(truth) - 1:
            time.sleep(SECONDS_BETWEEN_CALLS)

    if not rows:
        print("No posters evaluated.")
        return
    df = pd.DataFrame(rows)
    out = ROOT.parent / "reports"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "poster_eval_details.csv", index=False)

    summary = pd.DataFrame({"field": FIELDS,
                            "accuracy": [df[f].mean() for f in FIELDS]})
    summary.to_csv(out / "poster_eval_summary.csv", index=False)
    print("\nAccuracy per field:")
    print(summary.to_string(index=False, float_format="%.2f"))
    print(f"\nOverall field accuracy: {df[FIELDS].values.mean():.2%}")
    print(f"Mean latency: {df['latency_s'].mean():.1f}s")


if __name__ == "__main__":
    main()
