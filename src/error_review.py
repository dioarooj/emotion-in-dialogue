"""Pull out misclassified utterances for a qualitative error review.

For the most common confusions (gold -> predicted), lists example utterances
with their context and the model's confidence, so model errors can be told
apart from ambiguous or noisy gold labels. Writes results/error_review.md.

Usage: python -m src.error_review [predictions.csv]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from .labels import LABELS

DEFAULT = Path("results/predictions/onnx-q8_ctx2_test-dailydialog.csv")
EXAMPLES_PER_PAIR = 8
TOP_PAIRS = 8
SEED = 0


def clip(s: str, n: int = 160) -> str:
    s = " ".join(str(s).split()).replace("|", "\\|")
    return s if len(s) <= n else s[: n - 1] + "…"


def main(path: Path = DEFAULT) -> None:
    df = pd.read_csv(path, keep_default_na=False)
    df["confidence"] = df[[f"p_{l}" for l in LABELS]].max(axis=1)
    errors = df[df.gold != df.pred]

    pairs = (errors.groupby(["gold", "pred"]).size().rename("n").reset_index()
             .sort_values("n", ascending=False))
    support = df.gold.value_counts()
    pairs["share_of_gold"] = pairs.apply(lambda r: r.n / support[r.gold], axis=1)

    lines = [
        "# Error review: browser model (ONNX q8) on DailyDialog test",
        "",
        f"{len(errors)} of {len(df)} utterances are misclassified ({len(errors) / len(df):.1%}). "
        f"The tables below show the {TOP_PAIRS} most frequent confusions with up to {EXAMPLES_PER_PAIR} "
        f"random examples each (seed {SEED}). Context is the two previous turns, separated by `</s>`.",
        "",
        "## Most frequent confusions",
        "",
        "| Gold | Predicted | Count | Share of gold class |",
        "|---|---|---:|---:|",
    ]
    for r in pairs.head(15).itertuples():
        lines.append(f"| {r.gold} | {r.pred} | {r.n} | {r.share_of_gold:.0%} |")

    high = errors[errors.confidence >= 0.9]
    lines += ["", f"{len(high)} errors are made with 90% confidence or more.", ""]

    for r in pairs.head(TOP_PAIRS).itertuples():
        sub = errors[(errors.gold == r.gold) & (errors.pred == r.pred)]
        sample = sub.sample(min(EXAMPLES_PER_PAIR, len(sub)), random_state=SEED)
        lines += [f"## Gold {r.gold}, predicted {r.pred} ({r.n})", "",
                  "| Context | Utterance | Confidence |", "|---|---|---:|"]
        for e in sample.itertuples():
            lines.append(f"| {clip(e.context) or '–'} | {clip(e.text)} | {e.confidence:.2f} |")
        lines.append("")

    out = Path("results/error_review.md")
    out.write_text("\n".join(lines))
    print(f"Wrote {out} ({len(errors)} errors)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
