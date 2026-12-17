"""Summarise the from-scratch runs as a Markdown table (mean ± std over seeds).

Reads results/scratch/*.json written by src.scratch.train and writes
results/scratch/summary.md.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path("results/scratch")
NAMES = {"cnn": "TextCNN", "bilstm": "BiLSTM + attention", "transformer": "Transformer (2 layers)",
         "hier": "Hierarchical BiLSTM-GRU"}
DATASETS = {"dailydialog": "DailyDialog", "goemotions": "GoEmotions"}
ORDER = ["cnn", "bilstm", "transformer", "hier"]


def fmt(mean: float, std: float) -> str:
    return f"{mean:.3f} ± {std:.3f}"


def rows(runs: list[dict]) -> list[str]:
    runs = sorted(runs, key=lambda r: (r["train"] != "dailydialog", ORDER.index(r["model"]), r["context_turns"]))
    lines = []
    for r in runs:
        for test in ("dailydialog", "goemotions"):
            m, s = r["mean"][test], r["std"][test]
            lines.append(
                f"| {NAMES[r['model']]} | {r['parameters'] / 1e6:.2f}M | {DATASETS[r['train']]} | "
                f"{r['context_turns']} | {DATASETS[test]} | {fmt(m['accuracy'], s['accuracy'])} | "
                f"{fmt(m['macro_f1'], s['macro_f1'])} | {fmt(m['macro_f1_emotions'], s['macro_f1_emotions'])} |")
    return lines


def main() -> None:
    runs = [json.loads(p.read_text()) for p in sorted(OUT.glob("scratch-*.json"))]
    if not runs:
        raise SystemExit("no results in results/scratch/; run src.scratch.train first")
    seeds = sorted({len(r["seeds"]) for r in runs})
    header = [
        f"Mean ± standard deviation over {'/'.join(map(str, seeds))} seeds.",
        "",
        "| Model | Parameters | Trained on | Context turns | Tested on | Accuracy | Macro-F1 | Macro-F1 (emotions only) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    text = "\n".join(header + rows(runs)) + "\n"
    (OUT / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
