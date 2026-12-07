"""Collect every results/*.json into one Markdown table for the README."""
import json
from pathlib import Path

import pandas as pd

rows = []
for f in sorted(Path("results").glob("*.json")):
    r = json.loads(f.read_text())
    rows.append({
        "Model": r.get("model", ""),
        "Trained on": r.get("train", ""),
        "Context turns": r.get("context_turns", 0),
        "Tested on": r.get("test", ""),
        "n": r["n"],
        "Accuracy": round(r["accuracy"], 3),
        "Macro-F1": round(r["macro_f1"], 3),
        "Macro-F1 (emotions only)": round(r["macro_f1_emotions"], 3),
    })
table = pd.DataFrame(rows).sort_values(["Tested on", "Macro-F1"], ascending=[True, False])
md = table.to_markdown(index=False)
Path("results/RESULTS.md").write_text(md + "\n")
print(md)
