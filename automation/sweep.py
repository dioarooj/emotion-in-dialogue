"""How the two routing thresholds trade missed negative messages against work for people.

    DAILYDIALOG_DIR=/path/to/dailydialog python -m automation.sweep     # emotion API on :8000

Scores all DailyDialog test turns once through the API, then runs the rules in triage_rules.js
(in Node, as n8n does) for a grid of thresholds. No n8n needed: replay.py already shows that the
workflow routes exactly like the rules.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import requests

from src.data import load

HERE = Path(__file__).parent
NEGATIVE = ["anger", "disgust", "fear", "sadness"]


def routes_in_node(predictions, grid):
    script = ("const {route}=require(process.argv[1]);let s='';process.stdin.on('data',d=>s+=d);"
              "process.stdin.on('end',()=>{const {preds,grid}=JSON.parse(s);"
              "console.log(JSON.stringify(grid.map(o=>preds.map(p=>route(p,o).route))))});")
    out = subprocess.run(["node", "-e", script, str(HERE / "triage_rules.js")],
                         input=json.dumps({"preds": predictions, "grid": grid}), capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=os.environ.get("EMOTION_API_URL", "http://localhost:8000"))
    ap.add_argument("--out", default=str(HERE.parent / "results" / "automation" / "sweep.json"))
    a = ap.parse_args()
    df = load("dailydialog", "test")
    preds = []
    for i in range(0, len(df), 256):
        r = requests.post(f"{a.api}/v1/predict/batch", json={"texts": df.text.iloc[i:i + 256].tolist()}, timeout=60)
        r.raise_for_status()
        preds += r.json()["results"]
    neg = df.label.isin(NEGATIVE).to_numpy()
    grid = [{"escalateAt": e, "reviewAt": v} for e in (0.3, 0.4, 0.5, 0.6, 0.7) for v in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 1.01)]
    rows = []
    for o, routes in zip(grid, routes_in_node(preds, grid)):
        routes = np.array(routes)
        human = np.isin(routes, ["escalate", "review"])
        esc = routes == "escalate"
        rows.append({**o, "negative_reaching_a_person": round(float(human[neg].mean()), 4),
                     "negative_escalated": round(float(esc[neg].mean()), 4),
                     "share_of_traffic_to_people": round(float(human.mean()), 4),
                     "precision_people": round(float(neg[human].mean()), 4) if human.any() else None})
    # the cheapest setting that gets at least x% of negative messages to a person
    best = {}
    for target in (0.5, 0.6, 0.7, 0.8):
        ok = [r for r in rows if r["negative_reaching_a_person"] >= target]
        best[f"{int(target * 100)}%"] = min(ok, key=lambda r: r["share_of_traffic_to_people"]) if ok else None
    report = {"turns": len(df), "gold_negative": int(neg.sum()), "grid": rows, "cheapest_setting_for_recall": best,
              "note": "reviewAt 1.01 switches the review route off"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
