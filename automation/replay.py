"""Replay DailyDialog test turns through the n8n triage workflow and score the routing.

    # emotion API on :8000 and n8n (with the workflow published) on :5678
    DAILYDIALOG_DIR=/path/to/dailydialog python -m automation.replay --n 2000

For every turn it calls the emotion API directly and the n8n webhook, then checks that
  1. n8n returns the same label and confidence as the API (nothing lost on the way),
  2. n8n's route equals the route the rules in triage_rules.js give for the API's answer
     (the rules are run once more in Node, outside n8n),
and scores the routes against the human emotion labels: how many negative turns reach a
person, and how much neutral or happy traffic is sent to people for nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import requests

from src.data import load

HERE = Path(__file__).parent
ROOT = HERE.parent
NEGATIVE = {"anger", "disgust", "fear", "sadness"}
HUMAN = {"escalate", "review"}


def rules_in_node(predictions: list[dict]) -> list[dict]:
    script = ("const {route}=require(process.argv[1]);let s='';process.stdin.on('data',d=>s+=d);"
              "process.stdin.on('end',()=>{console.log(JSON.stringify(JSON.parse(s).map(p=>route(p))))});")
    out = subprocess.run(["node", "-e", script, str(HERE / "triage_rules.js")], input=json.dumps(predictions),
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def score(gold: list[str], routes: list[str]) -> dict:
    gold, routes = np.array(gold), np.array(routes)
    neg = np.isin(gold, list(NEGATIVE))
    esc = routes == "escalate"
    human = np.isin(routes, list(HUMAN))
    by_route = {r: {"messages": int((routes == r).sum()),
                    "share_gold_negative": round(float(neg[routes == r].mean()), 4) if (routes == r).any() else None}
                for r in ["escalate", "review", "positive", "standard"]}
    return {
        "messages": int(len(gold)), "gold_negative": int(neg.sum()),
        "escalate_precision": round(float(neg[esc].mean()), 4) if esc.any() else None,
        "escalate_recall": round(float(esc[neg].mean()), 4) if neg.any() else None,
        "negative_reaching_a_person": round(float(human[neg].mean()), 4) if neg.any() else None,
        "share_of_traffic_to_people": round(float(human.mean()), 4),
        "non_negative_sent_to_people": int((human & ~neg).sum()),
        "positive_route_precision_joy": round(float((gold[routes == "positive"] == "joy").mean()), 4)
        if (routes == "positive").any() else None,
        "by_route": by_route,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=os.environ.get("EMOTION_API_URL", "http://localhost:8000"))
    ap.add_argument("--webhook", default="http://localhost:5678/webhook/emotion-triage")
    ap.add_argument("--n", type=int, default=2000, help="number of test turns (random, seed 0); 0 = all")
    ap.add_argument("--out", default=str(ROOT / "results" / "automation" / "replay.json"))
    a = ap.parse_args()

    df = load("dailydialog", "test")
    if a.n and a.n < len(df):
        df = df.sample(a.n, random_state=0).sort_index()
    s = requests.Session()
    direct, via, t_direct, t_via = [], [], [], []
    for i, text in enumerate(df.text):
        t0 = time.perf_counter()
        r = s.post(f"{a.api}/v1/predict", json={"text": text}, timeout=30)
        t_direct.append(time.perf_counter() - t0)
        r.raise_for_status()
        direct.append(r.json())
        t0 = time.perf_counter()
        r = s.post(a.webhook, json={"id": int(i), "text": text}, timeout=30)
        t_via.append(time.perf_counter() - t0)
        r.raise_for_status()
        via.append(r.json())

    expected = rules_in_node(direct)
    same_prediction = sum(v["label"] == d["label"] and abs(v["confidence"] - d["confidence"]) < 1e-9
                          for v, d in zip(via, direct))
    same_route = sum(v["route"] == e["route"] for v, e in zip(via, expected))
    ids_ok = all(v["id"] == i for i, v in enumerate(via))
    ms = lambda xs: {"p50": round(float(np.percentile(xs, 50)) * 1000, 2), "p95": round(float(np.percentile(xs, 95)) * 1000, 2)}
    routes = [v["route"] for v in via]
    report = {
        "turns": len(df), "sample": "all test turns" if len(df) == 7740 else f"random {len(df)} test turns, seed 0",
        "same_prediction_as_api": same_prediction, "same_route_as_rules": same_route, "ids_preserved": ids_ok,
        "latency_ms_direct_api": ms(t_direct), "latency_ms_through_n8n": ms(t_via),
        "routing": score(df.label.tolist(), routes),
        "queues": sorted({(v["route"], v["queue"], v["sla_minutes"]) for v in via}),
        "hardware": "CPU, one request at a time, API and n8n on the same machine",
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if same_prediction != len(df) or same_route != len(df) or not ids_ok:
        raise SystemExit("n8n workflow disagrees with the API or the rules")


if __name__ == "__main__":
    main()
