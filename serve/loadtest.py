"""Latency and throughput of the running service.

    uvicorn serve.app:app --port 8000 --workers 2 &
    python -m serve.loadtest --url http://127.0.0.1:8000 --out results/serving/load.json

Sends short conversational utterances with a fixed number of requests in flight
and reports client-side latency percentiles and requests per second. The
numbers depend on the machine; the README states where they were measured.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import threading
import time
from pathlib import Path

import httpx
import numpy as np

UTTS = ["I failed my driving test again.", "Oh no, I'm so sorry to hear that.", "You did WHAT with my car?!",
        "Could you pass me the salt, please?", "That is wonderful news, congratulations!",
        "I'm scared I won't find a job after graduation.", "This soup tastes disgusting.",
        "Wow, I never expected to see you here!", "We need to talk about the budget tomorrow.",
        "I really miss my grandmother."]


def run(url, path, payload_fn, n, conc):
    """`conc` threads, each with its own keep-alive connection, share `n` requests."""
    lat, lock = [], threading.Lock()
    left = [n]

    def worker():
        with httpx.Client(base_url=url, timeout=30) as c:
            c.get("/health")
            while True:
                with lock:
                    if left[0] == 0:
                        return
                    left[0] -= 1
                body = payload_fn()
                t0 = time.perf_counter()
                c.post(path, json=body).raise_for_status()
                dt = time.perf_counter() - t0
                with lock:
                    lat.append(dt)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(conc)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    ms = np.array(lat) * 1000
    return {"requests": n, "in_flight": conc, "rps": round(n / wall, 1), "p50_ms": round(float(np.percentile(ms, 50)), 2),
            "p95_ms": round(float(np.percentile(ms, 95)), 2), "p99_ms": round(float(np.percentile(ms, 99)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    random.seed(0)
    res = {"machine": a.label or f"{platform.processor() or platform.machine()}, {os.cpu_count()} CPUs", "single": [], "batch32": []}
    for conc in (1, 8, 32):
        r = run(a.url, "/v1/predict", lambda: {"text": random.choice(UTTS)}, a.n, conc)
        res["single"].append(r)
        print("single", r, flush=True)
    for conc in (1, 8):
        r = run(a.url, "/v1/predict/batch", lambda: {"texts": random.choices(UTTS, k=32)}, a.n // 8, conc)
        r["utterances_per_s"] = round(r["rps"] * 32, 1)
        res["batch32"].append(r)
        print("batch32", r, flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
