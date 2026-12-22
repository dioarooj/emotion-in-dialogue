"""Does the service's drift monitor notice when traffic changes?

    DAILYDIALOG_DIR=/path/to/dailydialog python -m serve.drift_experiment

Replays labelled test data through the exported model and the same
DriftMonitor the service uses (no HTTP, same code path otherwise). Because the
replay has gold labels, it can show what the monitor cannot see in production:
how much real accuracy is lost when it raises an alert.

Scenarios (each repeated over 20 random orders):
  in-domain     DailyDialog test only: every alert is a false alarm
  domain shift  2,000 DailyDialog turns, then Reddit comments (GoEmotions test)
  gradual       the GoEmotions share rises linearly from 0 to 100% over 6,000 requests
  label shift   DailyDialog only, but emotional turns over-sampled to 50%
                (e.g. the service is moved to a support line)
Writes results/serving/drift.json and results/figures/serving_drift.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.metrics import f1_score

from src.data import load
from .monitor import DriftMonitor
from .textproc import Encoder

MODEL = Path("serve/model")
OUT = Path("results/serving")
REPS, SWITCH = 20, 2000


def scores(sess, enc, texts):
    ids, oov = enc.batch(texts)
    out = []
    for i in range(0, len(ids), 1024):
        z = sess.run(None, {"token_ids": ids[i:i + 1024]})[0]
        z = np.exp(z - z.max(1, keepdims=True))
        out.append(z / z.sum(1, keepdims=True))
    p = np.concatenate(out)
    return p.argmax(1), p.max(1), np.array(oov)


def run_stream(pred, conf, oov, meta, window, psi_alert=0.2, every=50):
    m = DriftMonitor(meta["reference"]["label_distribution"], meta["reference"]["mean_confidence"],
                     len(meta["labels"]), window=window, psi_alert=psi_alert,
                     ref_oov=meta["reference"]["oov_rate"])
    trace = []
    for i in range(len(pred)):
        m.update(pred[i], conf[i], oov[i])
        if (i + 1) % every == 0:
            s = m.state()
            trace.append((i + 1, s["psi"], s["mean_confidence"], s["oov_rate"],
                          {**s["signals"], "any": s["alert"]}))
    return trace


def window_f1(gold, pred, size=500, every=50):  # noqa: D103
    ids = list(range(1, 7))
    return [(i, f1_score(gold[i - size:i], pred[i - size:i], labels=ids, average="macro", zero_division=0))
            for i in range(size, len(gold) + 1, every)]


def main():
    meta = json.loads((MODEL / "meta.json").read_text())
    enc = Encoder(json.loads((MODEL / "vocab.json").read_text()), meta["max_len"])
    sess = ort.InferenceSession(str(MODEL / "emotion_textcnn.onnx"), providers=["CPUExecutionProvider"])
    dd, ge = load("dailydialog", "test"), load("goemotions", "test")
    P = {"dd": scores(sess, enc, dd["text"].tolist()), "ge": scores(sess, enc, ge["text"].tolist())}
    G = {"dd": dd["label_id"].values, "ge": ge["label_id"].values}
    rng = np.random.default_rng(0)

    def build(kind, n):
        if kind == "in-domain":
            src = [("dd", i) for i in rng.choice(len(G["dd"]), n, replace=False)]
        elif kind == "domain shift":
            src = [("dd", i) for i in rng.choice(len(G["dd"]), SWITCH, replace=False)] + \
                  [("ge", i) for i in rng.choice(len(G["ge"]), n - SWITCH, replace=False)]
        elif kind == "gradual":
            share = np.linspace(0, 1, n)
            src = [("ge", rng.integers(len(G["ge"]))) if rng.random() < s else ("dd", rng.integers(len(G["dd"])))
                   for s in share]
        elif kind == "label shift":
            emo = np.flatnonzero(G["dd"] != 0)
            neu = np.flatnonzero(G["dd"] == 0)
            src = [("dd", rng.choice(emo) if rng.random() < 0.5 else rng.choice(neu)) for _ in range(n)]
        cols = [np.array([P[d][j][i] for d, i in src]) for j in range(3)]
        gold = np.array([G[d][i] for d, i in src])
        return cols, gold

    res = {"model": meta["model"], "reference": meta["reference"], "reps": REPS, "scenarios": {}}
    examples = {}
    SIG = ("labels", "confidence", "vocabulary", "any")
    for kind in ("in-domain", "domain shift", "gradual", "label shift"):
        by_w = {}
        for window in (100, 250, 500, 1000):
            acc = {k: {"rate": [], "delay": [], "share": []} for k in SIG}
            for r in range(REPS):
                (pred, conf, oov), gold = build(kind, 6000)
                tr = run_stream(pred, conf, oov, meta, window)
                for k in SIG:
                    al = [(t[0], t[4][k]) for t in tr]
                    if kind in ("in-domain", "label shift"):
                        acc[k]["rate"].append(np.mean([a for i, a in al if i >= window]))
                    elif kind == "domain shift":
                        acc[k]["rate"].append(np.mean([a for i, a in al if window <= i <= SWITCH]))
                        after = [i for i, a in al if a and i > SWITCH]
                        acc[k]["delay"].append(after[0] - SWITCH if after else None)
                    else:
                        first = next((i for i, a in al if a), None)
                        acc[k]["share"].append(first / 6000 if first else None)
                if r == 0 and window == 250:
                    examples[kind] = {"trace": tr, "f1": window_f1(gold, pred)}
            row = {}
            for k in SIG:
                a, cell = acc[k], {}
                if a["rate"]:
                    cell["alert_share_of_checks"] = round(float(np.mean(a["rate"])), 4)
                if kind == "domain shift":
                    ok = [d for d in a["delay"] if d is not None]
                    cell["detected"] = f"{len(ok)}/{REPS}"
                    cell["median_delay_requests"] = float(np.median(ok)) if ok else None
                if kind == "gradual":
                    ok = [x for x in a["share"] if x is not None]
                    cell["detected"] = f"{len(ok)}/{REPS}"
                    cell["median_reddit_share_at_first_alert"] = round(float(np.median(ok)), 3) if ok else None
                row[k] = cell
            by_w[window] = row
        res["scenarios"][kind] = by_w
    # Size of the shift in each signal, over the whole test sets
    res["signal_levels"] = {}
    for d in ("dd", "ge"):
        pr, cf, ov = P[d]
        dist = np.bincount(pr, minlength=len(meta["labels"])) / len(pr)
        from .monitor import psi
        res["signal_levels"][{"dd": "dailydialog_test", "ge": "goemotions_test"}[d]] = {
            "psi": round(psi(dist, meta["reference"]["label_distribution"]), 4),
            "mean_confidence": round(float(cf.mean()), 4), "oov_rate": round(float(ov.mean()), 4),
            "macro_f1_emotions": round(float(f1_score(G[d], pr, labels=list(range(1, 7)), average="macro",
                                                      zero_division=0)), 4)}
    # What the alert means in accuracy terms (gold labels, not visible to the service)
    ex = examples["domain shift"]["f1"]  # window 500, gold labels
    res["macro_f1_emotions_window500"] = {
        "before_switch": round(float(np.mean([f for i, f in ex if i <= SWITCH])), 4),
        "after_switch": round(float(np.mean([f for i, f in ex if i >= SWITCH + 500])), 4)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "drift.json").write_text(json.dumps({**res, "examples": examples}, indent=1, default=float))
    print(json.dumps(res, indent=1))
    plot(examples, meta)


def plot(ex, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.4), dpi=150, sharex=True)
    tr = ex["domain shift"]["trace"]
    x = [t[0] for t in tr]
    ref = meta["reference"]
    panels = [(axes[0], [t[1] for t in tr], 0.2, "PSI of predicted labels", "alert threshold 0.2"),
              (axes[1], [t[3] * 100 for t in tr], (ref["oov_rate"] + 0.03) * 100, "unknown words (%)",
               "alert threshold"),]
    for ax, y, thr, lab, tl in panels:
        ax.plot(x, y, color=BLUE, lw=2)
        ax.axhline(thr, color=INK2, lw=1, ls="--")
        ax.text(x[-1], thr, tl + " ", va="bottom", ha="right", fontsize=8, color=INK2)
        ax.set_ylabel(lab, fontsize=9, color=INK)
    f1 = ex["domain shift"]["f1"]
    axes[2].plot([a for a, _ in f1], [b for _, b in f1], color=ORANGE, lw=2)
    axes[2].set_ylabel("true emotion macro-F1\n(gold labels, last 500)", fontsize=9, color=INK)
    axes[2].set_xlabel("requests", fontsize=9, color=INK)
    axes[2].set_ylim(0, None)
    for ax in axes:
        ax.axvline(SWITCH, color=INK, lw=1)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    axes[0].set_ylim(0, 0.45)
    axes[0].text(SWITCH + 60, 0.43, "traffic switches from DailyDialog to Reddit comments (GoEmotions)",
                 va="top", fontsize=8, color=INK)
    axes[0].set_title("Drift monitor on replayed traffic, window 250 (one of 20 random orders)",
                      fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/figures/serving_drift.png")


if __name__ == "__main__":
    main()
