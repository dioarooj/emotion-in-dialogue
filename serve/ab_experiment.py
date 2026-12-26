"""Thousands of simulated A/B tests on replayed, labelled DailyDialog traffic.

    DAILYDIALOG_DIR=/path/to/dailydialog python -m serve.ab_experiment

The product question: should the listener react to emotions more often? Variant
B answers "neutral" only when the model is at least t sure (t = 0.5 or 0.6)
instead of taking the most likely label. Because the replayed traffic has gold
labels, the true effect of each variant on the share of correct replies is known
exactly, which shows how often each way of reading an A/B test gets it right.

Each simulated experiment draws conversations with replacement from the 1,000
test conversations (a conversation is one user), assigns each to A or B with
the service's hash assignment, and looks at the result every 25 conversations.

Compared readings
  naive z-test, once      requests treated as independent, read at the planned size
  clustered z-test, once  delta-method variance over conversations, read at the planned size
  clustered z-test, peek  the same test, stopping the first time p < 0.05
  mSPRT, peek             always-valid sequential test, stopping when it rejects

Writes results/serving/ab.json and results/figures/serving_ab.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.data import load
from .ab import assign, decide, msprt_lambda, norm_sf, ratio_stats, sample_size
from .textproc import Encoder

MODEL = Path("serve/model")
OUT = Path("results/serving")
FIG = Path("results/figures/serving_ab.png")
LOOK_EVERY = 25
ALPHA, TAU = 0.05, 0.02


def probabilities(texts):
    meta = json.loads((MODEL / "meta.json").read_text())
    enc = Encoder(json.loads((MODEL / "vocab.json").read_text()), meta["max_len"])
    sess = ort.InferenceSession(str(MODEL / "emotion_textcnn.onnx"), providers=["CPUExecutionProvider"])
    ids, _ = enc.batch(texts)
    z = np.concatenate([sess.run(None, {"token_ids": ids[i:i + 1024]})[0] for i in range(0, len(ids), 1024)])
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def per_conversation(df, correct):
    """Successes and requests per conversation."""
    g = df.assign(c=correct).groupby("dialog_id").c
    return g.sum().to_numpy(float), g.size().to_numpy(float)


def simulate(ya, yb, n, n_conv, reps, seed, experiment):
    """Returns per-experiment results for the four readings.

    ya, yb: per-conversation successes under A and B; n: requests per conversation.
    """
    rng = np.random.default_rng(seed)
    looks = np.arange(LOOK_EVERY, n_conv + 1, LOOK_EVERY)
    out = {k: [] for k in ("naive_once", "cluster_once", "cluster_peek", "msprt_peek")}
    stop = {"cluster_peek": [], "msprt_peek": []}
    for r in range(reps):
        idx = rng.integers(0, len(n), n_conv)
        arm = np.array([assign(f"{r}-{i}", experiment) for i in range(n_conv)]) == "B"
        y = np.where(arm, yb[idx], ya[idx])
        m = n[idx]
        res = {}
        for name, mask in (("A", ~arm), ("B", arm)):
            c = lambda v: np.cumsum(np.where(mask, v, 0.0))[looks - 1]
            units = np.cumsum(mask)[looks - 1]
            sy, sn = c(y), c(m)
            res[name] = ratio_stats(sy, sn, c(y * y), c(y * m), c(m * m), units) + (sy, sn)
        (ra, va, sya, sna), (rb, vb, syb, snb) = res["A"], res["B"]
        diff = rb - ra
        p_cluster = 2 * np.vectorize(norm_sf)(np.abs(diff) / np.sqrt(va + vb))
        naive_var = ra * (1 - ra) / sna + rb * (1 - rb) / snb
        p_naive = 2 * norm_sf(abs(diff[-1]) / np.sqrt(naive_var[-1]))
        lam = msprt_lambda(diff, va + vb, TAU)
        out["naive_once"].append((p_naive < ALPHA, np.sign(diff[-1])))
        out["cluster_once"].append((p_cluster[-1] < ALPHA, np.sign(diff[-1])))
        hit = np.flatnonzero(p_cluster < ALPHA)
        out["cluster_peek"].append((len(hit) > 0, np.sign(diff[hit[0]]) if len(hit) else 0))
        stop["cluster_peek"].append(looks[hit[0]] if len(hit) else n_conv)
        hit = np.flatnonzero(lam >= 1 / ALPHA)
        out["msprt_peek"].append((len(hit) > 0, np.sign(diff[hit[0]]) if len(hit) else 0))
        stop["msprt_peek"].append(looks[hit[0]] if len(hit) else n_conv)
    summary = {}
    for k, v in out.items():
        a = np.array(v, float)
        summary[k] = {"reject_rate": round(float(a[:, 0].mean()), 4),
                      "reject_says_b_better": round(float((a[:, 0] * (a[:, 1] > 0)).mean()), 4)}
        if k in stop:
            summary[k]["median_conversations_at_stop"] = int(np.median(stop[k]))
    return summary


def main(reps: int = 2000) -> dict:
    df = load("dailydialog", "test")
    p = probabilities(df.text.tolist())
    gold = df.label_id.to_numpy()
    emotional = gold > 0
    variants = {"A": decide(p, "A", 1.0), "B t=0.5": decide(p, "B", 0.5), "B t=0.6": decide(p, "B", 0.6)}
    truth = {k: {"correct": round(float((v == gold).mean()), 4),
                 "emotion_recall": round(float(((v == gold) & emotional).sum() / emotional.sum()), 4),
                 "says_emotion": round(float((v > 0).mean()), 4)} for k, v in variants.items()}

    ya, n = per_conversation(df, variants["A"] == gold)
    rate = ya.sum() / n.sum()
    # design effect: clustered variance / independent-request variance, from the replay itself
    _, v_cluster = ratio_stats(ya.sum(), n.sum(), (ya * ya).sum(), (ya * n).sum(), (n * n).sum(), len(n))
    deff = float(v_cluster / (rate * (1 - rate) / n.sum()))
    plan = {}
    for name in ("B t=0.5", "B t=0.6"):
        mde = abs(truth[name]["correct"] - truth["A"]["correct"])
        plan[name] = {"true_difference": round(truth[name]["correct"] - truth["A"]["correct"], 4),
                      "conversations_per_arm_if_independent": sample_size(rate, mde, 1.0, requests_per_unit=n.mean()),
                      "conversations_per_arm_clustered": sample_size(rate, mde, deff, requests_per_unit=n.mean())}
    n_conv = 2 * plan["B t=0.6"]["conversations_per_arm_clustered"]
    n_conv = int(np.ceil(n_conv / LOOK_EVERY) * LOOK_EVERY)

    sims = {"A/A (no true difference)": simulate(ya, ya, n, n_conv, reps, 1, "aa")}
    for name, seed in (("B t=0.6", 2), ("B t=0.5", 3)):
        yb, _ = per_conversation(df, variants[name] == gold)
        sims[f"A vs {name}"] = simulate(ya, yb, n, n_conv, reps, seed, "ab")
    # the sequential test pays for safe peeking with a longer run: give it three times the horizon
    long = {}
    for name, yb_name, seed in (("A/A (no true difference)", "A", 4), ("A vs B t=0.6", "B t=0.6", 5)):
        yb, _ = per_conversation(df, variants[yb_name] == gold)
        long[name] = simulate(ya, yb, n, 3 * n_conv, reps, seed, "long")["msprt_peek"]
    result = {"traffic": {"conversations": int(len(n)), "requests": int(n.sum()),
                          "requests_per_conversation": round(float(n.mean()), 2)},
              "truth": truth, "design_effect": round(deff, 3), "plan": plan,
              "simulation": {"experiments_per_scenario": reps, "conversations_per_experiment": n_conv,
                             "look_every_conversations": LOOK_EVERY, "alpha": ALPHA, "msprt_tau": TAU,
                             "results": sims,
                             "msprt_with_3x_horizon": long}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ab.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result)
    print(json.dumps(result, indent=2))
    return result


def plot(result) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sims = result["simulation"]["results"]
    readings = [("naive_once", "requests as independent,\nread once"), ("cluster_once", "by conversation,\nread once"),
                ("cluster_peek", "by conversation,\nstop at first p < 0.05"), ("msprt_peek", "sequential test (mSPRT),\nchecked every 25 conversations")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (scen, title, ref, ref_label) in zip(axes, [
            ("A/A (no true difference)", "False alarms: A against itself", ALPHA, "promised 5%"),
            ("A vs B t=0.6", "Power: B is 3 points worse", 0.8, "planned 80%")]):
        vals = [sims[scen][k]["reject_rate"] for k, _ in readings]
        bars = ax.barh(range(4), vals, color=["#8c959f", "#2a6fdb", "#d1662b", "#1a7f37"], height=0.6)
        for b, v in zip(bars, vals):
            ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.0%}", va="center", fontsize=9, color="#1f2328")
        ax.axvline(ref, color="#1f2328", ls="--", lw=1)
        ax.text(ref + 0.01, 3.45, ref_label, fontsize=8, color="#1f2328")
        ax.set_yticks(range(4), [l for _, l in readings], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.05)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("share of 2,000 simulated experiments that declare a difference", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150)


if __name__ == "__main__":
    main()
