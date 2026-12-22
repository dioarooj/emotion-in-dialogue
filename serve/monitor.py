"""Label-shift and confidence monitoring over a sliding window of predictions.

A deployed emotion classifier never sees gold labels, so it cannot measure its
own accuracy. What it can watch is whether its *inputs and outputs* still look
like the data it was validated on:

* PSI (population stability index) between the predicted-label distribution in
  the last `window` requests and the reference distribution from validation;
* mean top-class confidence compared with the reference;
* share of out-of-vocabulary tokens (a cheap input-side signal).

The alert fires when the window is full and PSI exceeds `psi_alert`, the mean
confidence falls more than `conf_drop` below the reference, or the OOV share
rises more than `oov_rise` above the reference. PSI > 0.2 is the
usual rule of thumb for a significant shift; serve/drift_experiment.py measures
how these thresholds behave on in-domain and shifted traffic.
"""
from __future__ import annotations

from collections import deque

import numpy as np


def psi(p: np.ndarray, q: np.ndarray, eps: float = 1e-3) -> float:
    p = np.clip(np.asarray(p, float), eps, None)
    q = np.clip(np.asarray(q, float), eps, None)
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((p - q) * np.log(p / q)))


class DriftMonitor:
    def __init__(self, ref_dist, ref_conf: float, n_labels: int, window: int = 500,
                 psi_alert: float = 0.2, conf_drop: float = 0.08, ref_oov: float = 0.0,
                 oov_rise: float = 0.03):
        self.ref = np.asarray(ref_dist, float)
        self.ref_conf = ref_conf
        self.k = n_labels
        self.window = window
        self.psi_alert = psi_alert
        self.conf_drop = conf_drop
        self.ref_oov = ref_oov
        self.oov_rise = oov_rise
        self.labels: deque[int] = deque(maxlen=window)
        self.conf: deque[float] = deque(maxlen=window)
        self.oov: deque[float] = deque(maxlen=window)
        self.seen = 0

    def update(self, label: int, confidence: float, oov: float = 0.0) -> None:
        self.labels.append(int(label))
        self.conf.append(float(confidence))
        self.oov.append(float(oov))
        self.seen += 1

    def state(self) -> dict:
        n = len(self.labels)
        if n == 0:
            return {"n": 0, "full": False, "psi": None, "mean_confidence": None, "oov_rate": None,
                    "signals": {"labels": False, "confidence": False, "vocabulary": False},
                    "alert": False, "reasons": []}
        dist = np.bincount(np.fromiter(self.labels, int), minlength=self.k) / n
        s = psi(dist, self.ref)
        mc = float(np.mean(self.conf))
        oov = float(np.mean(self.oov))
        full = n >= self.window
        sig = {"labels": full and s > self.psi_alert,
               "confidence": full and mc < self.ref_conf - self.conf_drop,
               "vocabulary": full and oov > self.ref_oov + self.oov_rise}
        reasons = []
        if sig["labels"]:
            reasons.append(f"label distribution shifted (PSI {s:.2f} > {self.psi_alert})")
        if sig["confidence"]:
            reasons.append(f"confidence dropped ({mc:.2f} vs reference {self.ref_conf:.2f})")
        if sig["vocabulary"]:
            reasons.append(f"unknown words rose ({oov:.1%} vs reference {self.ref_oov:.1%})")
        return {"n": n, "full": full, "psi": round(s, 4), "mean_confidence": round(mc, 4),
                "oov_rate": round(oov, 4),
                "label_distribution": [round(float(x), 4) for x in dist],
                "signals": sig, "alert": any(sig.values()), "reasons": reasons}
