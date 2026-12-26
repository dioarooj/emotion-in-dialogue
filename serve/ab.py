"""A/B testing for the emotion service: assignment, decision policies and statistics.

Assignment is by unit (a user or a conversation), not by request: the same unit
always gets the same variant, so one conversation never mixes two behaviours.
That also means requests are not independent, so every test here works on
per-unit sums (the delta method for a ratio metric) instead of treating each
request as its own sample.

Statistics
  ratio_stats       mean and delta-method variance of sum(y) / sum(n) over units
  z_test            fixed-horizon two-sided test, to be read once at the planned size
  msprt             mixture sequential probability ratio test (Johari et al., 2017):
                    an always-valid test that may be checked after every request
  srm_p             sample-ratio mismatch: is the traffic split what was configured?
  sample_size       units per arm for a given effect, with the clustering included

Only the standard library and numpy, so the service image stays small.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np


# ------------------------------------------------------------------ assignment

def bucket(unit_id: str, experiment: str) -> float:
    """Deterministic position in [0, 1) for a unit in an experiment."""
    h = hashlib.sha256(f"{experiment}:{unit_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def assign(unit_id: str, experiment: str, split: float = 0.5) -> str:
    """'A' or 'B'; split is the share of units that get B."""
    return "B" if bucket(unit_id, experiment) < split else "A"


def decide(probs: np.ndarray, variant: str, neutral_threshold: float) -> np.ndarray:
    """A: the most likely label. B: neutral only when P(neutral) >= threshold,
    otherwise the most likely emotion, so the listener reacts to emotions more often."""
    probs = np.atleast_2d(probs)
    if variant == "A":
        return probs.argmax(1)
    return np.where(probs[:, 0] >= neutral_threshold, 0, probs[:, 1:].argmax(1) + 1)


# ------------------------------------------------------------------ statistics

def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF by bisection (accurate to 1e-10; used rarely)."""
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 1 - norm_sf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def ratio_stats(sum_y, sum_n, sum_yy, sum_yn, sum_nn, units):
    """Mean R = sum_y / sum_n and its delta-method variance from per-unit sums.

    Inputs are totals over units of y_i, n_i, y_i^2, y_i n_i and n_i^2, where y_i
    is the unit's number of successes and n_i its number of requests. Works on
    numpy arrays, so a whole sequence of interim looks is computed at once.
    """
    m = np.asarray(units, float)
    sum_n = np.asarray(sum_n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = sum_y / sum_n
        nbar = sum_n / m
        var_y = (sum_yy - sum_y ** 2 / m) / (m - 1)
        var_n = (sum_nn - sum_n ** 2 / m) / (m - 1)
        cov = (sum_yn - sum_y * sum_n / m) / (m - 1)
        var_r = (var_y - 2 * r * cov + r ** 2 * var_n) / (m * nbar ** 2)
    return r, var_r


def z_test(r_a, v_a, r_b, v_b) -> tuple[float, float]:
    """Difference B - A and its two-sided p-value."""
    d = r_b - r_a
    z = d / math.sqrt(v_a + v_b)
    return d, 2 * norm_sf(abs(z))


def msprt_lambda(diff, var, tau: float):
    """Mixture likelihood ratio with a N(0, tau^2) prior on the true difference.
    Reject 'no difference' as soon as it reaches 1 / alpha."""
    var = np.asarray(var, float)
    return np.sqrt(var / (var + tau ** 2)) * np.exp(tau ** 2 * np.asarray(diff) ** 2 / (2 * var * (var + tau ** 2)))


def srm_p(n_a: int, n_b: int, split: float = 0.5) -> float:
    """Chi-square test (1 df) that the observed split matches the configured one."""
    n = n_a + n_b
    if n == 0:
        return 1.0
    e_b, e_a = n * split, n * (1 - split)
    chi2 = (n_a - e_a) ** 2 / e_a + (n_b - e_b) ** 2 / e_b
    return math.erfc(math.sqrt(chi2 / 2))


def sample_size(p: float, mde: float, design_effect: float = 1.0, alpha: float = 0.05,
                power: float = 0.8, requests_per_unit: float = 1.0) -> int:
    """Units per arm to detect an absolute change of `mde` in a success rate p."""
    z = norm_ppf(1 - alpha / 2) + norm_ppf(power)
    n_requests = 2 * z ** 2 * p * (1 - p) / mde ** 2 * design_effect
    return math.ceil(n_requests / requests_per_unit)


# ------------------------------------------------------------------ live experiment

@dataclass
class Arm:
    units: dict = field(default_factory=dict)  # unit -> [successes, requests]
    requests: int = 0

    def add(self, unit: str, success: bool) -> None:
        y, n = self.units.get(unit, (0, 0))
        self.units[unit] = (y + int(success), n + 1)
        self.requests += 1

    def stats(self):
        if len(self.units) < 2:
            return None
        a = np.array(list(self.units.values()), float)
        y, n = a[:, 0], a[:, 1]
        r, v = ratio_stats(y.sum(), n.sum(), (y * y).sum(), (y * n).sum(), (n * n).sum(), len(a))
        return float(r), float(v)


@dataclass
class Experiment:
    """In-memory experiment state for the service: outcomes come from /v1/feedback."""
    name: str
    split: float = 0.5
    neutral_threshold: float = 0.6
    tau: float = 0.02
    alpha: float = 0.05
    assigned: dict = field(default_factory=lambda: {"A": set(), "B": set()})
    arms: dict = field(default_factory=lambda: {"A": Arm(), "B": Arm()})
    stopped_at: int | None = None

    def variant(self, unit: str) -> str:
        v = assign(unit, self.name, self.split)
        self.assigned[v].add(unit)
        return v

    def feedback(self, unit: str, correct: bool) -> None:
        self.arms[assign(unit, self.name, self.split)].add(unit, correct)
        if self.stopped_at is None and self.decision()["msprt_reject"]:
            self.stopped_at = self.arms["A"].requests + self.arms["B"].requests

    def decision(self) -> dict:
        a, b = self.arms["A"].stats(), self.arms["B"].stats()
        out = {"experiment": self.name, "units": {k: len(v) for k, v in self.assigned.items()},
               "feedback": {k: arm.requests for k, arm in self.arms.items()},
               "srm_p": srm_p(len(self.assigned["A"]), len(self.assigned["B"]), self.split),
               "msprt_reject": False}
        if a and b and a[1] + b[1] > 0:
            diff, p = z_test(a[0], a[1], b[0], b[1])
            lam = float(msprt_lambda(diff, a[1] + b[1], self.tau))
            out.update({"rate": {"A": a[0], "B": b[0]}, "difference": diff, "z_test_p": p,
                        "msprt_lambda": lam, "msprt_reject": lam >= 1 / self.alpha})
        out["stopped_at_feedback"] = self.stopped_at
        return out
