"""Early-warning signals and mood forecasting on one person's mood diary.

Data: Kossakowski et al. (2017), the experience-sampling data behind
"Critical slowing down as a personalized early warning signal for
depression" (Wichers et al., 2016). One person, who was tapering an
antidepressant, rated their mood up to ten times a day for 238 days.
The same pinned file is used by ``src/esm_validation.py``.

Two questions, both answered with time-series methods only:

1. Early warning. Find the shift in negative affect from the data
   (least-squares change point with a block-permutation test), then ask
   whether the classic critical-slowing-down indicators rose *before* it:
   rolling lag-1 autocorrelation ("emotional inertia") and rolling variance
   of the detrended signal, trend measured by Kendall's tau. The tau is
   compared with surrogate series that keep the pre-shift autocorrelation
   and variance but have no trend (AR(1) null), and with a grid of window
   and detrending choices, because single settings are easy to cherry-pick.

2. Forecasting. Predict tomorrow's mean negative affect with a
   rolling-origin evaluation (every model is refit on the past only, one
   day at a time) and compare simple baselines with a lagged ridge model.

    python -m src.early_warning
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .esm_validation import CACHE, load_raw

OUT = Path("results/early_warning")
FIG = Path("results/figures/early_warning.png")

# Items are on different scales (some centred on 0, some 1..7), so each is
# z-scored before averaging.
NEGATIVE = ["mood_down", "mood_lonely", "mood_anxious", "mood_guilty",
            "mood_doubt", "mood_irritat", "mood_suspic"]
POSITIVE = ["mood_relaxed", "mood_satisfi", "mood_enthus", "mood_cheerf",
            "mood_strong"]


# ---------------------------------------------------------------- data

def build_series(cache: Path = CACHE) -> pd.DataFrame:
    """One row per answered prompt: date, beep, study day, NA and PA scores."""
    data, times = load_raw(cache)
    z = (data - data.mean()) / data.std(ddof=0)
    date = pd.to_datetime(times["date"].astype(str), format="%d/%m/%y")
    frame = pd.DataFrame({
        "date": date,
        "beep": times["beepno"].astype(int).to_numpy(),
        "na": z[NEGATIVE].mean(axis=1).to_numpy(),
        "pa": z[POSITIVE].mean(axis=1).to_numpy(),
    })
    frame["day"] = (frame.date - frame.date.min()).dt.days
    return frame.sort_values(["date", "beep"]).reset_index(drop=True)


def daily(frame: pd.DataFrame, column: str = "na") -> pd.Series:
    """Daily means on the calendar grid; days without prompts are NaN."""
    means = frame.groupby("day")[column].mean()
    return means.reindex(np.arange(means.index.max() + 1))


# ---------------------------------------------------------------- change point

def mean_shift(y: np.ndarray, min_size: int = 14) -> tuple[int, float]:
    """Best single split of y into two constant means (least squares).

    Returns the first index of the second segment and the size of the shift.
    """
    y = np.asarray(y, float)
    n = len(y)
    csum = np.concatenate([[0], np.cumsum(y)])
    total = csum[-1]
    best, best_k = -np.inf, None
    for k in range(min_size, n - min_size + 1):
        left, right = csum[k] / k, (total - csum[k]) / (n - k)
        gain = k * (n - k) / n * (left - right) ** 2  # between-segment SS
        if gain > best:
            best, best_k = gain, k
    shift = y[best_k:].mean() - y[:best_k].mean()
    return best_k, float(shift)


def shift_pvalue(y: np.ndarray, block: int = 7, n_perm: int = 2000,
                 min_size: int = 14, seed: int = 0) -> float:
    """Block-permutation p-value for the best split (keeps week-scale autocorrelation)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    k, observed = mean_shift(y, min_size)
    stat = abs(observed) * np.sqrt(k * (len(y) - k) / len(y))
    blocks = [y[i:i + block] for i in range(0, len(y), block)]
    hits = 0
    for _ in range(n_perm):
        z = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
        kz, sz = mean_shift(z, min_size)
        hits += abs(sz) * np.sqrt(kz * (len(z) - kz) / len(z)) >= stat
    return (hits + 1) / (n_perm + 1)


# ---------------------------------------------------------------- indicators

def gaussian_detrend(x: np.ndarray, t: np.ndarray, bandwidth: float) -> np.ndarray:
    """Residuals after a Gaussian kernel smoother in time (bandwidth in days)."""
    w = np.exp(-0.5 * ((t[:, None] - t[None, :]) / bandwidth) ** 2)
    trend = w @ x / w.sum(axis=1)
    return x - trend


def lag1_pairs(day: np.ndarray, beep: np.ndarray) -> np.ndarray:
    """Index i where prompt i+1 is the next beep on the same day."""
    return np.where((day[1:] == day[:-1]) & (beep[1:] == beep[:-1] + 1))[0]


@dataclass
class Indicators:
    end_day: np.ndarray  # last day of each rolling window
    ar1: np.ndarray
    variance: np.ndarray


def rolling_indicators(resid: np.ndarray, day: np.ndarray, beep: np.ndarray,
                       window_days: int) -> Indicators:
    """Lag-1 autocorrelation and variance in windows of ``window_days`` days.

    Autocorrelation uses only consecutive beeps within a day, so a night or a
    missed prompt never counts as a lag.
    """
    pairs = lag1_pairs(day, beep)
    ends, ar1, var = [], [], []
    for end in range(day.min() + window_days - 1, day.max() + 1):
        inside = (day > end - window_days) & (day <= end)
        if inside.sum() < 20:
            continue
        p = pairs[inside[pairs] & inside[pairs + 1]]
        if len(p) < 10:
            continue
        r = resid[inside]
        a, b = resid[p], resid[p + 1]
        ends.append(end)
        ar1.append(np.corrcoef(a, b)[0, 1])
        var.append(r.var())
    return Indicators(np.array(ends), np.array(ar1), np.array(var))


def kendall(ind: Indicators) -> dict[str, float]:
    return {"ar1": float(stats.kendalltau(ind.end_day, ind.ar1)[0]),
            "variance": float(stats.kendalltau(ind.end_day, ind.variance)[0])}


def ar1_surrogates(resid: np.ndarray, day: np.ndarray, beep: np.ndarray,
                   n: int, seed: int = 0) -> np.ndarray:
    """Trend-free surrogates with the same within-day AR(1) and variance."""
    rng = np.random.default_rng(seed)
    pairs = lag1_pairs(day, beep)
    phi = float(np.corrcoef(resid[pairs], resid[pairs + 1])[0, 1])
    sd = resid.std()
    out = np.empty((n, len(resid)))
    noise = rng.normal(size=(n, len(resid)))
    out[:, 0] = noise[:, 0] * sd
    consecutive = np.zeros(len(resid), bool)
    consecutive[pairs + 1] = True
    innov = sd * np.sqrt(1 - phi ** 2)
    for i in range(1, len(resid)):
        if consecutive[i]:
            out[:, i] = phi * out[:, i - 1] + innov * noise[:, i]
        else:  # new day or missed beep: start fresh from the stationary law
            out[:, i] = sd * noise[:, i]
    return out


def early_warning(frame: pd.DataFrame, end_day: int, window_frac: float = 0.5,
                  bandwidth: float = 10.0, n_surrogates: int = 500,
                  seed: int = 0, column: str = "na") -> dict:
    """Indicator trends on the period before ``end_day`` plus surrogate p-values."""
    pre = frame[frame.day < end_day]
    t, day, beep = pre.day.to_numpy(float), pre.day.to_numpy(), pre.beep.to_numpy()
    resid = gaussian_detrend(pre[column].to_numpy(), t, bandwidth)
    window = max(14, int(round(window_frac * end_day)))
    ind = rolling_indicators(resid, day, beep, window)
    observed = kendall(ind)
    null = {"ar1": [], "variance": []}
    for s in ar1_surrogates(resid, day, beep, n_surrogates, seed):
        tau = kendall(rolling_indicators(s, day, beep, window))
        for key in null:
            null[key].append(tau[key])
    pvals = {k: (np.sum(np.array(v) >= observed[k]) + 1) / (len(v) + 1)
             for k, v in null.items()}
    return {"window_days": window, "bandwidth_days": bandwidth,
            "tau": observed, "p_surrogate": {k: float(v) for k, v in pvals.items()},
            "indicators": ind}


# ---------------------------------------------------------------- forecasting

def lag_features(y: pd.Series, lags: int = 7) -> pd.DataFrame:
    """Lagged daily means (forward-filled over missing days) plus their rolling mean."""
    filled = y.ffill()
    cols = {f"lag{k}": filled.shift(k) for k in range(1, lags + 1)}
    cols["mean7"] = filled.shift(1).rolling(7, min_periods=1).mean()
    cols["mean28"] = filled.shift(1).rolling(28, min_periods=1).mean()
    cols["missing_yday"] = y.shift(1).isna().astype(float)
    return pd.DataFrame(cols)


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    mu, sd = x.mean(0), x.std(0) + 1e-9
    xs = (x - mu) / sd
    ym = y.mean()
    beta = np.linalg.solve(xs.T @ xs + alpha * np.eye(xs.shape[1]), xs.T @ (y - ym))
    return beta, mu, sd, ym


def rolling_origin(y: pd.Series, start: int = 60, alpha: float = 10.0,
                   lags: int = 7) -> pd.DataFrame:
    """One-day-ahead forecasts; each model only sees days before the target."""
    feats = lag_features(y, lags)
    filled = y.ffill()
    rows = []
    for t in range(start, len(y)):
        if np.isnan(y.iloc[t]):
            continue
        hist = y.iloc[:t].dropna()
        last = filled.iloc[t - 1]
        # AR(1) around the running mean, fitted on past consecutive days
        h = y.iloc[:t]
        ok = h.notna() & h.shift(1).notna()
        a, b = h.shift(1)[ok].to_numpy(), h[ok].to_numpy()
        phi = np.clip(np.polyfit(a - hist.mean(), b - hist.mean(), 1)[0], -1, 1) if len(a) > 5 else 0
        train = feats.iloc[lags:t].assign(y=y.iloc[lags:t]).dropna()
        beta, mu, sd, ym = ridge_fit(train.drop(columns="y").to_numpy(), train.y.to_numpy(), alpha)
        x_t = (feats.iloc[t].to_numpy() - mu) / sd
        rows.append({
            "day": t, "actual": y.iloc[t],
            "persistence": last,
            "mean_all": hist.mean(),
            "mean7": filled.iloc[max(0, t - 7):t].mean(),
            "ar1": hist.mean() + phi * (last - hist.mean()),
            "ridge": ym + x_t @ beta,
        })
    return pd.DataFrame(rows)


def paired_bootstrap(err_a: np.ndarray, err_b: np.ndarray, block: int = 7,
                     n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% CI of mean(|err_a|) - mean(|err_b|) with a moving-block bootstrap."""
    rng = np.random.default_rng(seed)
    d = np.abs(err_a) - np.abs(err_b)
    m = len(d)
    starts = np.arange(m - block + 1)
    reps = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, m // block + 1)])[:m]
        reps.append(d[idx].mean())
    return tuple(float(q) for q in np.percentile(reps, [2.5, 97.5]))


# ---------------------------------------------------------------- main

def main(n_surrogates: int = 500) -> dict:
    frame = build_series()
    na_daily = daily(frame, "na")
    observed_days = na_daily.dropna()
    k, shift = mean_shift(observed_days.to_numpy())
    p_shift = shift_pvalue(observed_days.to_numpy())
    shift_day = int(observed_days.index[k])
    shift_date = frame.date.min() + pd.Timedelta(days=shift_day)

    main_run = early_warning(frame, shift_day, n_surrogates=n_surrogates)
    pa_run = early_warning(frame, shift_day, n_surrogates=n_surrogates, column="pa")

    grid = []
    for frac in (0.25, 0.5, 0.75):
        for bw in (5.0, 10.0, 20.0):
            run = early_warning(frame, shift_day, frac, bw, n_surrogates=200)
            grid.append({"window_frac": frac, "bandwidth_days": bw,
                         "tau_ar1": round(run["tau"]["ar1"], 3),
                         "p_ar1": round(run["p_surrogate"]["ar1"], 3),
                         "tau_variance": round(run["tau"]["variance"], 3),
                         "p_variance": round(run["p_surrogate"]["variance"], 3)})
    grid = pd.DataFrame(grid)

    fc = rolling_origin(na_daily)
    models = ["persistence", "mean_all", "mean7", "ar1", "ridge"]
    mae = {m: float(np.mean(np.abs(fc[m] - fc.actual))) for m in models}
    best = min(models, key=mae.get)
    ci = paired_bootstrap((fc[best] - fc.actual).to_numpy(),
                          (fc.persistence - fc.actual).to_numpy())
    ci_mean = paired_bootstrap((fc[best] - fc.actual).to_numpy(),
                               (fc.mean_all - fc.actual).to_numpy())
    # does a high-NA day get flagged? top quintile of days, threshold from the past only
    thresh = [observed_days.loc[:d - 1].quantile(0.8) for d in fc.day]
    high = fc.actual.to_numpy() > np.array(thresh)
    from sklearn.metrics import roc_auc_score
    auc = {m: float(roc_auc_score(high, fc[m])) for m in models if m != "mean_all"}

    OUT.mkdir(parents=True, exist_ok=True)
    grid.to_csv(OUT / "sensitivity.csv", index=False, lineterminator="\n")
    fc.round(5).to_csv(OUT / "forecasts.csv", index=False, lineterminator="\n")
    summary = {
        "data": "Kossakowski et al. (2017) JOPD 5(1), doi:10.5334/jopd.29",
        "prompts": len(frame), "days_with_data": int(observed_days.size),
        "calendar_days": int(len(na_daily)),
        "change_point": {"study_day": shift_day, "date": str(shift_date.date()),
                         "na_shift_sd": round(shift, 3), "p_block_permutation": round(p_shift, 4)},
        "early_warning_na": {"window_days": main_run["window_days"],
                             "bandwidth_days": main_run["bandwidth_days"],
                             "kendall_tau": {k: round(v, 3) for k, v in main_run["tau"].items()},
                             "p_surrogate": {k: round(v, 4) for k, v in main_run["p_surrogate"].items()},
                             "surrogates": n_surrogates},
        "early_warning_pa": {"kendall_tau": {k: round(v, 3) for k, v in pa_run["tau"].items()},
                             "p_surrogate": {k: round(v, 4) for k, v in pa_run["p_surrogate"].items()}},
        "sensitivity_grid": {"settings": len(grid),
                             "ar1_tau_positive": int((grid.tau_ar1 > 0).sum()),
                             "ar1_p_below_05": int((grid.p_ar1 < .05).sum()),
                             "variance_tau_positive": int((grid.tau_variance > 0).sum()),
                             "variance_p_below_05": int((grid.p_variance < .05).sum())},
        "forecast": {"target": "next-day mean negative affect (z units)",
                     "evaluation": "rolling origin, refit daily, first target day 60",
                     "forecasts": len(fc),
                     "mae": {m: round(v, 4) for m, v in mae.items()},
                     "best": best,
                     "best_minus_persistence_mae_95ci": [round(c, 4) for c in ci],
                     "best_minus_running_mean_mae_95ci": [round(c, 4) for c in ci_mean],
                     "auc_high_na_day": {m: round(v, 3) for m, v in auc.items()},
                     "high_na_days": int(high.sum())},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(na_daily, shift_day, main_run, fc, best)
    print(json.dumps(summary, indent=2))
    return summary


def plot(na_daily, shift_day, run, fc, best) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, accent, second = "#1f2328", "#8c959f", "#2a6fdb", "#d1662b"
    fig, axes = plt.subplots(4, 1, figsize=(9, 9.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 1, 1, 1.3]})
    ax = axes[0]
    ax.plot(na_daily.index, na_daily, color=accent, lw=1.5)
    ax.axvline(shift_day, color=ink, lw=1, ls="--")
    ax.text(shift_day + 2, ax.get_ylim()[1] * 0.9, "detected shift", color=ink, fontsize=9, va="top")
    ax.set_ylabel("negative affect\n(daily mean, z)")
    ind = run["indicators"]
    tau, p = run["tau"], run["p_surrogate"]
    axes[1].plot(ind.end_day, ind.ar1, color=accent, lw=2)
    axes[1].set_ylabel("lag-1 autocorr.\n(inertia)")
    axes[1].set_title(f"Kendall tau {tau['ar1']:.2f}, surrogate p = {p['ar1']:.3f}", fontsize=9, loc="left", color=ink)
    axes[2].plot(ind.end_day, ind.variance, color=accent, lw=2)
    axes[2].set_ylabel("variance")
    axes[2].set_title(f"Kendall tau {tau['variance']:.2f}, surrogate p = {p['variance']:.3f}", fontsize=9, loc="left", color=ink)
    ax = axes[3]
    ax.plot(fc.day, fc.actual, color=muted, lw=1, label="actual")
    ax.plot(fc.day, fc[best], color=second, lw=2, label=f"{best} forecast")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_ylabel("next-day NA")
    ax.set_xlabel("study day (rolling windows end on the plotted day)")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#eaeef2", lw=0.8)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150)


if __name__ == "__main__":
    main()
