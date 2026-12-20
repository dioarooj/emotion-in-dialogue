"""Lagged panel regressions with clustered standard errors.

Python implementation of stata/lagged_emotions.do. For each target variable it
fits one pooled OLS regression on lags 1..tau of every variable, with standard
errors clustered by panel unit. The estimator is the same as Stata's

    xtset unit time
    regress y L(1/tau).(x1 x2 ...), vce(cluster unit)

* Lags follow Stata's ``L.`` operator: the lag-k value of a row is the value
  observed at ``time - k`` in the same unit, and is missing when that time
  point was not observed. Lags never cross units.
* Rows with any missing lag are dropped (Stata's casewise deletion).
* Clustered covariance uses Stata's CR1 small-sample factor
  ``G/(G-1) * (N-1)/(N-K)`` and t-tests with ``G-1`` degrees of freedom.
* Benjamini-Hochberg q-values are computed over every reported coefficient.

Run as a script on any CSV or Stata .dta panel:

    python -m src.lagged_panel data.csv out.csv --unit dialog_id --time turn \
        --variables lr_anger lr_joy --tau 2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import false_discovery_control

COLUMNS = ["source", "target", "lag", "beta", "se", "t", "p", "ci_low", "ci_high",
           "observations", "clusters", "q"]


def lag_name(variable: str, lag: int) -> str:
    return f"l{lag}_{variable}"


def add_lags(df: pd.DataFrame, unit: str, time: str, variables: list[str], tau: int) -> pd.DataFrame:
    """Add lag columns using Stata ``L.`` semantics (time-indexed, gaps -> NaN)."""
    if tau < 1:
        raise ValueError("tau must be a positive integer")
    missing = {unit, time, *variables} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.duplicated([unit, time]).any():
        raise ValueError(f"{unit}/{time} must uniquely identify rows")
    times = df[time].to_numpy()
    if not np.all(np.isfinite(times)) or np.any(times % 1 != 0):
        raise ValueError(f"{time} must contain integers")
    out = df.sort_values([unit, time]).reset_index(drop=True)
    indexed = out.set_index([unit, time])[variables]
    for lag in range(1, tau + 1):
        shifted = indexed.copy()
        shifted.index = pd.MultiIndex.from_arrays(
            [shifted.index.get_level_values(0), shifted.index.get_level_values(1) + lag])
        looked_up = shifted.reindex(pd.MultiIndex.from_frame(out[[unit, time]]))
        for variable in variables:
            out[lag_name(variable, lag)] = looked_up[variable].to_numpy()
    return out


def clustered_ols(y: np.ndarray, x: np.ndarray, groups: np.ndarray):
    """OLS with Stata ``vce(cluster)`` covariance. ``x`` must include a constant."""
    fit = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)
    return fit


def lagged_regressions(df: pd.DataFrame, unit: str, time: str, variables: list[str], tau: int,
                       min_time: int | None = None, min_clusters: int = 30,
                       alpha: float = .05) -> pd.DataFrame:
    """Fit one lagged regression per target and return a tidy coefficient table.

    ``min_time`` drops rows with ``time < min_time`` *after* lags were built,
    as the dialogue analysis does with ``2 * tau``.
    """
    if df[variables].isna().any().any():
        raise ValueError("Variables must not contain missing values")
    data = add_lags(df, unit, time, variables, tau)
    predictors = [lag_name(v, k) for v in variables for k in range(1, tau + 1)]
    if min_time is not None:
        data = data[data[time] >= min_time]
    data = data.dropna(subset=predictors)
    groups = pd.factorize(data[unit])[0]
    n_clusters = len(np.unique(groups))
    if n_clusters < min_clusters:
        raise ValueError(f"At least {min_clusters} clusters required, found {n_clusters}")
    x = np.column_stack([data[predictors].to_numpy(float), np.ones(len(data))])
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("Rank-deficient lagged design")
    rows = []
    for target in variables:
        fit = clustered_ols(data[target].to_numpy(float), x, groups)
        ci = fit.conf_int(alpha)
        for i, name in enumerate(predictors):
            se = fit.bse[i]
            if not np.isfinite(se) or se <= 0:
                raise ValueError(f"Invalid clustered standard error for {name}")
            source = name.split("_", 1)[1]
            lag = int(name.split("_", 1)[0][1:])
            rows.append([source, target, lag, fit.params[i], se, fit.tvalues[i], fit.pvalues[i],
                         ci[i, 0], ci[i, 1], len(data), n_clusters])
    links = pd.DataFrame(rows, columns=COLUMNS[:-1])
    links["q"] = false_discovery_control(links.p.to_numpy(), method="bh")
    return links.sort_values(["q", "source", "target", "lag"]).reset_index(drop=True)


def read_panel(path: Path) -> pd.DataFrame:
    return pd.read_stata(path) if path.suffix.lower() == ".dta" else pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input", type=Path, help="CSV or .dta panel")
    parser.add_argument("output", type=Path, help="CSV coefficient table")
    parser.add_argument("--unit", default="dialog_id")
    parser.add_argument("--time", default="turn")
    parser.add_argument("--variables", nargs="+",
                        default=[f"lr_{e}" for e in
                                 ["anger", "disgust", "fear", "joy", "sadness", "surprise"]])
    parser.add_argument("--tau", type=int, default=2)
    parser.add_argument("--min-time", type=int, help="Default: 2*tau, matching PCMCI")
    parser.add_argument("--min-clusters", type=int, default=30)
    args = parser.parse_args()
    min_time = 2 * args.tau if args.min_time is None else args.min_time
    links = lagged_regressions(read_panel(args.input), args.unit, args.time, args.variables,
                               args.tau, min_time, args.min_clusters)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    links.to_csv(args.output, index=False, lineterminator="\n")
    print(f"Wrote {args.output} ({len(links)} coefficients)")


if __name__ == "__main__":
    main()
