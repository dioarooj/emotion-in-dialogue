"""Run from the repository root with python -m src.python_holdout."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, t

from .causal_dialogue import KEYS, PROBABILITIES, VARIABLES, split_panels, validate_and_transform


def main():
    directory = Path("results/causal")
    meta = json.loads((directory / "summary.json").read_text())
    df = validate_and_transform(pd.read_csv(meta["source"], usecols=KEYS + PROBABILITIES))
    canonical = df[KEYS + PROBABILITIES].to_csv(index=False, float_format="%.12g", lineterminator="\n")
    if hashlib.sha256(canonical.encode()).hexdigest() != meta["analytic_input_sha256"]:
        raise ValueError("Prediction input differs from recorded discovery run")

    tau = meta["tau_max"]
    _, holdout = split_panels(df, tau, meta["seed"])
    terms = [(v, k) for v in VARIABLES for k in range(1, tau + 1)]
    # Construct lags within conversations before excluding the initial turns.
    mask = holdout.turn >= 2 * tau
    panels = holdout.groupby("dialog_id")
    x = np.column_stack([panels[v].shift(k)[mask] for v, k in terms] + [np.ones(mask.sum())])
    ids = holdout.dialog_id[mask].values
    n, p = x.shape
    g = len(set(ids))
    if (n, g) != (meta["holdout_reference_turns"], meta["holdout_dialogues"]) or g < 30:
        raise ValueError("Unexpected holdout dimensions")
    if np.linalg.matrix_rank(x) != p:
        raise ValueError("Rank-deficient design")

    bread = np.linalg.inv(x.T @ x)
    rows = []
    for target in VARIABLES:
        y = holdout[target][mask].values
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        # CR1 finite-sample correction with one cluster per dialogue.
        scores = pd.DataFrame(x * (y - x @ beta)[:, None]).groupby(ids).sum().values
        se = np.sqrt(np.diag(bread @ scores.T @ scores @ bread) * g/(g-1) * (n-1)/(n-p))
        if not np.all(np.isfinite(se) & (se > 0)):
            raise ValueError("Invalid standard errors")
        for (source, lag), b, s in zip(terms, beta[:-1], se[:-1]):
            delta = t.ppf(.975, g-1) * s
            rows.append([source, target, lag, b, s, b-delta, b+delta, 2*t.sf(abs(b/s), g-1), n, g])

    columns = "source target lag python_beta clustered_se low95 high95 p observations clusters".split()
    results = pd.DataFrame(rows, columns=columns)
    results["q"] = false_discovery_control(results.p, method="bh")
    results = results.merge(pd.read_csv(directory / "pcmci_links.csv"),
                            on=["source", "target", "lag"], validate="one_to_one")
    if len(results) != len(rows) or len(rows) != meta["tested_links"]:
        raise ValueError("Incomplete discovery match")
    results["same_direction_significant"] = (
        (results.q <= meta["alpha"]) & (results.pcmci_q <= meta["alpha"])
        & (results.python_beta * results.mci_partial_r > 0)
    )
    results.to_csv(directory / "python_holdout.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
