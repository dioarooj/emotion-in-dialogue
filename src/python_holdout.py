"""Run from the repository root with python -m src.python_holdout."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from .causal_dialogue import KEYS, PROBABILITIES, VARIABLES, split_panels, validate_and_transform
from .lagged_panel import lagged_regressions

RENAME = {"beta": "python_beta", "se": "clustered_se", "ci_low": "low95", "ci_high": "high95"}
COLUMNS = ["source", "target", "lag", "python_beta", "clustered_se", "low95", "high95", "p",
           "observations", "clusters", "q"]


def main():
    directory = Path("results/causal")
    meta = json.loads((directory / "summary.json").read_text())
    df = validate_and_transform(pd.read_csv(meta["source"], usecols=KEYS + PROBABILITIES))
    canonical = df[KEYS + PROBABILITIES].to_csv(index=False, float_format="%.12g", lineterminator="\n")
    if hashlib.sha256(canonical.encode()).hexdigest() != meta["analytic_input_sha256"]:
        raise ValueError("Prediction input differs from recorded discovery run")

    tau = meta["tau_max"]
    _, holdout = split_panels(df, tau, meta["seed"])
    # Lags are built within conversations before the initial 2*tau turns are dropped.
    results = lagged_regressions(holdout, "dialog_id", "turn", VARIABLES, tau, min_time=2 * tau)
    results = results.rename(columns=RENAME)[COLUMNS]
    if (results.observations.iloc[0], results.clusters.iloc[0]) != (
            meta["holdout_reference_turns"], meta["holdout_dialogues"]):
        raise ValueError("Unexpected holdout dimensions")
    # Keep the original row order: target, then source, then lag.
    order = {v: i for i, v in enumerate(VARIABLES)}
    results = results.sort_values(["target", "source", "lag"],
                                  key=lambda c: c.map(order) if c.name != "lag" else c)
    results = results.merge(pd.read_csv(directory / "pcmci_links.csv"),
                            on=["source", "target", "lag"], validate="one_to_one")
    if len(results) != meta["tested_links"]:
        raise ValueError("Incomplete discovery match")
    results["same_direction_significant"] = (
        (results.q <= meta["alpha"]) & (results.pcmci_q <= meta["alpha"])
        & (results.python_beta * results.mci_partial_r > 0)
    )
    results.to_csv(directory / "python_holdout.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
