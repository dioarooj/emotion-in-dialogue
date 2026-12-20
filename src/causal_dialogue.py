"""Exploratory lagged dependence in dialogue emotion scores; dioarooj."""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .lagged_panel import lagged_regressions

EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
PROBABILITIES = ["p_neutral", *[f"p_{e}" for e in EMOTIONS]]
VARIABLES = [f"lr_{e}" for e in EMOTIONS]
KEYS = ["dialog_id", "turn"]
DEFAULT_INPUT = Path("results/predictions/onnx-q8_ctx2_test-dailydialog.csv")
DEFAULT_OUTPUT = Path("results/causal/run")


def validate_and_transform(raw: pd.DataFrame) -> pd.DataFrame:
    """Check panel integrity and use additive log-ratios against neutral."""
    required = KEYS + PROBABILITIES
    absent = set(required) - set(raw.columns)
    if absent:
        raise ValueError(f"Missing columns: {sorted(absent)}")
    df = raw[required].apply(pd.to_numeric, errors="raise").copy()
    if df.empty or not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Input must be nonempty and contain finite numeric values")
    for col in KEYS:
        if (df[col] < 0).any() or (df[col] % 1 != 0).any():
            raise ValueError(f"{col} must contain nonnegative integers")
        df[col] = df[col].astype("int64")
    if df.duplicated(KEYS).any():
        raise ValueError("Duplicate dialog_id/turn")
    df = df.sort_values(KEYS).reset_index(drop=True)
    for _, group in df.groupby("dialog_id", sort=False):
        if not np.array_equal(group["turn"].to_numpy(), np.arange(len(group))):
            raise ValueError("Each dialogue must have contiguous zero-based turns")
    p = df[PROBABILITIES].to_numpy(dtype=float)
    if ((p < 0) | (p > 1)).any() or not np.allclose(
        p.sum(axis=1), 1.0, atol=1e-4, rtol=0
    ):
        raise ValueError("Probabilities must be in [0,1] and sum to one (within rounding)")
    # The seven probabilities have an exact compositional constraint. Dropping
    # neutral as a separate variable and using it as a reference avoids that
    # deterministic linear dependence. Clip only to handle rounded zeros.
    p = np.maximum(p, 1e-5)
    df[VARIABLES] = np.log(p[:, 1:] / p[:, [0]])
    return df


def split_panels(df: pd.DataFrame, tau_max: int, seed: int):
    """Split entire dialogues and use a conservative PCMCI 2*tau cutoff."""
    if tau_max < 1:
        raise ValueError("tau_max must be positive")
    lengths = df.groupby("dialog_id").size()
    ids = lengths[lengths >= 2 * tau_max + 1].index.to_numpy()
    if len(ids) < 10:
        raise ValueError("Need at least ten eligible dialogues")
    rng = np.random.default_rng(seed)
    ids = rng.permutation(ids)
    n_holdout = max(1, int(np.ceil(0.30 * len(ids))))
    holdout = df[df.dialog_id.isin(ids[:n_holdout])].copy()
    discovery = df[df.dialog_id.isin(ids[n_holdout:])].copy()
    return discovery, holdout


def panel_arrays(df: pd.DataFrame) -> dict[int, np.ndarray]:
    """Each dialogue is an independent array; no fake cross-dialogue lags."""
    return {
        int(key): part.sort_values("turn")[VARIABLES].to_numpy(dtype=float)
        for key, part in df.groupby("dialog_id", sort=True)
    }


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjustment across all tested lagged links."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or len(p) == 0 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected finite p-values in [0,1]")
    order = np.argsort(p)
    ranks = np.arange(1, len(p) + 1)
    corrected = np.minimum.accumulate((p[order] * len(p) / ranks)[::-1])[::-1]
    result = np.empty_like(p)
    result[order] = np.minimum(corrected, 1.0)
    return result


def discover(df: pd.DataFrame, tau_max: int, pc_alpha: float, alpha: float) -> pd.DataFrame:
    """Run PCMCI with analytic partial correlation on the discovery dialogues."""
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    arrays = panel_arrays(df)
    data = pp.DataFrame(
        data=arrays, analysis_mode="multiple", var_names=VARIABLES,
    )
    pcmci = PCMCI(dataframe=data, cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    result = pcmci.run_pcmci(
        tau_min=1, tau_max=tau_max, pc_alpha=pc_alpha,
        alpha_level=alpha, fdr_method="none",
    )
    rows = []
    for i, source in enumerate(VARIABLES):
        for j, target in enumerate(VARIABLES):
            for lag in range(1, tau_max + 1):
                rows.append({
                    "source": source, "target": target, "lag": lag,
                    "mci_partial_r": float(result["val_matrix"][i, j, lag]),
                    "pcmci_p": float(result["p_matrix"][i, j, lag]),
                })
    links = pd.DataFrame(rows)
    if not np.isfinite(links.mci_partial_r).all():
        raise ValueError("Nonfinite PCMCI statistics; inspect input variation")
    links["pcmci_q"] = bh_adjust(links.pcmci_p.to_numpy())
    links["selected"] = links.pcmci_q <= alpha
    return links.sort_values(["pcmci_q", "source", "target", "lag"]).reset_index(drop=True)


def synthetic_predictions(seed: int = 42, dialogues: int = 120, turns: int = 18) -> pd.DataFrame:
    """Known lag-1 anger -> sadness effect in simulated log-ratio space."""
    rng = np.random.default_rng(seed)
    rows = []
    for dialog_id in range(dialogues):
        x = np.zeros((turns + 30, len(VARIABLES)))
        for t in range(1, len(x)):
            x[t] = 0.3 * x[t - 1] + rng.normal(size=len(VARIABLES))
            x[t, 4] += 0.8 * x[t - 1, 0]
        logits = np.column_stack([np.zeros(turns), x[30:]])
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        for turn, row in enumerate(p):
            rows.append([dialog_id, turn, *row])
    return pd.DataFrame(rows, columns=KEYS + PROBABILITIES)


def run(raw: pd.DataFrame, output: Path, tau_max: int, seed: int,
        pc_alpha: float, alpha: float, source: str) -> dict:
    df = validate_and_transform(raw)
    discovery, holdout = split_panels(df, tau_max, seed)
    if not (0 < pc_alpha < 1 and 0 < alpha < 1):
        raise ValueError("alpha and pc_alpha must be between zero and one")
    links = discover(discovery, tau_max, pc_alpha, alpha)
    output.mkdir(parents=True, exist_ok=True)
    links.to_csv(output / "pcmci_links.csv", index=False, float_format="%.10g")
    # Numeric modelling columns only, no original text.
    holdout[KEYS + VARIABLES].to_csv(output / "holdout.csv", index=False, float_format="%.12g")
    # Same data for the Stata version (stata/lagged_emotions.do).
    holdout[KEYS + VARIABLES].to_stata(output / "holdout.dta", write_index=False, version=118)
    # Held-out check with a different conditioning set: one lagged OLS per
    # target, standard errors clustered by dialogue (src/lagged_panel.py).
    held = lagged_regressions(holdout, "dialog_id", "turn", VARIABLES, tau_max,
                              min_time=2 * tau_max, alpha=alpha)
    held.to_csv(output / "holdout_links.csv", index=False, float_format="%.10g")
    compare(links, held, alpha).to_csv(output / "comparison.csv", index=False,
                                        float_format="%.10g")
    pd.concat([
        discovery[KEYS].assign(split="discovery"),
        holdout[KEYS].assign(split="holdout"),
    ]).groupby("dialog_id", as_index=False).agg(
        split=("split", "first"), turns=("turn", "size")
    ).to_csv(output / "dialogue_split.csv", index=False)
    canonical = df[KEYS + PROBABILITIES].to_csv(index=False, float_format="%.12g")
    info = {
        "source": source,
        "analytic_input_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        "versions": {p: version(p) for p in ["tigramite", "numpy", "pandas", "scipy"]},
        "seed": seed, "tau_max": tau_max, "pc_alpha": pc_alpha, "alpha": alpha,
        "variables": VARIABLES, "input_turns": len(df),
        "input_dialogues": int(df.dialog_id.nunique()),
        "discovery_dialogues": int(discovery.dialog_id.nunique()),
        "holdout_dialogues": int(holdout.dialog_id.nunique()),
        "discovery_turns": len(discovery), "holdout_turns": len(holdout),
        "excluded_turns": len(df) - len(discovery) - len(holdout),
        "excluded_dialogues": int(df.dialog_id.nunique() -
                                 discovery.dialog_id.nunique() - holdout.dialog_id.nunique()),
        "discovery_reference_turns": int(len(discovery) - 2 * tau_max * discovery.dialog_id.nunique()),
        "holdout_reference_turns": int(len(holdout) - 2 * tau_max * holdout.dialog_id.nunique()),
        "tested_links": len(links), "selected_links": int(links.selected.sum()),
        "holdout_significant_links": int((held.q <= alpha).sum()),
    }
    (output / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def compare(pcmci: pd.DataFrame, holdout: pd.DataFrame, alpha: float = .05) -> pd.DataFrame:
    """Join discovery and held-out links; flag same-sign links significant in both."""
    keys = ["source", "target", "lag"]
    merged = pcmci.merge(holdout, on=keys, how="outer", indicator=True,
                         suffixes=("", "_holdout"))
    if not merged["_merge"].eq("both").all():
        raise ValueError("Discovery and holdout must report exactly the same links")
    merged = merged.drop(columns="_merge")
    merged["same_sign"] = np.sign(merged.mci_partial_r) == np.sign(merged.beta)
    merged["replicated"] = (merged.pcmci_q <= alpha) & (merged.q <= alpha) & merged.same_sign
    return merged.sort_values(["pcmci_q", "source", "target", "lag"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tau-max", type=int, default=2)
    parser.add_argument("--pc-alpha", type=float, default=0.2)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--compare-stata", type=Path,
                        help="Join the CSV written by stata/lagged_emotions.do to existing results")
    args = parser.parse_args()
    if args.compare_stata:
        info = json.loads((args.out / "summary.json").read_text())
        stata = pd.read_csv(args.compare_stata).rename(columns={"stata_beta": "beta", "stata_q": "q"})
        compare(pd.read_csv(args.out / "pcmci_links.csv"), stata, info["alpha"]).to_csv(
            args.out / "stata_comparison.csv", index=False, float_format="%.10g")
        return
    raw = synthetic_predictions(args.seed) if args.synthetic else pd.read_csv(
        args.input, usecols=KEYS + PROBABILITIES
    )
    source = "synthetic" if args.synthetic else str(args.input)
    print(json.dumps(run(raw, args.out, args.tau_max, args.seed,
                         args.pc_alpha, args.alpha, source), indent=2))


if __name__ == "__main__":
    main()
