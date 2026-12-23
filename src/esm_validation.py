"""Run the lagged panel regression on published experience-sampling mood data.

Data: Kossakowski, Groot, Haslbeck, Borsboom & Wichers (2017), "Data from
'Critical Slowing Down as a Personalized Early Warning Signal for
Depression'", Journal of Open Psychology Data 5(1), doi:10.5334/jopd.29.
One person rated their mood up to ten times a day; 238 days have data. The copy
used here ships with the CRAN package mgm (``symptom_data``) and is fetched
from a pinned commit and checked against its SHA-256 hash.

Panel layout: the unit is the study day and the time index is the beep
number within the day, so lags never cross the night. A missed beep gives a
missing lag (Stata ``L.`` semantics) and that row is dropped.

    python -m src.esm_validation
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .lagged_panel import lagged_regressions

URL = ("https://raw.githubusercontent.com/cran/mgm/"
       "a3600a6535de40bb174177d5e5f9526f24f04a5b/data/symptom_data.RData")
SHA256 = "0d671c6cdb03424d8c85fa5818dff43d3eb91a854ba2a87ca03f065b0381298a"
CACHE = Path("data/raw/symptom_data.RData")
OUT = Path("results/esm_validation")
MOODS = {
    "mood_cheerf": "cheerful", "mood_enthus": "enthusiastic", "mood_relaxed": "relaxed",
    "mood_satisfi": "satisfied", "mood_down": "down", "mood_irritat": "irritated",
}


def load_raw(cache: Path = CACHE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All 48 items and the prompt times, after checking the pinned hash."""
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, cache)
    if hashlib.sha256(cache.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{cache} does not match the pinned data file")
    import rdata  # only needed for this script

    raw = rdata.read_rda(str(cache))["symptom_data"]
    return raw["data"].reset_index(drop=True), raw["data_time"].reset_index(drop=True)


def load(cache: Path = CACHE) -> pd.DataFrame:
    data, times = load_raw(cache)
    panel = pd.DataFrame({
        "day": pd.factorize(times["date"])[0],
        "beep": times["beepno"].astype(int),
        **{name: data[column].astype(float) for column, name in MOODS.items()},
    })
    return panel


def main() -> None:
    panel = load()
    variables = list(MOODS.values())
    links = lagged_regressions(panel, "day", "beep", variables, tau=1)
    OUT.mkdir(parents=True, exist_ok=True)
    links.to_csv(OUT / "esm_lag1_links.csv", index=False, float_format="%.10g",
                 lineterminator="\n")
    inertia = links[links.source == links.target].set_index("source")
    summary = {
        "data": "Kossakowski et al. (2017) JOPD 5(1), doi:10.5334/jopd.29",
        "file_sha256": SHA256,
        "prompts": len(panel), "days": int(panel.day.nunique()),
        "lagged_observations": int(links.observations.iloc[0]),
        "clusters": int(links.clusters.iloc[0]),
        "coefficients": len(links), "q_below_05": int((links.q <= .05).sum()),
        "inertia_beta": {k: round(float(v), 4) for k, v in inertia.beta.items()},
        "inertia_q": {k: float(f"{v:.3g}") for k, v in inertia.q.items()},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
