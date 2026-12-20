# Causal time-series extension: Tigramite, Python and Stata

**Maintainer: dioarooj**

## Research question

Do classifier-derived emotional signals predict subsequent signals, after
conditioning on past emotion scores? The unit of time is an utterance, not
seconds. This is a new exploratory analysis of the existing DailyDialog test
predictions, not a new experiment on human participants.

The input is the repository's existing
[ONNX context-model predictions](../results/predictions/onnx-q8_ctx2_test-dailydialog.csv):
one row per turn with seven predicted probabilities, `dialog_id`, and `turn`.
No model retraining or upload of conversations is necessary.

## Reproduce

From the repository root, using Python 3.11 or newer (last run on 3.13):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-causal.txt
python -m src.esm_validation        # downloads the published mood data once
python -m unittest discover -s tests -p "test_[cl]*.py" -v
python -m src.causal_dialogue
```

Defaults: maximum lag 2 turns, PC-screening alpha .2, discovery FDR threshold
.05, seed 42. For a different lag length or seed, use a separate output
directory, e.g.:

```bash
python -m src.causal_dialogue --tau-max 1 --out results/causal/lag1
python -m src.causal_dialogue --synthetic --tau-max 1 --out results/causal/synthetic
```

Synthetic mode simulates six stationary latent log-ratios, including a known
positive anger-to-sadness lag-1 effect. It checks the workflow, not the
validity of the real-data graph.

## Method

1. Validate unique dialogue/turn keys, contiguous zero-based turn indices,
   finite probabilities, and probability sums (rounding tolerance 0.0001).
2. Transform each non-neutral probability into the additive log-ratio
   `lr_emotion = log(max(p_emotion, 1e-5) / max(p_neutral, 1e-5))`.
   This removes the exact sum-to-one constraint; positive coefficients refer
   to emotion relative to neutral, not raw probabilities.
3. Keep dialogues with at least `2*tau_max+1` turns. Randomly allocate whole
   eligible dialogues to discovery (70%, rounded down) or holdout (30%,
   rounded up). The split is deterministic and exportable.
4. Use Tigramite's multiple-dataset mode: each dialogue is a separate array.
   PCMCI with analytic partial correlation (ParCorr) tests lags 1 through
   the maximum lag; contemporaneous links are not tested. No lags cross
   dialogue boundaries. Apply Benjamini–Hochberg to **all** tested lagged
   pairs (including self-lags). The statistic is conditional partial r.
5. On the held-out dialogues, fit one lagged linear regression per target
   with all six log-ratios at every lag, an intercept, and standard errors
   clustered by dialogue ([src/lagged_panel.py](../src/lagged_panel.py)).
   Lags are built inside each dialogue before the first twice-max-lag turns
   are dropped, so no lag crosses a dialogue boundary. This checks whether
   discovery links keep their sign and significance with a different
   conditioning set; it is not the same test as PCMCI.

## Held-out lagged regressions (Python and Stata)

The held-out step is available in two implementations of the same model:

* **Python:** [src/lagged_panel.py](../src/lagged_panel.py), built on
  statsmodels. `python -m src.causal_dialogue` runs it automatically. This is
  the version covered by the test suite and used for the recorded results.
* **Stata:** [stata/lagged_emotions.do](../stata/lagged_emotions.do), for
  Stata 17+ (licensed installation, no user-written packages).

Both compute

```stata
xtset unit time
regress y L(1/tau).(x1 x2 ...), vce(cluster unit)
```

* Lags follow Stata's `L.` operator: a gap in the time index gives a missing
  lag and that row is dropped.
* Clustered standard errors use Stata's CR1 factor `G/(G-1) * (N-1)/(N-K)`
  and t-tests with `G-1` degrees of freedom. (linearmodels' `PanelOLS`
  applies a different small-sample factor, so its standard errors do not
  match Stata's; statsmodels' do.)
* Benjamini–Hochberg q-values cover every reported coefficient. At least 30
  clusters are required.

It also works on any CSV or `.dta` panel:

```bash
python -m src.lagged_panel results/causal/run/holdout.csv results/causal/run/holdout_links.csv \
    --unit dialog_id --time turn --tau 2
```

### Running the Stata version

`python -m src.causal_dialogue` also writes `holdout.dta` (Stata 118 format).
In Stata, from the repository root (the last argument must match the Python
maximum lag):

```stata
do stata/lagged_emotions.do "results/causal/run/holdout.dta" "results/causal/run/stata_links.csv" 2
```

Batch mode on Linux, then join the Stata estimates to the discovery links:

```bash
stata -b do stata/lagged_emotions.do results/causal/run/holdout.dta results/causal/run/stata_links.csv 2
python -m src.causal_dialogue --compare-stata results/causal/run/stata_links.csv
```

The do-file declares the panel with `xtset dialog_id turn`, builds lags with
`L.` before dropping the first twice-max-lag turns, runs `regress ...,
vce(cluster dialog_id)` per target, and writes coefficients, clustered SEs,
95% CIs, p-values, BH q-values, and sample and cluster counts. Its output
should match `holdout_links.csv` from the Python version.

### How it was validated

[tests/test_lagged_panel.py](../tests/test_lagged_panel.py) checks three things:

1. **Stata's own numbers.** On the Grunfeld investment panel (10 firms,
   200 firm-years), `regress invest mvalue kstock, vce(cluster company)` in
   Stata gives published coefficients, clustered SEs, t, p and 95% CIs (the
   reference output kept in the statsmodels test suite). The Python code
   reproduces all of them to a relative tolerance of 1e-6, with the same 9
   residual degrees of freedom.
2. **This repository's data.** On the 223 held-out DailyDialog dialogues
   (1,079 eligible turns) it reproduces the recorded
   [python_holdout.csv](../results/causal/python_holdout.csv) estimates, and
   an independent NumPy implementation of the CR1 formula, to 1e-9.
3. **Simulated panels** with known lag effects are recovered, lags skip gaps
   and never cross units, and bad panels (duplicate keys, missing values,
   fewer than 30 clusters) are rejected.

### Published mood data

[src/esm_validation.py](../src/esm_validation.py) runs the same regression on
openly published experience-sampling data: Kossakowski et al. (2017), *Data
from "Critical Slowing Down as a Personalized Early Warning Signal for
Depression"*, Journal of Open Psychology Data 5(1). One person rated their
mood up to ten times a day; the file is downloaded from a pinned copy and
checked by SHA-256. The panel unit is the day and the time index is the beep
within the day, so no lag crosses the night. Six mood items are used:
cheerful, enthusiastic, relaxed, satisfied, down, irritated (lag 1).

| Result | Value |
|---|---|
| Prompts / days | 1,476 / 238 |
| Rows with an observed previous beep | 876 (223 day clusters) |
| Coefficients with BH q ≤ .05 | 3 of 36 |
| Self-lag (inertia) of feeling down | β = 0.31, q = 5.9e-9 |
| Self-lag of feeling irritated | β = 0.27, q = 6.2e-7 |
| Cheerful → enthusiastic one beep later | β = 0.16, q = 0.029 |

All six self-lags are positive, as emotional-inertia research would predict;
the four positive moods do not pass the FDR threshold on their own. Full
table: [results/esm_validation/esm_lag1_links.csv](../results/esm_validation/esm_lag1_links.csv).
This is a single person, so day clusters are not independent people, and the
numbers describe this participant only.

## Output

| File (under `results/causal/run/`) | Contents |
|---|---|
| `summary.json` | Input fingerprint, versions, settings, counts |
| `dialogue_split.csv` | Discovery/holdout dialogue IDs and lengths |
| `pcmci_links.csv` | All directed lagged tests, partial r, p, q, selection |
| `holdout.csv` | Held-out numeric keys and six log-ratios |
| `holdout_links.csv` | Held-out lagged regressions, clustered SEs, q-values |
| `holdout.dta` | Same holdout data for the Stata do-file |
| `comparison.csv` | Discovery and holdout links joined; `replicated` flag |
| `stata_links.csv`, `stata_comparison.csv` | Stata output and its join (Stata version only) |

Generated working outputs are ignored by Git. A recorded discovery run is in
[results/causal/](../results/causal/README.md).

## Interpretation and limitations

- The context classifier reads the preceding two turns. Overlapping model
  inputs can create measured persistence even without persistence of true
  emotions. A no-context prediction run and annotated-emotion sensitivity
  analysis would distinguish these mechanisms.
- Topic, speaker identity, dialogue act, length, and shared neutral reference
  can confound associations. The pooled PCMCI model assumes comparable,
  approximately stationary dynamics across conversations; turns in short
  dialogues may violate that assumption. The analytic ParCorr p-values do
  not provide dialogue-cluster-robust inference, and BH control depends on
  valid p-values and dependence assumptions.
- The minimum length filter changes the population. Class imbalance,
  score miscalibration, and artificial flooring can affect estimates.
- Neither temporality, a conditional association, nor held-out sign agreement
  proves human-emotion causation. No interventions or adjustment for every
  latent common cause are available. Results are hypotheses for future work.

## References

- Runge et al. (2019), *Detecting and quantifying causal associations in
  large nonlinear time series datasets*, Science Advances.
  https://doi.org/10.1126/sciadv.aau4996
- [Tigramite documentation](https://jakobrunge.github.io/tigramite/)
- Kossakowski, J. J., Groot, P. C., Haslbeck, J. M. B., Borsboom, D., &
  Wichers, M. (2017). Data from "Critical Slowing Down as a Personalized
  Early Warning Signal for Depression". Journal of Open Psychology Data,
  5(1), 1. https://doi.org/10.5334/jopd.29
- Cameron, A. C., & Miller, D. L. (2015). A practitioner's guide to
  cluster-robust inference. Journal of Human Resources, 50(2), 317–372.
- [Stata xtset manual](https://www.stata.com/manuals/xtxtset.pdf)
- [Stata regress manual](https://www.stata.com/manuals/rregress.pdf)
  (cluster-robust variance formula)
