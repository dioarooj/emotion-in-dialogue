# Causal time-series extension: Tigramite × Stata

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

From the repository root, using Python 3.11 or 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-causal.txt
python -m unittest discover -s tests -p test_causal_dialogue.py -v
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
5. Export the held-out log-ratios as a Stata 118-format dataset. Stata
   separately estimates one full lagged linear regression per target with
   dialogue-clustered standard errors, all six predictors at each lag, and
   no cross-dialogue lags. This assesses directional reproducibility using
   an alternative conditioning set, not an identical PCMCI test.

## Stata analysis

Stata 17+ (licensed installation; no user-written packages needed). In Stata,
change to the root of this repository, then run:

```stata
do stata/lagged_emotions.do "results/causal/run/holdout.dta" "results/causal/run/stata_links.csv" 2
```

The final argument **must match** the Python maximum lag. For batch mode on
Linux (use your installed Stata executable name):

```bash
stata -b do stata/lagged_emotions.do results/causal/run/holdout.dta results/causal/run/stata_links.csv 2
python -m src.causal_dialogue --compare-stata results/causal/run/stata_links.csv
```

Stata uses the `xtset dialog_id turn` panel declaration, calculates lags before
discarding the first twice-max-lag turns, and reports coefficients, clustered
standard errors, marginal 95% confidence intervals, p-values, BH q-values,
sample sizes, and cluster counts. At least 30 holdout clusters are required.
The comparison flags matching coefficient signs and links meeting both FDR
thresholds with matching signs. Coefficient magnitudes are not comparable to
partial correlations. The Stata do-file is supplied but has not been executed
in a licensed Stata installation; no Stata findings are claimed.

## Output

| File (under `results/causal/run/`) | Contents |
|---|---|
| `summary.json` | Input fingerprint, versions, settings, counts |
| `dialogue_split.csv` | Discovery/holdout dialogue IDs and lengths |
| `pcmci_links.csv` | All directed lagged tests, partial r, p, q, selection |
| `holdout.dta` | Held-out numeric keys and six log-ratios |
| `stata_links.csv` | Held-out regression results (after running Stata) |
| `comparison.csv` | Joined results (after running Stata and comparison) |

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
- [Stata xtset manual](https://www.stata.com/manuals/xtxtset.pdf)
- [Stata regress manual](https://www.stata.com/manuals/rregress.pdf)
