# Recorded Tigramite discovery results

Recorded on the existing DailyDialog test prediction file with the exact
settings and package versions in [summary.json](summary.json). The complete
72-test family is in [pcmci_links.csv](pcmci_links.csv).
Reproduction instructions: [causal/README.md](../../causal/README.md).

| Sample | Dialogues | Utterances | Eligible reference turns |
|---|---:|---:|---:|
| Original | 1,000 | 7,740 | — |
| Discovery | 518 | 4,857 | 2,785 |
| Holdout | 223 | 1,971 | 1,079 |
| Excluded (too short) | 259 | 912 | 0 |

24 of 72 lagged links pass the nominal BH q ≤ .05 threshold, including 12
self-lags and 12 cross-emotion links. Selected examples:

| Earlier log-ratio | Later log-ratio | Lag (turns) | MCI partial r | BH q |
|---|---|---:|---:|---:|
| Joy | Joy | 1 | +0.407 | 1.28e-109 |
| Anger | Anger | 1 | +0.254 | 1.47e-40 |
| Surprise | Joy | 1 | −0.101 | 5.55e-7 |
| Disgust | Surprise | 1 | +0.098 | 1.57e-6 |
| Anger | Sadness | 1 | +0.052 | 0.0218 |

The main pattern is persistence of the classifier's log-ratios. Context
overlap and unobserved dialogue-level factors are plausible explanations.
These are exploratory model-score associations, **not demonstrated causal
effects in people**. Stata holdout results are pending a licensed Stata run.

## Python holdout results

Six of the 24 discovery links had the same sign and passed the 5% Benjamini-Hochberg threshold in the holdout regressions. Five linked an emotion score to its own earlier value. The remaining link was from anger to sadness one turn later (coefficient 0.286). These are associations between classifier log-ratios. Overlapping context may contribute to this pattern.

[All 72 estimates](python_holdout.csv) include pointwise 95% confidence intervals. The Python analysis used 1,079 eligible turns from 223 held-out dialogues. Each regression included an intercept and two lags of all six scores, with standard errors clustered by dialogue and 222 degrees of freedom. Holdout p-values were adjusted across all 72 tests. The regression coefficients and PCMCI partial correlations use different scales.

After installing the causal analysis dependencies, run `python -m src.python_holdout` from the repository root. The [script](../../src/python_holdout.py) checks the prediction file against the recorded input hash and recreates the split. The Stata do-file remains untested.
