* dioarooj | Held-out, dialogue-clustered lagged regressions
* Run from repository root:
*   do stata/lagged_emotions.do "results/causal/run/holdout.dta" "results/causal/run/stata_links.csv" 2
version 17.0
clear all
set more off
args input output tau
if "`input'" == "" local input "results/causal/run/holdout.dta"
if "`output'" == "" local output "results/causal/run/stata_links.csv"
if "`tau'" == "" local tau 2
capture confirm integer number `tau'
if _rc {
    display as error "tau must be a positive integer matching the Python run"
    exit 198
}
if `tau' < 1 exit 198

use "`input'", clear
isid dialog_id turn, sort
by dialog_id: assert turn == _n-1
xtset dialog_id turn
local variables lr_anger lr_disgust lr_fear lr_joy lr_sadness lr_surprise
local predictors
foreach source of local variables {
    assert !missing(`source')
    forvalues lag = 1/`tau' {
        generate double l`lag'_`source' = L`lag'.`source'
        local predictors `predictors' l`lag'_`source'
    }
}
* Generate lags BEFORE discarding reference turns.
* This matches PCMCI's conservative twice-maximum-lag cutoff.
keep if turn >= 2*`tau'
egen byte dialog_tag = tag(dialog_id)
quietly count if dialog_tag
if r(N) < 30 {
    display as error "At least 30 held-out dialogue clusters required"
    exit 2001
}
drop dialog_tag
foreach predictor of local predictors {
    assert !missing(`predictor')
}

tempname handle
tempfile coefficients
postfile `handle' str20 source str20 target int lag double stata_beta stata_se stata_p stata_ci_low stata_ci_high long observations clusters using "`coefficients'", replace

foreach target of local variables {
    quietly regress `target' `predictors', vce(cluster dialog_id)
    if e(rank) < wordcount("`predictors'") + 1 {
        display as error "Rank-deficient held-out regression for `target'"
        postclose `handle'
        exit 459
    }
    foreach source of local variables {
        forvalues lag = 1/`tau' {
            local term l`lag'_`source'
            scalar b = _b[`term']
            scalar se = _se[`term']
            if missing(se) | se <= 0 {
                display as error "Invalid clustered standard error for `term'"
                postclose `handle'
                exit 459
            }
            scalar p = 2*ttail(e(df_r), abs(b/se))
            scalar critical = invttail(e(df_r), .025)
            post `handle' ("`source'") ("`target'") (`lag') (b) (se) (p) (b-critical*se) (b+critical*se) (e(N)) (e(N_clust))
        }
    }
}
postclose `handle'
use "`coefficients'", clear
assert !missing(stata_p)
sort stata_p source target lag
generate long rank = _n
generate double stata_q = min(1, stata_p*_N/rank)
gsort -rank
replace stata_q = min(stata_q, stata_q[_n-1]) if _n > 1
drop rank
sort stata_q source target lag
export delimited using "`output'", replace
display as result "Wrote `output'"
