* scripts/gen_stata_ordinal_margins.do
*
* Stata references of tests/svy/glm/test_glm_ordinal_margins.py: predictions and margins after
* svy: ologit / oprobit, written to tests/svy/glm/ordinal_margins_stata_reference.csv, one row
* per (case, query, outcome, margin): the estimate and its delta-method SE.
* Queries: "pred" fixes every covariate (a prediction at that row), "stype" and "avged" are
* predictive margins, "dydx" average marginal effects, "cond" dydx(avg_ed) at each stype.
*
* Run from packages/svy:
*   /Applications/StataNow/StataBE.app/Contents/MacOS/StataBE -b do scripts/gen_stata_ordinal_margins.do

version 18
clear all
set more off

import delimited using "tests/test_data/ordinal_api_stata_10122026.csv", clear
encode stype, generate(stype_f)
save "`c(tmpdir)'/ordinal_api.dta", replace

import delimited using "tests/test_data/ordinal_api_rep_10122026.csv", clear
keep if design == "jk1"
rename avged avg_ed
generate mealcat = 1 + (meals > 25) + (meals > 50) + (meals > 75)
encode stype, generate(stype_f)
save "`c(tmpdir)'/ordinal_rep.dta", replace

tempname fh
file open `fh' using "tests/svy/glm/ordinal_margins_stata_reference.csv", write replace
file write `fh' "case,query,outcome,margin,est,se" _n

capture program drop emit
program define emit
    args fh case query outcome
    matrix b = r(b)
    matrix V = r(V)
    local names : colfullnames b
    local i = 0
    foreach nm of local names {
        local ++i
        if strpos("`nm'", "b.") > 0 continue
        local est = strtrim(strofreal(b[1, `i'], "%21.17g"))
        local se = strtrim(strofreal(sqrt(V[`i', `i']), "%21.17g"))
        file write `fh' "`case',`query',`outcome',`nm',`est',`se'" _n
    }
end

capture program drop repost_v
program define repost_v, eclass
    args V
    ereturn repost V = `V'
end

* svy jackknife refits its replicates short of the optimum (~1e-7 in the SEs), which a margin's
* variance, far smaller than the coefficients', magnifies to ~1e-6. So the jackknife cases refit
* each replicate here at the full fit's tolerances and repost the variance (centred at the
* replicates' mean, scale 14/15) before margins.
foreach case in clus1_logit clus1_probit where_logit jk1_logit jk1_probit {
    local design = substr("`case'", 1, strpos("`case'", "_") - 1)
    local cmd = cond(strpos("`case'", "probit") > 0, "oprobit", "ologit")
    local tols "iterate(1000) nrtolerance(1e-14) tolerance(1e-14) ltolerance(0)"
    local sub "!missing(avg_ed)"
    if "`design'" == "jk1" {
        use "`c(tmpdir)'/ordinal_rep.dta", clear
        `cmd' mealcat avg_ed mobility i.stype_f [pweight = pw] if `sub', `tols'
        matrix b0 = e(b)
        matrix reps = J(15, colsof(b0), .)
        forvalues r = 1/15 {
            quietly `cmd' mealcat avg_ed mobility i.stype_f [pweight = jk`r'] if `sub' & jk`r' > 0, from(b0) `tols'
            matrix reps[`r', 1] = e(b)
        }
        mata: R = st_matrix("reps"); D = R :- mean(R); st_matrix("Vjk", (14 / 15) * D' * D)
        `cmd' mealcat avg_ed mobility i.stype_f [pweight = pw] if `sub', `tols'
        matrix rownames Vjk = `: colfullnames e(b)'
        matrix colnames Vjk = `: colfullnames e(b)'
        repost_v Vjk
    }
    else {
        use "`c(tmpdir)'/ordinal_api.dta", clear
        keep if design == "clus1"
        svyset dnum [pweight = pw], fpc(fpc)
        if "`design'" == "where" local sub "`sub' & sch_wide == "Yes""
        svy, subpop(if `sub'): `cmd' mealcat avg_ed mobility i.stype_f, `tols'
    }
    * margins averages over the fitted rows: the subpopulation, not the whole design.
    forvalues j = 1/4 {
        margins if `sub', predict(outcome(`j')) at(avg_ed=2.5 mobility=10 stype_f=1) at(avg_ed=3.2 mobility=25 stype_f=2) at(avg_ed=1.8 mobility=5 stype_f=3)
        emit `fh' `case' pred `j'
        margins stype_f if `sub', predict(outcome(`j'))
        emit `fh' `case' stype `j'
        margins if `sub', predict(outcome(`j')) at(avg_ed=(2 3.5))
        emit `fh' `case' avged `j'
        margins if `sub', predict(outcome(`j')) dydx(avg_ed mobility stype_f)
        emit `fh' `case' dydx `j'
        margins if `sub', predict(outcome(`j')) dydx(avg_ed) at(stype_f=(1 2 3))
        emit `fh' `case' cond `j'
    }
}
file close `fh'
