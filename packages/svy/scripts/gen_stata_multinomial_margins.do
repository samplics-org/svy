* scripts/gen_stata_multinomial_margins.do
*
* Stata references of tests/svy/glm/test_glm_multinomial_margins.py: predictions and margins
* after svy: mlogit, written to tests/svy/glm/multinomial_margins_stata_reference.csv, one row
* per (case, query, outcome, margin): the estimate and its delta-method SE.
* Queries: "pred" fixes every covariate (a prediction at that row), "stype" and "avged" are
* predictive margins, "dydx" average marginal effects, "cond" dydx(avg_ed) at each stype.
*
* Run from packages/svy:
*   /Applications/StataNow/StataBE.app/Contents/MacOS/StataBE -b do scripts/gen_stata_multinomial_margins.do

version 18
clear all
set more off

import delimited using "tests/test_data/multinomial_api_stata_10122026.csv", clear
encode stype, generate(stype_f)
save "`c(tmpdir)'/multinomial_api.dta", replace

import delimited using "tests/test_data/ordinal_api_rep_10122026.csv", clear
keep if design == "jk1"
rename avged avg_ed
encode stype, generate(stype_f)
gen mealcat3 = 1 + (meals > 33) + (meals > 66)
save "`c(tmpdir)'/multinomial_rep.dta", replace

tempname fh
file open `fh' using "tests/svy/glm/multinomial_margins_stata_reference.csv", write replace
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

local tols "iterate(1000) nrtolerance(1e-14) tolerance(1e-14) ltolerance(0)"
local x "avg_ed mobility i.stype_f"

* svy jackknife refits its replicates short of the optimum (~1e-7 in the SEs), which a margin's
* variance magnifies; so jk1 refits each replicate here at the full fit's tolerances and reposts
* the variance (centred at the replicates' mean, scale 14/15) before margins.
foreach case in clus1 where jk1 base3 noint {
    local sub "!missing(avg_ed)"
    local opts "baseoutcome(1)"
    if "`case'" == "base3" local opts "baseoutcome(3)"
    if "`case'" == "noint" local opts "baseoutcome(1) noconstant"
    * Without a constant margins' estimability check rejects every factor level; the model is fine.
    local mopts = cond("`case'" == "noint", "noestimcheck", "")
    if "`case'" == "jk1" {
        use "`c(tmpdir)'/multinomial_rep.dta", clear
        mlogit mealcat3 `x' [pweight = pw] if `sub', `opts' `tols'
        matrix b0 = e(b)
        matrix reps = J(15, colsof(b0), .)
        forvalues r = 1/15 {
            quietly mlogit mealcat3 `x' [pweight = jk`r'] if `sub' & jk`r' > 0, `opts' from(b0) `tols'
            matrix reps[`r', 1] = e(b)
        }
        mata: R = st_matrix("reps"); D = R :- mean(R); st_matrix("Vjk", (14 / 15) * D' * D)
        mlogit mealcat3 `x' [pweight = pw] if `sub', `opts' `tols'
        matrix rownames Vjk = `: colfullnames e(b)'
        matrix colnames Vjk = `: colfullnames e(b)'
        repost_v Vjk
    }
    else {
        use "`c(tmpdir)'/multinomial_api.dta", clear
        keep if design == "clus1"
        svyset dnum [pweight = pw], fpc(fpc)
        if "`case'" == "where" local sub "`sub' & sch_wide == "Yes""
        svy, subpop(if `sub'): mlogit mealcat3 `x', `opts' `tols'
    }
    * margins averages over the fitted rows: the subpopulation, not the whole design.
    forvalues j = 1/3 {
        margins if `sub', predict(outcome(`j')) `mopts' at(avg_ed=2.5 mobility=10 stype_f=1) at(avg_ed=3.2 mobility=25 stype_f=2) at(avg_ed=1.8 mobility=5 stype_f=3)
        emit `fh' `case' pred `j'
        margins stype_f if `sub', predict(outcome(`j')) `mopts'
        emit `fh' `case' stype `j'
        margins if `sub', predict(outcome(`j')) `mopts' at(avg_ed=(2 3.5))
        emit `fh' `case' avged `j'
        margins if `sub', predict(outcome(`j')) `mopts' dydx(avg_ed mobility stype_f)
        emit `fh' `case' dydx `j'
        margins if `sub', predict(outcome(`j')) `mopts' dydx(avg_ed) at(stype_f=(1 2 3))
        emit `fh' `case' cond `j'
    }
}
file close `fh'
