* scripts/gen_stata_ordinal_reference.do
*
* Stata references of tests/svy/glm/test_glm_ordinal_parity.py: svy: ologit / oprobit on the rows
* scripts/gen_r_ordinal_reference.R writes, into tests/svy/glm/ordinal_stata_reference.csv
* (one row per case and parameter: the estimate, its SE and Stata's design df).
*
* Run from packages/svy:
*   /Applications/StataNow/StataBE.app/Contents/MacOS/StataBE -b do scripts/gen_stata_ordinal_reference.do

version 18
clear all
set more off

import delimited using "tests/test_data/ordinal_api_stata_10122026.csv", clear
encode stype, generate(stype_f)
save "`c(tmpdir)'/ordinal_api.dta", replace

tempname fh
file open `fh' using "tests/svy/glm/ordinal_stata_reference.csv", write replace
file write `fh' "case,param,est,se,df" _n

capture program drop emit
program define emit
    args fh case
    matrix b = e(b)
    matrix V = e(V)
    local names : colfullnames b
    local i = 0
    foreach nm of local names {
        local ++i
        if strpos("`nm'", "b.") > 0 continue
        local est = strtrim(strofreal(b[1, `i'], "%21.17g"))
        local se = strtrim(strofreal(sqrt(V[`i', `i']), "%21.17g"))
        file write `fh' "`case',`nm',`est',`se'," (e(df_r)) _n
    }
end

foreach case in srs_logit strat_logit strat_probit clus1_logit clus1_probit where_logit {
    use "`c(tmpdir)'/ordinal_api.dta", clear
    local design = substr("`case'", 1, strpos("`case'", "_") - 1)
    local cmd = cond(strpos("`case'", "probit") > 0, "oprobit", "ologit")
    * A row missing avg_ed leaves the fit but stays in the design, as in R and svy.
    local sub "!missing(avg_ed)"
    if "`design'" == "srs" {
        keep if design == "srs"
        svyset _n [pweight = pw], fpc(fpc)
    }
    if "`design'" == "strat" {
        keep if design == "strat"
        svyset _n [pweight = pw], strata(stype_f) fpc(fpc)
    }
    if inlist("`design'", "clus1", "where") {
        keep if design == "clus1"
        svyset dnum [pweight = pw], fpc(fpc)
    }
    if "`design'" == "where" local sub "`sub' & sch_wide == "Yes""
    svy, subpop(if `sub'): `cmd' mealcat avg_ed mobility i.stype_f, iterate(1000) nrtolerance(1e-14) tolerance(1e-14) ltolerance(0)
    emit `fh' `case'
}
file close `fh'
