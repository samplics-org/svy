* scripts/gen_stata_multinomial_reference.do
*
* Stata references of tests/svy/glm/test_glm_multinomial_parity.py: svy: mlogit on the rows
* scripts/gen_r_multinomial_reference.R writes, and on tests/test_data/ordinal_api_rep_10122026.csv
* for the replicate designs. Writes
*   tests/svy/glm/multinomial_stata_reference.csv  one row per case and coefficient: r(table)
*   tests/svy/glm/multinomial_stata_tests.csv      the model F and term tests, adjusted and not
*
* No raked case: Stata's raking variance is not R's sweep, which svy follows (~2e-4 apart here).
* Under subpop() Stata keeps the full design's df; svy counts the domain's, so srs (7 rows
* missing avg_ed) differs in df, intervals and p-values, not in estimates or SEs.
*
* Run from packages/svy:
*   /Applications/StataNow/StataBE.app/Contents/MacOS/StataBE -b do scripts/gen_stata_multinomial_reference.do

version 18
clear all
set more off

import delimited using "tests/test_data/multinomial_api_stata_10122026.csv", clear
encode stype, generate(stype_f)
gen double pop = cond(stype == "E", 4421, cond(stype == "H", 755, 1018))
save "`c(tmpdir)'/multinomial_api.dta", replace

import delimited using "tests/test_data/ordinal_api_rep_10122026.csv", clear
rename avged avg_ed
encode stype, generate(stype_f)
gen mealcat3 = 1 + (meals > 33) + (meals > 66)
save "`c(tmpdir)'/multinomial_rep.dta", replace

tempname fh th
file open `fh' using "tests/svy/glm/multinomial_stata_reference.csv", write replace
file write `fh' "case,param,est,se,p,lci,uci,df" _n
file open `th' using "tests/svy/glm/multinomial_stata_tests.csv", write replace
file write `th' "case,test,adjusted,f,df_num,df_den,p" _n

capture program drop emit
program define emit
    args fh case
    matrix T = r(table)
    local names : colfullnames T
    local i = 0
    foreach nm of local names {
        local ++i
        * The base outcome's equation and the base levels of factors have no SE.
        if missing(T[2, `i']) continue
        file write `fh' "`case',`nm'"
        forvalues r = 1 / 6 {
            if `r' == 3 continue
            file write `fh' "," (strtrim(strofreal(T[`r', `i'], "%21.17g")))
        }
        file write `fh' "," (T[7, `i']) _n
    }
end

capture program drop emit_test
program define emit_test
    args th case test adjusted
    file write `th' "`case',`test',`adjusted'," (strtrim(strofreal(r(F), "%21.17g"))) "," ///
        (r(df)) "," (r(df_r)) "," (strtrim(strofreal(r(p), "%21.17g"))) _n
end

local tight "iterate(1000) tolerance(1e-14) ltolerance(0) nrtolerance(1e-14)"
local x3 "avg_ed mobility i.stype_f"

foreach case in srs strat clus1 clus2 where ps base3 noint j4 stype jk1 brr {
    if inlist("`case'", "jk1", "brr") {
        use "`c(tmpdir)'/multinomial_rep.dta", clear
        keep if design == "`case'"
    }
    else {
        use "`c(tmpdir)'/multinomial_api.dta", clear
        local design = cond(inlist("`case'", "srs", "strat", "clus2"), "`case'", "clus1")
        keep if design == "`design'"
    }
    if "`case'" == "srs" svyset _n [pweight = pw], fpc(fpc)
    if "`case'" == "strat" svyset _n [pweight = pw], strata(stype_f) fpc(fpc)
    if "`case'" == "clus2" svyset dnum [pweight = pw] || snum
    if inlist("`case'", "clus1", "where", "base3", "noint", "j4", "stype") {
        svyset dnum [pweight = pw], fpc(fpc)
    }
    if "`case'" == "ps" svyset dnum [pweight = pw], fpc(fpc) poststrata(stype_f) postweight(pop)
    if "`case'" == "jk1" {
        svyset [pweight = pw], jkrweight(jk1-jk15, multiplier(`=14/15')) vce(jackknife)
    }
    if "`case'" == "brr" svyset [pweight = pw], brrweight(brr1-brr56) vce(brr)

    * A row missing avg_ed leaves the fit but stays in the design, as in R and svy.
    local sub "!missing(avg_ed)"
    if "`case'" == "where" local sub "`sub' & sch_wide == "Yes""

    local y "mealcat3"
    local x "`x3'"
    local opts "baseoutcome(1)"
    if "`case'" == "base3" local opts "baseoutcome(3)"
    if "`case'" == "noint" local opts "baseoutcome(1) noconstant"
    if "`case'" == "j4" {
        local y "mealcat4"
        local x "avg_ed mobility"
    }
    if "`case'" == "stype" {
        local y "stype_f"
        local x "avg_ed mobility meals"
    }

    svy, subpop(if `sub'): mlogit `y' `x', `opts' `tight'
    emit `fh' `case'
    file write `th' "`case',model,1," (strtrim(strofreal(e(F), "%21.17g"))) "," (e(df_m)) "," ///
        (e(df_r) - e(df_m) + 1) "," (strtrim(strofreal(e(p), "%21.17g"))) _n

    local first = cond("`case'" == "stype", "meals", "avg_ed")
    test `first'
    emit_test `th' `case' `first' 1
    test `first', nosvyadjust
    emit_test `th' `case' `first' 0
    if !inlist("`case'", "j4", "stype") {
        testparm i.stype_f
        emit_test `th' `case' stype 1
        testparm i.stype_f, nosvyadjust
        emit_test `th' `case' stype 0
    }
}
file close `fh'
file close `th'
