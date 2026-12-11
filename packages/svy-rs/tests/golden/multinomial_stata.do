* Stata's svy: mlogit on multinomial_r.R's data, rebuilt by the same integer arithmetic.
*
*   /Applications/StataNow/StataBE.app/Contents/MacOS/StataBE -b do multinomial_stata.do
*
* e(b) lists every equation, the base's zeros included, each as x1, x2, _cons.
clear
set obs 60
gen double i = _n - 1
gen double st = floor(i / 20) + 1
gen double psu = floor(i / 5) + 1
gen double w = 1 + mod(i * 7, 5) / 2
gen double x1 = mod(i * 37, 23) / 10 - 1
gen double x2 = mod(i * 11, 7) / 4
gen double a = x1 + mod(i * 13, 17) / 6
gen double b = x2 + mod(i * 19, 13) / 5
gen y4 = cond(a < 1.2, cond(b < 1.5, 0, 1), cond(b < 1.8, 2, 3))
gen y3 = min(y4, 2)
gen dom = mod(i, 4) != 0
gen r = mod(i, 3) == 0
gen double pop = cond(r, 45, 80)

program show
    args name
    matrix b = e(b)
    matrix v = vecdiag(e(V))
    forvalues j = 1 / `= colsof(b)' {
        matrix v[1, `j'] = sqrt(v[1, `j'])
    }
    display "`name'_coef"
    matrix list b, format(%24.17g) noheader
    display "`name'_se"
    matrix list v, format(%24.17g) noheader
end

local tight "tolerance(1e-14) ltolerance(1e-16) nrtolerance(1e-20)"
svyset psu [pw = w], strata(st)
svy: mlogit y4 x1 x2, baseoutcome(0) `tight'
show mn4
svy: mlogit y3 x1 x2, baseoutcome(0) `tight'
show mn3_base0
svy: mlogit y3 x1 x2, baseoutcome(2) `tight'
show mn3_base2
svy: mlogit y4 x1 x2, baseoutcome(0) noconstant `tight'
show mn4_noint
svy, subpop(dom): mlogit y4 x1 x2, baseoutcome(0) `tight'
show mn4_dom
svyset psu [pw = w], strata(st) poststrata(r) postweight(pop)
svy: mlogit y4 x1 x2, baseoutcome(0) `tight'
show mn4_ps
