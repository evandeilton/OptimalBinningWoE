# OptimalBinningWoE

Optimal binning and Weight of Evidence transformation for credit scoring
and risk modeling, with 29 algorithm identifiers (22 numerical and 17
categorical C++ implementations) behind one R interface.

The package covers the whole path from a raw feature store to a deployed
scorecard: fit the binning, screen the variables against IV strength and
bin ordering, transform the data, and export the same transformation as
SQL so the scoring runs where the data lives.

|  |  |
|----|----|
| **29 algorithm identifiers** | 22 numerical and 17 categorical implementations: exact dynamic programming, Bayesian scoring, entropy partitioning, $`\chi^2`$ and Fisher merging, isotonic regression, density, divergence and greedy IV merging |
| **C++ engine** | Rcpp throughout, no linear-algebra dependency; 500 variables over 20,000 rows bin and screen in a few seconds |
| **Automated screening** | [`obwoe_select()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_select.md) returns a verdict and a reason for every candidate, never dropping a row |
| **In-database scoring** | [`obwoe_sql()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md) emits exact `CASE` expressions for 14 SQL dialects |
| **Regulatory fit** | monotonic binning, traceable bin-level evidence, reason codes |
| **tidymodels ready** | [`step_obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md) is a first-class, tunable `recipes` step |

## Installation

``` r

install.packages("OptimalBinningWoE")

# development version
# install.packages("pak")
pak::pak("evandeilton/OptimalBinningWoE")
```

## Quick start

The Statlog (German Credit) benchmark ships with the package, so the
example below runs as-is.

``` r

library(OptimalBinningWoE)

german <- read.csv(
  gzfile(system.file("extdata", "germancredit.csv.gz",
                     package = "OptimalBinningWoE")),
  stringsAsFactors = FALSE
)
german$default <- 1L - german$credit_risk
german$credit_risk <- NULL

model <- obwoe(german, target = "default", min_bins = 2, max_bins = 6)
summary(model)
```

## The four steps

**1. Fit.** One call bins every column, routing numerical and
categorical variables to the right algorithm.

``` r

model <- obwoe(german, target = "default", max_bins = 6)
#> Warning: 6 feature(s) do not meet the binning constraints (see summary columns
#> min_bin_pct, n_bins_below_cutoff, monotonic, constraints_met;
#> control.obwoe(enforce_constraints = TRUE) merges bins below bin_cutoff): credit_history,
#> savings, other_debtors, other_installment_plans, job, foreign_worker.
```

The warning names the features whose bins miss a binning constraint,
most often a bin holding less than `bin_cutoff` of the rows; the summary
columns say which constraint, and
`control.obwoe(enforce_constraints = TRUE)` merges such bins after the
search.

**2. Screen.**
[`obwoe_select()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_select.md)
applies the two criteria that govern variable admission — Information
Value strength and guaranteed rank ordering — and returns one row per
candidate with the decision and the reason behind it.

``` r

sel <- obwoe_select(model)
print(sel[, c("feature", "total_iv", "iv_class", "monotonic", "selected", "reason")],
      n = Inf)
#> # A tibble: 20 × 6
#>    feature                  total_iv iv_class     monotonic selected reason       
#>    <chr>                       <dbl> <fct>        <lgl>     <lgl>    <chr>        
#>  1 credit_history          0.291     Medium       TRUE      TRUE     OK           
#>  2 duration                0.257     Medium       TRUE      TRUE     OK           
#>  3 savings                 0.188     Medium       FALSE     TRUE     OK           
#>  4 purpose                 0.153     Medium       TRUE      TRUE     OK           
#>  5 property                0.112     Medium       TRUE      TRUE     OK           
#>  6 age                     0.0889    Weak         TRUE      TRUE     OK           
#>  7 employment_duration     0.0857    Weak         TRUE      TRUE     OK           
#>  8 housing                 0.0838    Weak         TRUE      TRUE     OK           
#>  9 other_installment_plans 0.0584    Weak         TRUE      TRUE     OK           
#> 10 personal_status_sex     0.0448    Weak         TRUE      TRUE     OK           
#> 11 foreign_worker          0.0393    Weak         TRUE      TRUE     OK           
#> 12 other_debtors           0.0311    Weak         TRUE      TRUE     OK           
#> 13 installment_rate        0.0255    Weak         TRUE      TRUE     OK           
#> 14 status                  0.659     Suspicious   TRUE      FALSE    IV_SUSPICIOUS
#> 15 number_credits          0.00992   Unpredictive TRUE      FALSE    IV_BELOW_MIN 
#> 16 job                     0.00900   Unpredictive TRUE      FALSE    IV_BELOW_MIN 
#> 17 telephone               0.00628   Unpredictive TRUE      FALSE    IV_BELOW_MIN 
#> 18 amount                  0.00165   Unpredictive TRUE      FALSE    IV_BELOW_MIN 
#> 19 present_residence       0.00164   Unpredictive TRUE      FALSE    IV_BELOW_MIN 
#> 20 people_liable           0.0000226 Unpredictive TRUE      FALSE    IV_BELOW_MIN
```

`status` is the strongest variable in the file (IV 0.659) and is
rejected for it: an in-sample IV above 0.50 is suspicious and calls for
a leakage check. Nothing is silently dropped: 20 candidates return 20
rows, so the automatic verdict can be reviewed. Ordering is required of
numerical features only by default (`require_monotonic = "numeric"`),
since the bins of a nominal feature can always be sorted by WoE.

**3. Transform.** Apply the fitted binning to any frame, in R or inside
a `recipes` pipeline.

``` r

scored <- obwoe_apply(german, model)
head(scored[, c("duration", "duration_bin", "duration_woe")], 3)
#>   duration duration_bin duration_woe
#> 1        6     (-Inf;7]   -1.2701827
#> 2       48    (33;+Inf]    0.7714198
#> 3       12      (10;16]   -0.3031502

rec <- recipes::recipe(default ~ ., data = german) |>
  step_obwoe(recipes::all_predictors(), outcome = "default", max_bins = 6)
```

**4. Deploy.** Export the same transformation as SQL.

``` r

sql <- obwoe_sql(model, table = "risk.applications",
                 features = sel$feature[sel$selected], dialect = "postgres")
```

The statement holds one `CASE` expression per selected feature; the one
for `duration` reads:

``` sql
SELECT
CASE
    WHEN duration IS NULL THEN 0
    WHEN duration <= 7 THEN -1.270182739880572
    WHEN duration > 7 AND duration <= 10 THEN -0.43780712927623355
    WHEN duration > 10 AND duration <= 16 THEN -0.3031502441299764
    WHEN duration > 16 AND duration <= 24 THEN 0.092471229781210112
    WHEN duration > 24 AND duration <= 33 THEN 0.1607469983331649
    WHEN duration > 33 THEN 0.7714198276280474
    ELSE 0
END AS duration_woe
FROM risk.applications;
```

Intervals are half-open on the right, `(a, b]`, reproducing
[`obwoe_apply()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
exactly; cut points are written at full round-trip precision; and every
expression opens with an explicit `IS NULL` branch, because `NULL <= 5`
is `NULL` in SQL, not `FALSE`.

## The whole pipeline in one call

[`obwoe_scorecard()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_scorecard.md)
runs the four steps above end to end — split, bin, screen by IV and
correlation, fit, scale to points — and writes the result as an `.xlsx`
model document.

``` r

card <- obwoe_scorecard(
  german,
  target = "default",
  split  = 0.7,
  engine = "glm",
  file   = "scorecard.xlsx"
)

card
head(card$points[, c("variable", "bin", "woe", "points")])
predict(card, german, type = "score")
```

The workbook holds thirteen sheets: the model summary, the scorecard
points table, the coefficients with standard errors, the bin statistics
of the variables that entered, the screening funnel with a reason per
rejected variable, the correlation matrix before and after pruning,
score gains, PSI stability between samples, a cut-off strategy table,
the deployment SQL in both WoE and points form, and a reproducibility
record.

Three properties are enforced rather than assumed. The binning is fitted
on the **training rows only**, so the hold-out numbers are not inflated
by supervised leakage. A variable whose WoE coefficient comes out
negative — the WoE already carries the direction, so a negative slope
means the model is reversing it — is dropped and the model refitted. And
the generated points SQL reproduces the R card score **exactly**, unseen
categories included.

## Vignettes

Two long-form articles carry the detailed documentation and worked
cases.

**[Optimal Binning and Weight of Evidence: A Practical
Guide](https://evandeilton.github.io/OptimalBinningWoE/articles/introduction.html)**
— the working reference. What WoE and IV measure and why monotonicity of
the event rate and of the WoE are the same statement; reading a bin
table and a gains table; screening a whole base with
[`obwoe_select()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_select.md);
how the algorithm families differ and how to pick one; applying the
transformation to new data; exporting to SQL; preprocessing missing
values and outliers. Uses the bundled German Credit benchmark
throughout.

**[An Industrial Scorecard
Pipeline](https://evandeilton.github.io/OptimalBinningWoE/articles/industrial-pipeline.html)**
— an origination scorecard built the way a risk department builds one. A
wide synthetic base carrying the pathologies that matter (missing bureau
data, rare dealer codes, near-duplicate vendor fields, pure noise, and a
leaky post-booking field), screening at scale, redundancy pruning with
[`obcorr()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obcorr.md)
in the WoE space, a `recipes` pipeline around
[`step_obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md),
logistic regression with the coefficient sign check, scorecard points
and PDO scaling, out-of-time validation with gains and PSI, deployment
to SQL, tuning with tidymodels, and the governance checklist that closes
a model document.

## Choosing an algorithm

Three questions settle it in practice.

``` mermaid
flowchart TD
    A[What is the variable?] --> B[Numerical]
    A --> C[Categorical]

    B --> D{Must the WoE be<br/>monotone?}
    D -->|"Yes — regulatory"| E["<b>ir</b> · <b>mrblp</b> · <b>mblp</b><br/><b>mob</b> · oslp"]
    D -->|No| F{Millions of rows<br/>held in memory?}
    F -->|Yes| G["<b>sketch</b> · ewb · kmb"]
    F -->|No| H{Need an exact search<br/>over candidate cut points?}
    H -->|Yes| I["<b>orbe</b> · sketch"]
    H -->|No| J["<b>jedi</b> · <b>mdlp</b><br/>fast_mdlp · dmiv · cm"]

    C --> K{High cardinality<br/>with rare levels?}
    K -->|Yes| L["<b>sketch</b> · mba · swb"]
    K -->|No| Q{Need an exact search<br/>over ordered categories?}
    Q -->|Yes| R["<b>dp</b> · <b>ivb</b> · sblp<br/>sab · orbe"]
    Q -->|No| M{Must the WoE be<br/>monotone?}
    M -->|Yes| N["<b>gmb</b> · <b>mob</b> · udt"]
    M -->|No| O["<b>jedi</b> · <b>cm</b><br/>dmiv · fetb"]

    E --> P([obwoe algorithm = ...])
    G --> P
    I --> P
    J --> P
    L --> P
    R --> P
    N --> P
    O --> P
```

Bold entries are the defaults worth trying first. `algorithm = "auto"`
picks `jedi`, a good general-purpose choice for both types.

Several engines are named after methods they do not run (`bb` builds no
search tree, `milp` and `mblp` solve no integer or linear program, `sab`
runs no annealing). The table groups them by what the code does, from
the `mechanism_numerical` and `mechanism_categorical` columns of
[`obwoe_algorithms()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_algorithms.md):

| Mechanism | Numerical | Categorical |
|:---|:---|:---|
| statistical merging | `cm`, `fetb` | `cm`, `fetb` |
| divergence-driven merging | `dmiv` | `dmiv`, `swb`, `udt` |
| greedy merging under an IV or WoE criterion | `bb`, `dp`, `jedi`, `jedi_mwoe`, `mblp`, `mob`, `mrblp`, `oslp` | `gmb`, `jedi`, `jedi_mwoe`, `mba`, `milp`, `mob` |
| exact Bayesian score maximization | `orbe` | `orbe` |
| exact dynamic programming | `sketch` | `dp`, `ivb`, `sab`, `sblp` |
| recursive entropy partitioning | `fast_mdlp`, `udt` | \- |
| distribution-based initialization | `ewb`, `kmb`, `ubsd` | \- |
| isotonic regression | `ir` | \- |
| density-based | `ldb`, `lpdb` | \- |
| bottom-up MDL cost | `mdlp` | \- |
| streaming summaries | \- | `sketch` |

Exact search over contiguous groups of the ordered pre-bins, for each
number of bins, under each engine’s own objective: `orbe`, `sketch`
(numerical), `dp` (categorical), `ivb` (categorical), `sab`
(categorical), `sblp` (categorical). Each of them also chooses the
number of bins in `[min_bins, max_bins]`: `sketch` by BIC, `orbe` by its
Bayesian score, and the categorical dynamic programs by the largest IV.

[`obwoe_algorithms()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_algorithms.md)
lists all 29 identifiers with the feature types each supports; every one
is also callable directly as `ob_numerical_*()` or `ob_categorical_*()`.

## Key functions

| Function | Purpose |
|----|----|
| [`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md) | Fit optimal binning and WoE across a data frame |
| [`obwoe_select()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_select.md) | Screen variables by IV strength and bin ordering |
| [`obwoe_apply()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md) | Apply a fitted binning to new data |
| [`obwoe_gains()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_gains.md) | Gains table with KS, Gini, lift and capture rates |
| [`obwoe_sql()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md) | Generate the equivalent SQL `CASE` expressions |
| [`obwoe_scorecard()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_scorecard.md) | Run the full pipeline and write the `.xlsx` model document |
| [`obwoe_report()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_report.md) | Write the workbook for an existing scorecard |
| [`obwoe_scale()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_scale.md) / [`obwoe_score()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_score.md) | PDO scaling of log-odds to points |
| [`obwoe_prune()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_prune.md) | Drop redundant variables by correlation in the WoE space |
| [`obwoe_psi()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_psi.md) | Population Stability Index between two samples |
| [`step_obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md) | tidymodels recipe step, tunable |
| [`obcorr()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obcorr.md) | Fast pairwise correlations for redundancy pruning |
| [`ob_preprocess()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_preprocess.md) | Missing-value and outlier handling before binning |
| [`obwoe_algorithms()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_algorithms.md) | List the available algorithms |
| [`control.obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md) | Algorithm control parameters |

## Interpreting Information Value

The package grades IV with the rule-of-thumb bands usually credited to
Siddiqi (2006), and
[`obwoe_select()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_select.md)
acts on them. The bands are rules of thumb for the in-sample IV that
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
reports for every algorithm, computed from the final bins on the data
that chose them; for high-cardinality predictors and in small samples
the in-sample IV overstates the strength the variable shows on new data.
With $`b_j`$ of the $`B`$ events and $`g_j`$ of the $`G`$ non-events in
bin $`j`$ of $`J`$, $`p_j = (b_j + 0.5)/(B + 0.5J)`$,
$`q_j = (g_j + 0.5)/(G + 0.5J)`$ and
$`\mathrm{IV} = \sum_j (p_j - q_j)\ln(p_j/q_j)`$ (the constant 0.5 is
`control.obwoe(woe_smoothing = )`; see
[`?obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)).

| IV                | Band         | Reading                          |
|-------------------|--------------|----------------------------------|
| $`< 0.02`$        | Unpredictive | drop                             |
| $`[0.02,\ 0.10)`$ | Weak         | keep only if it adds diversity   |
| $`[0.10,\ 0.30)`$ | Medium       | the workhorses of a scorecard    |
| $`[0.30,\ 0.50)`$ | Strong       | strong, verify it is not a proxy |
| $`\ge 0.50`$      | Suspicious   | check for leakage                |

## Documentation

- [Function
  reference](https://evandeilton.github.io/OptimalBinningWoE/reference/)
- [Practical
  guide](https://evandeilton.github.io/OptimalBinningWoE/articles/introduction.html)
- [Industrial
  pipeline](https://evandeilton.github.io/OptimalBinningWoE/articles/industrial-pipeline.html)
- [Issue
  tracker](https://github.com/evandeilton/OptimalBinningWoE/issues)

## Contributing

Contributions are welcome. See the [Contributing
Guidelines](https://github.com/evandeilton/OptimalBinningWoE/blob/main/CONTRIBUTING.md)
and the [Code of
Conduct](https://github.com/evandeilton/OptimalBinningWoE/blob/main/CODE_OF_CONDUCT.md).

## Citation

``` bibtex
@Manual{optimalbinningwoe,
  author = {José Evandeilton Lopes},
  title  = {{OptimalBinningWoE}: Optimal Binning and Weight of Evidence Framework for Modeling},
  year   = {2026},
  doi    = {10.32614/CRAN.package.OptimalBinningWoE},
  url    = {https://CRAN.R-project.org/package=OptimalBinningWoE}
}
```

## References

- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and
  Implementing Intelligent Credit Scoring*. John Wiley & Sons.
- Thomas, L. C., Edelman, D. B., & Crook, J. N. (2002). *Credit Scoring
  and Its Applications*. SIAM.
- Navas-Palencia, G. (2020). Optimal Binning: Mathematical Programming
  Formulation. arXiv:2001.08025.
- Fayyad, U. M., & Irani, K. B. (1993). Multi-interval discretization of
  continuous-valued attributes for classification learning. *IJCAI*.
- Anderson, R. (2007). *The Credit Scoring Toolkit: Theory and Practice
  for Retail Credit Risk Management*. Oxford University Press.

## License

MIT License © 2026 José Evandeilton Lopes
