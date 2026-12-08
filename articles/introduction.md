# Optimal Binning and Weight of Evidence: A Practical Guide

This vignette is the working reference for analysts who bin variables
for a living. It covers what the package computes, how to read what it
returns, and how to decide what to keep — using a benchmark dataset that
ships with the package, so every result below is reproducible with no
extra downloads.

The companion vignette, [An Industrial Scorecard
Pipeline](https://evandeilton.github.io/OptimalBinningWoE/articles/industrial-pipeline.md),
takes the same machinery to a wide production base with out-of-time
validation, a `recipes` pipeline and deployment artifacts.

``` r

library(OptimalBinningWoE)
```

## Why bin

A scorecard needs predictors that a credit committee, a regulator and a
production database can all agree on. Binning buys three things a raw
continuous variable does not give you:

- **A bounded, monotone transformation.** Outliers and skew stop
  mattering; the relationship with risk becomes a step function you can
  plot on one page.
- **Missing values as first-class citizens.** A missing income gets a
  bin and a WoE of its own, not an imputation.
- **A linear-in-the-logit predictor.** After the WoE transform, logistic
  regression coefficients are directly interpretable and the model is a
  table.

The cost is resolution: binning discards within-bin variation. The whole
craft is choosing cut points that pay for that loss.

## The quantities

### Weight of Evidence

For bin $`i`$ with $`n_{i,1}`$ events and $`n_{i,0}`$ non-events, out of
population totals $`N_1`$ and $`N_0`$:

``` math
\mathrm{WoE}_i \;=\; \ln\!\left(\frac{n_{i,1}/N_1}{n_{i,0}/N_0}\right)
\;=\; \ln \theta_i + \ln\frac{N_0}{N_1},
\qquad \theta_i = \frac{n_{i,1}}{n_{i,0}}
```

WoE is the bin log-odds shifted by a constant. Positive means riskier
than the portfolio average, negative means safer, and the scale is
comparable across variables — which is why WoE, not the raw category, is
what enters the model.

### Information Value

``` math
\mathrm{IV} \;=\; \sum_{i=1}^{k}
\left(\frac{n_{i,1}}{N_1} - \frac{n_{i,0}}{N_0}\right) \mathrm{WoE}_i
```

This is the symmetrized Kullback–Leibler divergence (Jeffreys
divergence) between the event and non-event distributions across bins.
It is the standard single-number summary of predictive strength, and the
package grades it with the usual rule-of-thumb bands (the 0.02, 0.10 and
0.30 cut-offs are usually credited to Siddiqi, 2006):

| IV                | Band         | Reading                          |
|-------------------|--------------|----------------------------------|
| $`< 0.02`$        | Unpredictive | drop                             |
| $`[0.02,\ 0.10)`$ | Weak         | keep only if it adds diversity   |
| $`[0.10,\ 0.30)`$ | Medium       | the workhorses of a scorecard    |
| $`[0.30,\ 0.50)`$ | Strong       | strong, verify it is not a proxy |
| $`\ge 0.50`$      | Suspicious   | check for leakage or overfitting |

IV never decreases when you split a bin, so it cannot be used on its own
to choose the number of bins — that is what the optimization algorithms
are for.

### Monotonicity

Both quantities a scorecard cares about are strictly increasing
functions of the bin odds $`\theta_i`$:

``` math
\pi_i = \frac{n_{i,1}}{n_{i,1}+n_{i,0}} = \frac{\theta_i}{1+\theta_i},
\qquad
\mathrm{WoE}_i = \ln\theta_i + \ln\frac{N_0}{N_1}
```

So “the event rate is monotone across bins” and “the WoE is monotone
across bins” are the same statement, and checking either one suffices.
For a numerical variable this is a genuine constraint — the bin order is
the interval order. For a nominal variable it is not: the bins can
always be relabeled in WoE order, so monotonicity there is free.

## The data

The package bundles the Statlog (German Credit) benchmark: 1000 loan
applications, 7 numerical and 13 categorical attributes, from the UCI
Machine Learning Repository.

``` r

german <- read.csv(
  gzfile(system.file("extdata", "germancredit.csv.gz",
                     package = "OptimalBinningWoE")),
  stringsAsFactors = FALSE
)

# credit_risk is 1 for a good customer; the event we model is default
german$default <- 1L - german$credit_risk
german$credit_risk <- NULL

dim(german)
#> [1] 1000   21
table(german$default)
#> 
#>   0   1 
#> 700 300
```

``` r

str(german[, c("duration", "amount", "age", "purpose", "savings")])
#> 'data.frame':    1000 obs. of  5 variables:
#>  $ duration: int  6 48 12 42 24 36 24 36 12 30 ...
#>  $ amount  : int  1169 5951 2096 7882 4870 9055 2835 6948 3059 5234 ...
#>  $ age     : int  67 22 49 45 53 35 53 35 61 28 ...
#>  $ purpose : chr  "domestic appliances" "domestic appliances" "retraining" "radio/television" ...
#>  $ savings : chr  "unknown/no savings account" "... < 100 DM" "... < 100 DM" "... < 100 DM" ...
```

## One variable, end to end

[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
is the single entry point. Point it at a data frame and a target and it
detects each variable’s type, dispatches the right algorithm and returns
a fitted binning.

``` r

fit <- obwoe(german, target = "default", feature = "duration",
             min_bins = 3, max_bins = 6)
fit
#> Optimal Binning Weight of Evidence
#> ===================================
#> 
#> Target: default ( binary )
#> Event: 1
#> Features processed: 1 
#> 
#> Results:  1  successful
#> 
#> Top features by IV:
#>   duration: IV = 0.2567 (6 bins, jedi)
```

The per-variable result carries everything the transformation needs.

``` r

res <- fit$results$duration
data.frame(
  bin   = res$bin,
  count = res$count,
  pos   = res$count_pos,
  rate  = round(res$count_pos / res$count, 4),
  woe   = round(res$woe, 4),
  iv    = round(res$iv, 4)
)
#>         bin count pos   rate     woe     iv
#> 1  (-Inf;7]    87   9 0.1034 -1.2702 0.1020
#> 2    (7;10]    84  18 0.2143 -0.4378 0.0147
#> 3   (10;16]   262  63 0.2405 -0.3032 0.0225
#> 4   (16;24]   337 108 0.3205  0.0925 0.0029
#> 5   (24;33]    60  20 0.3333  0.1607 0.0016
#> 6 (33;+Inf]   170  82 0.4824  0.7714 0.1129
```

Two things to read here. The event rate climbs from 10.3% to 48.2%
across the bins — longer loans default more, and the ordering never
reverses. And the IV column shows where the information sits: the two
extreme bins carry 83.7% of it between them, while the largest bin,
holding 33.7% of the portfolio, contributes 1.1%.

`cutpoints` is the authoritative boundary vector; bin labels are for
humans.

``` r

res$cutpoints
#> [1]  7 10 16 24 33
```

Intervals are half-open on the right, $`(a,\,b]`$, throughout the
package: a loan of exactly 10 months falls in the bin that ends at 10.

``` r

plot(fit, type = "woe", feature = "duration")
```

![](introduction_files/figure-html/single-plot-1.png)

## Reading the gains table

[`obwoe_gains()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_gains.md)
turns a fitted binning into the table a credit analyst actually reviews:
cumulative capture, KS, lift.

``` r

gains <- obwoe_gains(fit, feature = "duration", sort_by = "woe")
gains
#> Gains Table: duration 
#> ================================================== 
#> 
#> Observations: 1000  |  Bins: 6
#> Total IV: 0.2567
#> 
#> Performance Metrics:
#>   KS Statistic: 19.00%
#>   Gini Coefficient: 26.41%
#>   AUC: 0.6321
#> 
#>        bin count pos_rate     woe     iv cum_pos_pct    ks lift
#>  (33;+Inf]   170   48.24%  0.7714 0.1129       27.3% 14.8% 1.61
#>    (24;33]    60   33.33%  0.1607 0.0016       34.0% 15.7% 1.11
#>    (16;24]   337   32.05%  0.0925 0.0029       70.0% 19.0% 1.07
#>    (10;16]   262   24.05% -0.3032 0.0225       91.0% 11.6% 0.80
#>     (7;10]    84   21.43% -0.4378 0.0147       97.0%  8.1% 0.71
#>   (-Inf;7]    87   10.34% -1.2702 0.1020      100.0%  0.0% 0.34
```

The three headline numbers:

- **KS** is the largest gap between the cumulative event and non-event
  distributions, $`\max_i |F_1(i) - F_0(i)|`$. It answers “at the best
  cut, how much better than random is this variable at separating the
  two populations”.
- **Gini** is $`2\,\mathrm{AUC}-1`$ on the binned score.
- **Lift** in a bin is its event rate over the portfolio rate — the
  operational number for a cutoff policy.

``` r

op <- par(mfrow = c(2, 2), mar = c(4, 4, 2, 1))
plot(gains, type = "cumulative")
plot(gains, type = "ks")
plot(gains, type = "lift")
plot(gains, type = "woe_iv")
```

![](introduction_files/figure-html/gains-plot-1.png)

``` r

par(op)
```

## All variables at once

Drop the `feature` argument and every column is binned. Numerical and
categorical variables are routed automatically.

``` r

model <- obwoe(german, target = "default", min_bins = 2, max_bins = 6)
model
#> Optimal Binning Weight of Evidence
#> ===================================
#> 
#> Target: default ( binary )
#> Event: 1
#> Features processed: 20 
#> 
#> Results:  20  successful
#> 
#> Top features by IV:
#>   status: IV = 0.6591 (4 bins, jedi)
#>   credit_history: IV = 0.2908 (5 bins, jedi)
#>   duration: IV = 0.2567 (6 bins, jedi)
#>   savings: IV = 0.1879 (5 bins, jedi)
#>   purpose: IV = 0.1528 (6 bins, jedi)
#>   ... and 15 more
```

``` r

summary(model)
#> Summary: Optimal Binning Weight of Evidence
#> ============================================
#> 
#> Target: default ( binary )
#> 
#> Aggregate Statistics:
#>   Features: 20 total, 20 successful, 0 errors
#>   Total IV: 2.1450
#>   Mean IV: 0.1073 (SD: 0.1551)
#>   Median IV: 0.0516
#>   IV Range: [0.0000, 0.6591]
#>   Mean Bins: 3.6
#> 
#> IV Classification (Siddiqi, 2006):
#>   Unpredictive: 6 features
#>   Weak        : 8 features
#>   Medium      : 5 features
#>   Suspicious  : 1 features
#> 
#> Feature Details:
#>                  feature        type n_bins  total_iv     iv_class
#>                   status categorical      4 6.591e-01   Suspicious
#>           credit_history categorical      5 2.908e-01       Medium
#>                 duration   numerical      6 2.567e-01       Medium
#>                  savings categorical      5 1.879e-01       Medium
#>                  purpose categorical      6 1.528e-01       Medium
#>                 property categorical      4 1.118e-01       Medium
#>                      age   numerical      5 8.886e-02         Weak
#>      employment_duration categorical      5 8.566e-02         Weak
#>                  housing categorical      3 8.380e-02         Weak
#>  other_installment_plans categorical      3 5.844e-02         Weak
#>      personal_status_sex categorical      4 4.483e-02         Weak
#>           foreign_worker categorical      2 3.927e-02         Weak
#>            other_debtors categorical      3 3.113e-02         Weak
#>         installment_rate   numerical      4 2.547e-02         Weak
#>           number_credits   numerical      2 9.918e-03 Unpredictive
#>                      job categorical      4 9.001e-03 Unpredictive
#>                telephone categorical      2 6.282e-03 Unpredictive
#>                   amount   numerical      2 1.646e-03 Unpredictive
#>        present_residence   numerical      2 1.645e-03 Unpredictive
#>            people_liable   numerical      2 2.256e-05 Unpredictive
```

### Screening with `obwoe_select()`

[`summary()`](https://rdrr.io/r/base/summary.html) ranks;
[`obwoe_select()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_select.md)
decides. It applies the two criteria that govern admission in practice —
IV strength and guaranteed ordering — and returns a verdict per
variable, with the reason attached.

``` r

sel <- obwoe_select(model)
head(sel[, c("feature", "type", "n_bins", "total_iv", "iv_class",
             "ks", "gini", "monotonic", "quality", "selected")], 10)
#> # A tibble: 10 × 10
#>    feature                 type    n_bins total_iv iv_class     ks   gini monotonic quality selected
#>    <chr>                   <chr>    <int>    <dbl> <fct>     <dbl>  <dbl> <lgl>     <fct>   <lgl>   
#>  1 credit_history          catego…      5   0.291  Medium   0.180  0.253  TRUE      Good    TRUE    
#>  2 duration                numeri…      6   0.257  Medium   0.19   0.264  TRUE      Excell… TRUE    
#>  3 savings                 catego…      5   0.188  Medium   0.187  0.198  FALSE     Fair    TRUE    
#>  4 purpose                 catego…      6   0.153  Medium   0.171  0.214  TRUE      Excell… TRUE    
#>  5 property                catego…      4   0.112  Medium   0.117  0.171  TRUE      Excell… TRUE    
#>  6 age                     numeri…      5   0.0889 Weak     0.131  0.162  TRUE      Fair    TRUE    
#>  7 employment_duration     catego…      5   0.0857 Weak     0.120  0.162  TRUE      Fair    TRUE    
#>  8 housing                 catego…      3   0.0838 Weak     0.133  0.134  TRUE      Fair    TRUE    
#>  9 other_installment_plans catego…      3   0.0584 Weak     0.0962 0.0964 TRUE      Fair    TRUE    
#> 10 personal_status_sex     catego…      4   0.0448 Weak     0.1    0.105  TRUE      Fair    TRUE
```

Nothing is ever dropped from the output: the 20 candidates return 20
rows, so the automatic verdict can be reviewed rather than trusted.

``` r

sel[!sel$selected, c("feature", "total_iv", "iv_class", "reason")]
#> # A tibble: 7 × 4
#>   feature            total_iv iv_class     reason       
#>   <chr>                 <dbl> <fct>        <chr>        
#> 1 status            0.659     Suspicious   IV_SUSPICIOUS
#> 2 number_credits    0.00992   Unpredictive IV_BELOW_MIN 
#> 3 job               0.00900   Unpredictive IV_BELOW_MIN 
#> 4 telephone         0.00628   Unpredictive IV_BELOW_MIN 
#> 5 amount            0.00165   Unpredictive IV_BELOW_MIN 
#> 6 present_residence 0.00164   Unpredictive IV_BELOW_MIN 
#> 7 people_liable     0.0000226 Unpredictive IV_BELOW_MIN
```

`status` — the checking-account balance — is the strongest variable in
the file and is rejected for it. An IV of 0.66 sits in the *Suspicious*
band, where single-variable strength deserves a check for target leakage
before it is trusted. Raise `iv_max` to admit it deliberately:

``` r

admitted <- obwoe_select(model, iv_max = Inf)
admitted[admitted$feature == "status",
         c("feature", "total_iv", "quality", "selected", "reason")]
#> # A tibble: 1 × 5
#>   feature total_iv quality   selected reason
#>   <chr>      <dbl> <fct>     <lgl>    <chr> 
#> 1 status     0.659 Excellent TRUE     OK
```

The policy is configurable end to end. Each rule that fires is appended
to `reason`, so a variable rejected on two counts reports both.

``` r

strict <- obwoe_select(
  model,
  iv_min            = 0.02,      # drop the Unpredictive band
  iv_max            = 0.50,      # drop the Suspicious band
  require_monotonic = "numeric", # ordering is intrinsic only for numerics
  monotonicity      = "strict",  # no ties between adjacent bins
  min_bin_pct       = 0.05,      # each bin >= 5% of the non-missing rows
  allow_degenerate  = FALSE,     # no bin without events or without non-events
  top_n             = 8,
  sort_by           = "ks"
)
table(strict$reason)
#> 
#>           IV_BELOW_MIN IV_BELOW_MIN;SMALL_BIN          IV_SUSPICIOUS                     OK 
#>                      5                      1                      1                      8 
#>              SMALL_BIN 
#>                      5
```

### The bin-level view

`detail = "full"` returns one row per variable *and* optimized bin,
joined to the complete gains table of each. This is the object to hand
to a model validation team.

``` r

detail <- obwoe_select(model, detail = "full")
dim(detail)
#> [1] 73 53

detail[detail$feature == "savings",
       c("bin", "n_categories", "count", "pos_rate", "woe", "iv", "lift")]
#> # A tibble: 5 × 7
#>   bin                        n_categories count pos_rate    woe      iv  lift
#>   <chr>                             <int> <dbl>    <dbl>  <dbl>   <dbl> <dbl>
#> 1 ... >= 1000 DM                        1    48    0.125 -1.04  0.0404  0.417
#> 2 unknown/no savings account            1   183    0.175 -0.697 0.0754  0.583
#> 3 500 <= ... < 1000 DM                  1    63    0.175 -0.676 0.0248  0.582
#> 4 100 <= ... < 500 DM                   1   103    0.330  0.142 0.00215 1.10 
#> 5 ... < 100 DM                          1   603    0.360  0.268 0.0452  1.20
```

### Rare levels and `bin_cutoff`

`bin_cutoff` (default 0.05) is the smallest share of the rows a bin may
hold. For a categorical variable it also decides which levels count as
*rare*. In `jedi`, the default, the levels below the cutoff go into one
pooled bin before the algorithm optimizes anything, whatever their event
rates (the `min_bins` most frequent rare levels keep bins of their own;
other engines treat rare levels in their own ways). On a variable with
many levels that bin can mix very different groups, and it lowers the
IV, in-sample and on new data alike.

A census-income case study shows the size of it (UCI Census-Income (KDD)
data, [doi:10.24432/C5N30T](https://doi.org/10.24432/C5N30T); 143,531
adults to fit, IV measured on the held-out file, `jedi` with
`min_bins = 2` and `max_bins = 6`). At the default, 11 of the 16
education levels went into one pooled bin: “Less than 1st grade” (0.1%
events) next to “Doctorate degree” (52%). Lowering the cutoff to 0.005
raised the held-out IV of education from 0.67 to 1.27, and that of the
47-level detailed occupation from 0.97 to 1.64.

The default stays at 0.05 because another cutoff moves fitted cut
points, so the check is worth running on your own high-cardinality
variables: fit at a few cutoffs and compare the IV on held-out rows.
In-sample IV cannot guide the choice, because smaller bins never lower
it. Stop lowering the cutoff when the held-out IV stops improving; bins
of fewer than about 30 observations give unstable WoE estimates.

``` r

# `dev` and `holdout` are any split of your data into fitting and held-out rows
heldout_iv <- function(w, y) {            # IV of a WoE column on new rows
  g <- match(w, unique(w))
  p <- tabulate(g[y == 1], max(g)) / sum(y == 1)
  q <- tabulate(g[y == 0], max(g)) / sum(y == 0)
  sum((p - q) * unique(w))
}

cuts <- c(0.05, 0.02, 0.005)
setNames(sapply(cuts, function(cut) {
  fit <- obwoe(dev, target = "default", feature = "purpose",
               min_bins = 2, max_bins = 6,
               control = control.obwoe(bin_cutoff = cut))
  w <- obwoe_apply(holdout, fit, keep_original = FALSE)$purpose_woe
  heldout_iv(w, holdout$default)
}), cuts)
```

## Choosing an algorithm

The package ships 29 algorithm identifiers: 22 numerical and 17
categorical implementations. They differ in how they search for the
bins, not in what they return. Several are named after methods they do
not run, so the table groups them by what the code does (the
`mechanism_numerical` and `mechanism_categorical` columns of
[`obwoe_algorithms()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_algorithms.md)):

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

The exact searches find, for each number of bins, the best contiguous
grouping of the ordered pre-bins under the engine’s own objective:
`orbe` (both types), `ivb`, `dp`, `sblp` and `sab` on categorical
features, and `sketch` on numerical ones, over candidate cuts from a
quantile sketch. Each also chooses the number of bins in
`[min_bins, max_bins]`: `sketch` by BIC, `orbe` by its Bayesian score
(under a monotone, peak or valley WoE), and the categorical dynamic
programs by the largest IV.

Three questions settle the choice in practice.

**Does the model face a regulator?** Then the WoE profile must be
monotone, and a shape-constrained method (`ir`, `mrblp`, `mblp`) or
`mob` earns its keep. `ir` runs the Pool Adjacent Violators algorithm
and merges the bins it pools, so the bins it returns are monotone in
their own observed event rate.

**Is the relationship expected to be non-monotone?** Utilization and age
often are U-shaped. Use an information-theoretic method (`mdlp`, `dmiv`)
or `jedi` and let the data pick the shape.

**How large is the base?** Every engine holds the feature in memory and
counts it exactly; `sketch` takes its candidate cuts or heavy hitters
from a sketch but does not reduce memory use. After counting, the cost
of the exact searches depends on the number of pre-bins rather than
rows. `max_n_prebins` bounds the pre-bins of the categorical searches;
numerical `sketch` searches a fixed grid of at most 36 sketch quantiles
whatever `max_n_prebins` says.

``` r

algos <- obwoe_algorithms()
table(numerical = algos$numerical, categorical = algos$categorical)
#>          categorical
#> numerical FALSE TRUE
#>     FALSE     0    7
#>     TRUE     12   10
```

A comparison run costs a few lines. Here five methods on `amount`, a
variable with no clean monotone relationship:

``` r

compare <- function(alg) {
  f <- obwoe(german, target = "default", feature = "amount",
             algorithm = alg, min_bins = 2, max_bins = 6)
  s <- obwoe_select(f, require_monotonic = "none")
  data.frame(algorithm = alg, n_bins = s$n_bins, iv = round(s$total_iv, 4),
             ks = round(s$ks, 4), monotonic = s$monotonic)
}

cmp <- do.call(rbind, lapply(c("jedi", "mdlp", "mob", "ir", "dp"), compare))
cmp
#>   algorithm n_bins     iv     ks monotonic
#> 1      jedi      2 0.0016 0.0162      TRUE
#> 2      mdlp      2 0.1056 0.1443      TRUE
#> 3       mob      2 0.0039 0.0143      TRUE
#> 4        ir      3 0.0933 0.1152      TRUE
#> 5        dp      4 0.1139 0.1443      TRUE
```

`amount` is a hard case, and the spread is the point. `mdlp` and `dp`
find partitions worth an IV of 0.1056 and 0.1139; `jedi` and `mob` stop
at 2 bins and find almost nothing (IV 0.0016 and 0.0039). `ir` lands in
between with 3 bins and an IV of 0.0933: enforcing monotonicity on a
variable whose empirical rate violates it can only be done by pooling,
so the shape constraint is paid for in resolution. Running four or five
algorithms on the awkward variables and reading this table is cheap and
usually decisive.

## Applying the transformation

[`obwoe_apply()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
scores a data frame with a fitted binning. It is the function to use on
a validation sample, on a scoring run, or on next month’s file.

``` r

scored <- obwoe_apply(german, model, keep_original = FALSE)
head(scored[, c("default", "duration_bin", "duration_woe",
                "purpose_bin", "purpose_woe")], 4)
#>   default duration_bin duration_woe                purpose_bin purpose_woe
#> 1       0     (-Inf;7]      -1.2702        domestic appliances    -0.41000
#> 2       1    (33;+Inf]       0.7714        domestic appliances    -0.41000
#> 3       0      (10;16]      -0.3032                 retraining     0.60524
#> 4       0    (33;+Inf]       0.7714 (other)%;%radio/television     0.08143
```

Values outside the training range fall into the extreme bins. A category
never seen during training goes to the bin of the pooled rare levels,
`"(other)"`, when there is one, and receives `unseen_woe` otherwise.
`NA` in a variable that had no missing values at fit time receives
`na_woe`, with a warning. Both default to 0 — the neutral value, since
$`\mathrm{WoE}=0`$ means “portfolio average”.

``` r

two <- obwoe(german, target = "default",
             feature = c("duration", "purpose"), max_bins = 6)

new_data <- data.frame(
  duration = c(4, 10, 200, NA),
  purpose  = c("car (new)", "unseen category", "education", NA)
)
obwoe_apply(new_data, two, keep_original = TRUE)
#>   duration duration_bin duration_woe         purpose                purpose_bin purpose_woe
#> 1        4     (-Inf;7]      -1.2702       car (new)                  car (new)     0.35569
#> 2       10       (7;10]      -0.4378 unseen category (other)%;%radio/television     0.08143
#> 3      200    (33;+Inf]       0.7714       education         others%;%education     0.24085
#> 4       NA         <NA>       0.0000            <NA>                       <NA>     0.00000
```

A WoE-transformed frame is exactly what a logistic regression wants:

``` r

keep <- sel$feature[sel$selected]
woe_cols <- paste0(keep, "_woe")
train <- scored[, c("default", woe_cols)]

glm_fit <- glm(default ~ ., data = train, family = binomial())
round(head(coef(summary(glm_fit)), 6), 4)
#>                    Estimate Std. Error z value Pr(>|z|)
#> (Intercept)         -0.8637     0.0803 -10.750   0.0000
#> credit_history_woe   0.8313     0.1512   5.496   0.0000
#> duration_woe         0.9864     0.1719   5.738   0.0000
#> savings_woe          0.9926     0.1948   5.096   0.0000
#> purpose_woe          1.1247     0.2082   5.402   0.0000
#> property_woe         0.5160     0.2726   1.893   0.0584
```

Coefficients on WoE predictors should all come out positive: a WoE of
$`+1`$ means one log-odds more risk, so a negative coefficient signals a
variable fighting the rest of the model, usually through correlation.

## Exporting to SQL

[`obwoe_sql()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md)
writes the same transformation as SQL, so the scoring can run in the
warehouse instead of in R.

``` r

obwoe_sql(
  model,
  table        = "risk.applications",
  features     = c("duration", "purpose"),
  keep_columns = "application_id",
  dialect      = "postgres"
)
#> -- ---------------------------------------------------------------
#> -- Weight of Evidence transformation
#> -- Generated by OptimalBinningWoE 1.16.0
#> -- Algorithm(s): jedi
#> -- Dialect: postgres
#> -- Interval convention: (lower, upper]  -- upper bound inclusive
#> -- Variables: 2
#> --
#> -- Variable                 Type          Bins        IV
#> --   duration               numerical        6   0.25666
#> --   purpose                categorical      6   0.15276
#> -- ---------------------------------------------------------------
#> SELECT
#> application_id,
#> CASE
#>     WHEN duration IS NULL THEN 0
#>     WHEN duration <= 7 THEN -1.270182739880572
#>     WHEN duration > 7 AND duration <= 10 THEN -0.43780712927623355
#>     WHEN duration > 10 AND duration <= 16 THEN -0.3031502441299764
#>     WHEN duration > 16 AND duration <= 24 THEN 0.092471229781210112
#>     WHEN duration > 24 AND duration <= 33 THEN 0.1607469983331649
#>     WHEN duration > 33 THEN 0.7714198276280474
#>     ELSE 0
#> END AS duration_woe,
#> CASE
#>     WHEN purpose IS NULL THEN 0
#>     WHEN CAST(purpose AS VARCHAR) = 'NA' THEN 0
#>     WHEN purpose = 'car (used)' THEN -0.7563194467070695
#>     WHEN purpose = 'domestic appliances' THEN -0.4099953714919932
#>     WHEN purpose IN ('(other)', 'radio/television') THEN 0.08143240311235332
#>     WHEN purpose IN ('others', 'education') THEN 0.2408502258723657
#>     WHEN purpose = 'car (new)' THEN 0.35568662497055825
#>     WHEN purpose = 'retraining' THEN 0.6052353082370653
#>     ELSE 0.08143240311235332
#> END AS purpose_woe
#> FROM risk.applications;
```

Points worth knowing: the intervals reproduce
[`obwoe_apply()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
exactly, cut points are written as the shortest decimal that parses back
to the identical `double`, and every expression opens with an explicit
`IS NULL` branch — because in SQL `NULL <= 5` is `NULL`, not `FALSE`,
and a missing value would otherwise fall through to `ELSE`. Fourteen
dialects are supported, along with `style = "view"`, `"cte"` and
`"case"`.

``` r

obwoe_sql(model, features = "age", style = "case", comment = FALSE)
#> -- age_woe
#> CASE
#>     WHEN age IS NULL THEN 0
#>     WHEN age <= 24 THEN 0.47859874653559303
#>     WHEN age > 24 AND age <= 26 THEN 0.28508280833021454
#>     WHEN age > 26 AND age <= 29 THEN 0.13232250981775925
#>     WHEN age > 29 AND age <= 34 THEN 0.05083611450461182
#>     WHEN age > 34 THEN -0.3127797937361944
#>     ELSE 0
#> END
```

## Preprocessing

[`ob_preprocess()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_preprocess.md)
handles the two pathologies that break binning before it starts: missing
values and extreme outliers.

``` r

set.seed(2024)
messy <- c(rnorm(800, 5000, 2000), rep(NA, 100), runif(100, -1e4, 5e4))
y <- rbinom(1000, 1, 0.3)

prep <- ob_preprocess(
  feature         = messy,
  target          = y,
  outlier_method  = "iqr",
  outlier_process = TRUE,
  preprocess      = "both"
)

prep$report
#>   variable_type missing_count outlier_count
#> 1       numeric           100            84
#>                                                                                                       original_stats
#> 1 { min: -8995.151324, Q1: 3697.784305, median: 5113.928039, mean: 6625.179803, Q3: 6705.149551, max: 49477.654407 }
#>                                                                                                  preprocessed_stats
#> 1 { min: -999.000000, Q1: 3042.732437, median: 4792.608602, mean: 4694.288173, Q3: 6517.601547, max: 11213.709465 }
```

The cleaned vector is in `prep$preprocess$feature_preprocessed`, with
the missing values replaced by the sentinel `num_miss_value`.
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
does not need that step: missing values always form a bin of their own,
labeled `NA`, whatever its size, never merged and with its own WoE;
[`obwoe_apply()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
and
[`obwoe_sql()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md)
score missing values with that WoE. The sentinel, by contrast, is an
ordinary value to the engines and falls in the lowest bin unless it is
declared in `control.obwoe(special_values = )`. In the `credit_data` set
of the **modeldata** package, `Income` is missing for 381 applicants,
whose default rate is more than twice that of the rest:

``` r

data(credit_data, package = "modeldata")
credit_data$bad <- as.integer(credit_data$Status == "bad")

fit_na <- obwoe(credit_data, target = "bad", feature = "Income")
inc <- fit_na$results$Income
data.frame(bin = inc$bin, count = inc$count, events = inc$count_pos,
           woe = round(inc$woe, 4), is_na_bin = inc$is_na_bin)
#>          bin count events     woe is_na_bin
#> 1  (-Inf;68]   434    203  0.8062     FALSE
#> 2    (68;86]   469    175  0.4175     FALSE
#> 3   (86;103]   525    159  0.1032     FALSE
#> 4  (103;138]   949    202 -0.3709     FALSE
#> 5  (138;156]   441     88 -0.4498     FALSE
#> 6 (156;+Inf]  1255    210 -0.6676     FALSE
#> 7         NA   381    217  1.2144      TRUE

obwoe_apply(data.frame(Income = c(NA, 120)), fit_na)
#>   Income Income_bin Income_woe
#> 1     NA         NA     1.2144
#> 2    120  (103;138]    -0.3709
```

A numerical code with a meaning of its own, such as `Assets = 0` (no
assets), can be declared a special value with
`control.obwoe(special_values = )`. Rows holding the code are set aside
like missing values, so the cut points come from the other rows, and the
code gets a bin of its own, labeled `special:0`, placed before the `NA`
bin and never merged. Scoring routes the code to that bin:

``` r

fit_sp <- obwoe(credit_data, target = "bad", feature = "Assets",
                control = control.obwoe(special_values = list(Assets = 0)))
ast <- fit_sp$results$Assets
data.frame(bin = ast$bin, count = ast$count, events = ast$count_pos,
           woe = round(ast$woe, 4), is_special_bin = ast$is_special_bin)
#>            bin count events     woe is_special_bin
#> 1  (-Inf;2650]   308     94  0.1149          FALSE
#> 2  (2650;3850]   484    117 -0.2056          FALSE
#> 3  (3850;4600]   435     89 -0.4190          FALSE
#> 4  (4600;7700]   701    132 -0.5235          FALSE
#> 5  (7700;9900]   214     40 -0.5260          FALSE
#> 6 (9900;17000]   402     72 -0.5824          FALSE
#> 7 (17000;+Inf]   236     35 -0.8016          FALSE
#> 8    special:0  1627    655  0.5402           TRUE
#> 9           NA    47     20  0.6409          FALSE

obwoe_apply(data.frame(Assets = c(0, NA, 3000)), fit_sp)
#>   Assets  Assets_bin Assets_woe
#> 1      0   special:0     0.5402
#> 2     NA          NA     0.6409
#> 3   3000 (2650;3850]    -0.2056
```

## Where to go next

- [An Industrial Scorecard
  Pipeline](https://evandeilton.github.io/OptimalBinningWoE/articles/industrial-pipeline.md)
  — a wide base, out-of-time validation, `recipes` and
  [`step_obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md),
  scorecard points, stability monitoring and deployment.
- [`?obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
  for the fitting interface,
  [`?obwoe_select`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_select.md)
  for the screening rules,
  [`?obwoe_sql`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md)
  for the SQL contract,
  [`?obwoe_gains`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_gains.md)
  for the gains table definitions.

## References

Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing
Intelligent Credit Scoring*. John Wiley & Sons.

Thomas, L. C., Edelman, D. B., & Crook, J. N. (2002). *Credit Scoring
and Its Applications*. SIAM.

Navas-Palencia, G. (2020). Optimal binning: mathematical programming
formulation. *arXiv:2001.08025*.

Fayyad, U. M., & Irani, K. B. (1993). Multi-interval discretization of
continuous-valued attributes for classification learning. *IJCAI*.

Hofmann, H. (1994). *Statlog (German Credit Data)*. UCI Machine Learning
Repository.

``` r

sessionInfo()
#> R version 4.6.2 (2026-10-29)
#> Platform: x86_64-pc-linux-gnu
#> Running under: Ubuntu 26.04.1 LTS
#> 
#> Matrix products: default
#> BLAS:   /usr/lib/x86_64-linux-gnu/openblas-pthread/libblas.so.3 
#> LAPACK: /usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblasp-r0.3.32.so;  LAPACK version 3.12.0
#> 
#> locale:
#>  [1] LC_CTYPE=C.UTF-8       LC_NUMERIC=C           LC_TIME=C.UTF-8        LC_COLLATE=C.UTF-8    
#>  [5] LC_MONETARY=C.UTF-8    LC_MESSAGES=C.UTF-8    LC_PAPER=C.UTF-8       LC_NAME=C             
#>  [9] LC_ADDRESS=C           LC_TELEPHONE=C         LC_MEASUREMENT=C.UTF-8 LC_IDENTIFICATION=C   
#> 
#> time zone: UTC
#> tzcode source: system (glibc)
#> 
#> attached base packages:
#> [1] stats     graphics  grDevices utils     datasets  methods   base     
#> 
#> other attached packages:
#> [1] OptimalBinningWoE_1.16.0
#> 
#> loaded via a namespace (and not attached):
#>  [1] xfun_0.63           bslib_0.12.0        recipes_1.4.0       lattice_0.23-1     
#>  [5] vctrs_0.7.3         tools_4.6.2         generics_0.1.4      parallel_4.6.2     
#>  [9] tibble_3.3.1        pkgconfig_2.0.3     Matrix_1.7-6        data.table_1.18.6.1
#> [13] RColorBrewer_1.1-3  desc_1.4.3          lifecycle_1.0.5     compiler_4.6.2     
#> [17] farver_2.1.2        textshaping_1.1.0   codetools_0.2-20    DiceDesign_1.10    
#> [21] htmltools_0.5.9     class_7.3-24        sass_0.5.0          yaml_2.3.12        
#> [25] prodlim_2026.03.11  pillar_1.11.1       pkgdown_2.2.1       jquerylib_0.1.4    
#> [29] MASS_7.3-66         cachem_1.1.0        gower_1.0.2         rpart_4.1.27       
#> [33] parallelly_1.50.0   lava_1.11           dials_1.4.5         tidyselect_1.2.1   
#> [37] digest_0.6.39       future_1.83.0       dplyr_1.2.1         purrr_1.2.2        
#> [41] listenv_1.1.0       splines_4.6.2       fastmap_1.2.0       grid_4.6.2         
#> [45] cli_3.6.6           magrittr_2.0.5      utf8_1.2.6          survival_3.8-12    
#> [49] future.apply_1.21.0 withr_3.0.3         scales_1.4.0        lubridate_1.9.5    
#> [53] timechange_0.4.0    rmarkdown_2.32      globals_0.20.0      otel_0.3.0         
#> [57] nnet_7.3-21         timeDate_4052.112   ragg_1.5.2          evaluate_1.0.5     
#> [61] knitr_1.52          hardhat_1.4.4       rlang_1.3.0         Rcpp_1.1.2         
#> [65] glue_1.8.1          modeldata_1.6.0     ipred_0.9-16        jsonlite_2.0.0     
#> [69] R6_2.6.1            systemfonts_1.3.5   fs_2.1.0
```
