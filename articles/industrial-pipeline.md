# An Industrial Scorecard Pipeline

The [practical
guide](https://evandeilton.github.io/OptimalBinningWoE/articles/introduction.md)
covers what each function computes. This vignette runs a full
origination scorecard the way it is run in a risk department: a wide
base with the pathologies real bases have, an out-of-time validation
window, a `recipes` pipeline that can be versioned and shipped, and the
artifacts a model governance committee asks for.

Everything below runs in a few seconds and uses only `recipes`, which
the package already imports.

``` r

library(OptimalBinningWoE)
library(recipes)
set.seed(20260819)
```

## The setting

An origination model is built once and lived with for years. The
constraints that shape the pipeline are not statistical:

- **The base is wide and mostly worthless.** Feature stores hand you
  hundreds of columns. Most carry nothing; a few carry the future.
- **Leakage is the default failure mode.** Fields populated after
  booking — collections activity, first-payment status — look
  spectacular in development and are unavailable at decision time.
- **The model must be defensible.** Every variable that enters needs a
  reason, and every variable that was dropped needs one too.
- **It must run where the data is.** The final artifact is usually SQL
  in a warehouse, not an R object.
- **It must be monitored.** A scorecard that was excellent last year and
  is never re-checked is a liability.

The pipeline below is organized around those five facts.

## A realistic origination base

The generator below produces an application base with the pathologies
that matter: skewed monetary fields, missing values in three fields, a
high-cardinality dealer code with rare levels, two near-duplicates of
variables already present, eight pure-noise columns, and one leaky field
populated only after the loan was booked.

``` r

make_base <- function(n, vintage) {
  age    <- pmax(18, round(rnorm(n, 41, 13)))
  income <- round(exp(rnorm(n, 8.1, 0.55)))
  tenure <- pmax(0, round(rexp(n, 1 / 48)))
  util   <- pmin(1.6, pmax(0, rbeta(n, 2, 4) + rnorm(n, 0, 0.08)))
  inq    <- rpois(n, 1.3)
  dlq    <- rpois(n, 0.35)
  bureau <- round(rnorm(n, 640, 85))
  ltv    <- pmin(1.3, pmax(0.1, rnorm(n, 0.72, 0.16)))

  region  <- sample(c("N", "NE", "CO", "SE", "S"), n, TRUE, c(.09, .27, .07, .42, .15))
  channel <- sample(c("branch", "broker", "digital", "partner"), n, TRUE, c(.34, .21, .33, .12))
  product <- sample(c("auto", "personal", "payroll", "card"), n, TRUE, c(.28, .35, .22, .15))
  occ     <- sample(c("salaried", "self_employed", "retired", "public", "informal"), n, TRUE)
  housing <- sample(c("owned", "rented", "family", "mortgaged"), n, TRUE, c(.31, .34, .20, .15))
  dealer  <- sample(c(LETTERS[1:3], paste0("Z", 1:14)), n, TRUE,
                    c(rep(.30, 3), rep(.10 / 14, 14)))

  lp <- -3.80 -
    0.019 * (age - 41) -
    0.55 * scale(log(income))[, 1] +
    1.35 * util +
    0.24 * inq + 0.42 * dlq -
    0.008 * (bureau - 640) +
    1.70 * ltv +
    0.30 * (channel == "broker") - 0.22 * (channel == "branch") +
    0.55 * (occ == "informal") - 0.40 * (occ == "public") +
    0.45 * (housing == "rented") - 0.006 * pmin(tenure, 120)
  y <- rbinom(n, 1, plogis(lp))

  # a second bureau vendor and a declared-income field: near-duplicates of
  # variables already in the base, which is what feature stores actually hand you
  bureau_alt <- round(0.80 * bureau + 0.20 * rnorm(n, 640, 85) + rnorm(n, 0, 35))
  income_declared <- round(income * exp(rnorm(n, 0, 0.15)))

  df <- data.frame(
    age, income, tenure_months = tenure, utilization = util,
    inquiries_6m = inq, delinq_12m = dlq, bureau_score = bureau, ltv,
    bureau_alt, income_declared,
    region, channel, product, occupation = occ, housing,
    dealer_code = dealer, stringsAsFactors = FALSE
  )

  # eight columns of pure noise and four uninformative flags
  for (j in 1:8) df[[sprintf("noise_%02d", j)]] <- rnorm(n)
  for (j in 1:4) df[[sprintf("flag_%02d", j)]] <- sample(c("Y", "N"), n, TRUE)

  # populated only after booking: unavailable at decision time
  df$collections_after_booking <- ifelse(y == 1, rpois(n, 2.2), rpois(n, 0.05))

  df$utilization[sample(n, n * 0.12)] <- NA
  df$tenure_months[sample(n, n * 0.07)] <- NA
  df$occupation[sample(n, n * 0.05)] <- NA

  df$vintage <- vintage
  df$default <- y
  df
}
```

Development is the first half of 2024; validation is the second half,
held out by time rather than at random. An out-of-time window is what
catches a model that has learned a vintage instead of a risk.

``` r

dev <- make_base(20000, "2024H1")
oot <- make_base(8000, "2024H2")

predictors <- setdiff(names(dev), c("default", "vintage"))
c(dev = nrow(dev), oot = nrow(oot), predictors = length(predictors))
#>        dev        oot predictors 
#>      20000       8000         29
c(dev_rate = mean(dev$default), oot_rate = mean(oot$default))
#> dev_rate oot_rate 
#>   0.1918   0.1874
```

### Missing values

Missing values form their own bin, labeled `NA`, with its own WoE;
[`obwoe_apply()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
and
[`obwoe_sql()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md)
score missing values with that WoE. So “utilization was not reported”
keeps its own evidence instead of borrowing the mean’s, and the data go
into the binner as they are.
[`ob_preprocess()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_preprocess.md)
treats outliers when a variable needs it; see the [practical
guide](https://evandeilton.github.io/OptimalBinningWoE/articles/introduction.html#preprocessing).

## Screening at scale

Bin everything first, decide afterwards. Binning all 29 candidates over
20,000 rows takes a fraction of a second, so there is no reason to
pre-filter by intuition.

``` r

binning <- obwoe(dev, target = "default", feature = predictors,
                 min_bins = 2, max_bins = 6)
binning
#> Optimal Binning Weight of Evidence
#> ===================================
#> 
#> Target: default ( binary )
#> Event: 1
#> Features processed: 29 
#> 
#> Results:  29  successful
#> 
#> Top features by IV:
#>   collections_after_booking: IV = 7.4394 (4 bins, jedi)
#>   bureau_score: IV = 0.3036 (6 bins, jedi)
#>   income: IV = 0.2336 (6 bins, jedi)
#>   bureau_alt: IV = 0.2198 (6 bins, jedi)
#>   income_declared: IV = 0.2140 (6 bins, jedi)
#>   ... and 24 more
```

[`obwoe_select()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_select.md)
turns the fitted binning into a decision. The policy below is a
defensible default for origination: drop the unpredictive band, drop the
suspicious band, require monotonicity where the bin order is intrinsic,
and refuse bins holding less than 3% of the base.

``` r

sel <- obwoe_select(
  binning,
  iv_min            = 0.02,
  iv_max            = 0.50,
  require_monotonic = "numeric",
  min_bin_pct       = 0.03,
  sort_by           = "iv"
)

head(sel[, c("feature", "type", "n_bins", "total_iv", "iv_class",
             "ks", "monotonic", "quality", "selected")], 12)
#> # A tibble: 12 × 9
#>    feature         type        n_bins total_iv iv_class     ks monotonic quality   selected
#>    <chr>           <chr>        <int>    <dbl> <fct>     <dbl> <lgl>     <fct>     <lgl>   
#>  1 bureau_score    numerical        6   0.304  Strong   0.225  TRUE      Excellent TRUE    
#>  2 income          numerical        6   0.234  Medium   0.206  TRUE      Excellent TRUE    
#>  3 bureau_alt      numerical        6   0.220  Medium   0.192  TRUE      Excellent TRUE    
#>  4 income_declared numerical        6   0.214  Medium   0.191  TRUE      Excellent TRUE    
#>  5 occupation      categorical      6   0.0823 Weak     0.103  TRUE      Fair      TRUE    
#>  6 utilization     numerical        7   0.0521 Weak     0.0932 TRUE      Fair      TRUE    
#>  7 age             numerical        6   0.0515 Weak     0.0945 TRUE      Fair      TRUE    
#>  8 inquiries_6m    numerical        4   0.0489 Weak     0.0938 TRUE      Fair      TRUE    
#>  9 ltv             numerical        6   0.0483 Weak     0.0761 TRUE      Fair      TRUE    
#> 10 delinq_12m      numerical        2   0.0474 Weak     0.101  TRUE      Fair      TRUE    
#> 11 tenure_months   numerical        7   0.0329 Weak     0.0719 TRUE      Fair      TRUE    
#> 12 housing         categorical      4   0.0290 Weak     0.0820 TRUE      Fair      TRUE
```

The screening reduces the candidates to a shortlist and records why each
of the others went.

``` r

table(sel$reason)
#> 
#>                 IV_BELOW_MIN       IV_BELOW_MIN;SMALL_BIN IV_SUSPICIOUS;DEGENERATE_BIN 
#>                           14                            1                            1 
#>                           OK 
#>                           13
```

### The two rejections worth reading

``` r

sel[sel$reason != "OK" & sel$total_iv > 0.05,
    c("feature", "total_iv", "iv_class", "n_degenerate_bins", "reason")]
#> # A tibble: 1 × 5
#>   feature                   total_iv iv_class   n_degenerate_bins reason                      
#>   <chr>                        <dbl> <fct>                  <int> <chr>                       
#> 1 collections_after_booking     7.44 Suspicious                 1 IV_SUSPICIOUS;DEGENERATE_BIN
```

`collections_after_booking` is the leak, and it is not subtle: an IV of
7.4 against a best-real-variable IV of 0.30, and a KS of 0.84. No
genuine application variable behaves like that. This is exactly the
field that carries a scorecard through development and destroys it in
production, and the default `iv_max = 0.50` catches it without anyone
having to notice. `n_degenerate_bins` is worth reading alongside it: a
variable that also produces a bin with no events or no non-events is
separating the target perfectly somewhere, which is the same diagnosis
by another route.

``` r

sel[grepl("SMALL_BIN", sel$reason),
    c("feature", "n_bins", "min_bin_pct", "min_bin_count", "reason")]
#> # A tibble: 1 × 5
#>   feature     n_bins min_bin_pct min_bin_count reason                
#>   <chr>        <int>       <dbl>         <int> <chr>                 
#> 1 dealer_code      6       0.008           160 IV_BELOW_MIN;SMALL_BIN
```

`dealer_code` is the high-cardinality field. Its rare levels cannot
support a stable estimate, and `min_bin_pct` says so.

``` r

shortlist <- sel$feature[sel$selected]
shortlist
#>  [1] "bureau_score"    "income"          "bureau_alt"      "income_declared" "occupation"     
#>  [6] "utilization"     "age"             "inquiries_6m"    "ltv"             "delinq_12m"     
#> [11] "tenure_months"   "housing"         "channel"
```

### Evidence for the committee

`detail = "full"` produces the bin-level table that goes into the model
document: every surviving variable, every bin, with the counts and rates
behind its WoE.

``` r

evidence <- obwoe_select(binning, detail = "full")
evidence[evidence$feature == "bureau_score",
         c("bin", "count", "pos", "pos_rate", "woe", "iv", "lift")]
#> # A tibble: 6 × 7
#>   bin        count   pos pos_rate    woe      iv  lift
#>   <chr>      <dbl> <dbl>    <dbl>  <dbl>   <dbl> <dbl>
#> 1 (-Inf;533]  2041   762   0.373   0.920 0.110   1.95 
#> 2 (533;588]   3378   908   0.269   0.437 0.0367  1.40 
#> 3 (588;615]   2208   489   0.221   0.181 0.00384 1.15 
#> 4 (615;669]   5045   869   0.172  -0.132 0.00419 0.898
#> 5 (669;723]   4039   543   0.134  -0.424 0.0317  0.701
#> 6 (723;+Inf]  3289   265   0.0806 -0.995 0.117   0.420
```

The event rate falls monotonically across the bureau score, which is the
shape the business expects. A variable whose shape contradicts the
business is a finding, not a nuisance.

## Redundancy

IV ranks variables one at a time. Two variables can both be strong and
carry the same information, and a logistic regression on WoE will show
it as an unstable or sign-flipped coefficient.
[`obcorr()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obcorr.md)
computes the pairwise correlations in the WoE space — the space the
model actually sees.

``` r

woe_dev <- obwoe_apply(dev, binning, keep_original = FALSE)
pairs <- obcorr(woe_dev[, paste0(shortlist, "_woe")], method = "pearson")

head(pairs[order(-abs(pairs$pearson)), ], 5)
#>                      x                   y  pearson
#> 14          income_woe income_declared_woe  0.92090
#> 2     bureau_score_woe      bureau_alt_woe  0.81591
#> 43      occupation_woe     utilization_woe  0.01457
#> 12    bureau_score_woe         channel_woe -0.01398
#> 39 income_declared_woe      delinq_12m_woe  0.01317
```

Pruning is a greedy pass: for every pair above the cutoff, drop
whichever member the screening ranked lower.

``` r

prune <- function(pairs, ranking, cutoff = 0.70) {
  hits <- pairs[abs(pairs$pearson) >= cutoff, , drop = FALSE]
  weaker <- mapply(function(a, b) {
    c(a, b)[which.max(c(match(a, ranking), match(b, ranking)))]
  }, hits$x, hits$y)
  unique(as.character(weaker))
}

ranking <- paste0(shortlist, "_woe")
dropped <- prune(pairs, ranking, cutoff = 0.70)

final_vars <- setdiff(shortlist, sub("_woe$", "", dropped))
dropped
#> [1] "bureau_alt_woe"      "income_declared_woe"
c(shortlist = length(shortlist), dropped = length(dropped),
  final = length(final_vars))
#> shortlist   dropped     final 
#>        13         2        11
```

The two near-duplicates go, each losing to the member of its pair that
the screening ranked higher. Nothing is lost: they carried the same
information, and keeping both would have split one variable’s
coefficient across two columns.

## The pipeline as a recipe

[`step_obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md)
puts the binning inside a `recipes` object. That matters for production:
the recipe learns its cut points from the training data only, and
[`bake()`](https://recipes.tidymodels.org/reference/bake.html) replays
them on any new frame. There is no path by which validation data can
influence the bins.

``` r

dev$default_f <- factor(dev$default, levels = c(0, 1))
oot$default_f <- factor(oot$default, levels = c(0, 1))

form <- reformulate(final_vars, response = "default_f")

rec <- recipe(form, data = dev) |>
  step_obwoe(all_predictors(), outcome = "default_f",
             min_bins = 2, max_bins = 6, bin_cutoff = 0.03,
             output = "woe")

prepped <- prep(rec, training = dev)
prepped
#> Optimal Binning WoE [trained, 11 features, total IV=0.9784, algorithm='jedi']
```

[`tidy()`](https://generics.r-lib.org/reference/tidy.html) exposes what
the step learned — the artifact to archive alongside the model.

``` r

rules <- tidy(prepped, number = 1)
head(rules, 8)
#> # A tibble: 8 × 8
#>   terms        bin            woe      iv is_na_bin is_special_bin event_level id         
#>   <chr>        <chr>        <dbl>   <dbl> <lgl>     <lgl>          <chr>       <chr>      
#> 1 bureau_score (-Inf;506]   1.05  0.0808  FALSE     FALSE          1           obwoe_bpVzn
#> 2 bureau_score (506;561]    0.618 0.0537  FALSE     FALSE          1           obwoe_bpVzn
#> 3 bureau_score (561;615]    0.270 0.0164  FALSE     FALSE          1           obwoe_bpVzn
#> 4 bureau_score (615;669]   -0.132 0.00419 FALSE     FALSE          1           obwoe_bpVzn
#> 5 bureau_score (669;723]   -0.424 0.0317  FALSE     FALSE          1           obwoe_bpVzn
#> 6 bureau_score (723;+Inf]  -0.995 0.117   FALSE     FALSE          1           obwoe_bpVzn
#> 7 income       (-Inf;1181]  1.08  0.0461  FALSE     FALSE          1           obwoe_bpVzn
#> 8 income       (1181;2264]  0.484 0.0577  FALSE     FALSE          1           obwoe_bpVzn
nrow(rules)
#> [1] 60
```

[`bake()`](https://recipes.tidymodels.org/reference/bake.html) applies
it. The development and validation frames go through the same object, so
the transformation is identical by construction.

``` r

train_woe <- bake(prepped, new_data = dev)
oot_woe   <- bake(prepped, new_data = oot)

head(train_woe, 3)
#> # A tibble: 3 × 12
#>   bureau_score income occupation utilization     age inquiries_6m     ltv delinq_12m tenure_months
#>          <dbl>  <dbl>      <dbl>       <dbl>   <dbl>        <dbl>   <dbl>      <dbl>         <dbl>
#> 1        1.05   1.08     -0.0441      -0.220 -0.0791      -0.294  -0.0149      0.276       -0.0700
#> 2        0.270 -0.165    -0.0233       0.140 -0.0791      -0.0572 -0.0149     -0.150        0.145 
#> 3        0.270  0.484    -0.0441       0.279  0.207       -0.0572 -0.0149     -0.150       -0.0700
#> # ℹ 3 more variables: housing <dbl>, channel <dbl>, default_f <fct>
```

## The model

On WoE predictors, logistic regression is the natural choice: the
transform has already linearized each variable against the log-odds, so
what remains is weighting.

``` r

fit <- glm(default_f ~ ., data = train_woe, family = binomial())
round(coef(summary(fit)), 4)
#>               Estimate Std. Error z value Pr(>|z|)
#> (Intercept)     -1.445     0.0204  -70.72        0
#> bureau_score     1.126     0.0368   30.55        0
#> income           1.123     0.0416   27.00        0
#> occupation       1.131     0.0685   16.50        0
#> utilization      1.122     0.0838   13.39        0
#> age              1.128     0.0870   12.97        0
#> inquiries_6m     1.180     0.0849   13.90        0
#> ltv              1.247     0.0903   13.80        0
#> delinq_12m       1.167     0.0863   13.51        0
#> tenure_months    1.147     0.1118   10.26        0
#> housing          1.210     0.1145   10.57        0
#> channel          1.260     0.1168   10.79        0
```

The sign check is the first thing to look at. A WoE of $`+1`$ means one
more log-odds of risk, so **every coefficient should be positive**. A
negative one means a variable is fighting the rest of the model, almost
always through residual correlation.

``` r

sum(coef(fit)[-1] < 0)
#> [1] 0
```

Coefficients clustering near 1.0 are a good sign too: it says the WoE
transform already carried most of the calibration, and the regression is
mostly reweighting rather than repairing.

## Scorecard points

Risk departments deploy points, not log-odds. The standard scaling fixes
a reference score at a reference odds and a *points to double the odds*
(PDO):

``` math
\text{Score} = \text{Offset} + \text{Factor}\times \ln(\text{odds}),
\qquad
\text{Factor} = \frac{\text{PDO}}{\ln 2},
\qquad
\text{Offset} = \text{Score}_0 - \text{Factor}\times\ln(\text{Odds}_0)
```

where $`\text{odds}`$ is good-to-bad. The model’s linear predictor
$`\eta`$ is the log-odds of *default*, the other direction, so the score
is $`\text{Offset} - \text{Factor}\,\eta`$. With 600 points at 50:1 odds
and 20 points to double them:

``` r

pdo <- 20
factor_ <- pdo / log(2)
offset_ <- 600 - factor_ * log(50)

to_score <- function(link) round(offset_ - factor_ * link)

dev$score <- to_score(predict(fit, newdata = train_woe, type = "link"))
oot$score <- to_score(predict(fit, newdata = oot_woe, type = "link"))

summary(dev$score)
#>    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
#>     421     516     539     539     561     659
```

Because the model is linear in WoE, the points decompose additively per
bin, which is what makes a scorecard a table a branch officer can read.

``` r

lead_var <- final_vars[1]
per_bin <- rules[rules$terms == lead_var, c("bin", "woe")]
per_bin$points <- round(-factor_ * coef(fit)[[lead_var]] * per_bin$woe)

lead_var
#> [1] "bureau_score"
per_bin
#> # A tibble: 6 × 3
#>   bin           woe points
#>   <chr>       <dbl>  <dbl>
#> 1 (-Inf;506]  1.05     -34
#> 2 (506;561]   0.618    -20
#> 3 (561;615]   0.270     -9
#> 4 (615;669]  -0.132      4
#> 5 (669;723]  -0.424     14
#> 6 (723;+Inf] -0.995     32
```

## Validation

### Rank ordering out of time

``` r

gains_oot <- obwoe_gains(oot, target = "default", feature = "score",
                         use_column = "direct", n_groups = 10, sort_by = "bin")
gains_oot
#> Gains Table: score 
#> ================================================== 
#> 
#> Observations: 8000  |  Bins: 10
#> Total IV: 1.0180
#> 
#> Performance Metrics:
#>   KS Statistic: 39.10%
#>   Gini Coefficient: -52.80%
#>   AUC: 0.2360
#> 
#>  bin count pos_rate     woe     iv cum_pos_pct    ks lift
#>  G01   802   54.61%  1.6494 0.3885       29.2% 23.6% 2.91
#>  G02   832   34.74%  0.8347 0.0909       48.5% 34.5% 1.85
#>  G03   802   25.44%  0.3907 0.0172       62.1% 39.0% 1.36
#>  G04   818   18.95%  0.0137 0.0000       72.4% 39.1% 1.01
#>  G05   747   16.47% -0.1561 0.0022       80.7% 37.7% 0.88
#>  G06   893   11.65% -0.5576 0.0289       87.6% 32.5% 0.62
#>  G07   735    8.98% -0.8447 0.0496       92.0% 26.6% 0.48
#>  G08   816    7.60% -1.0263 0.0764       96.1% 19.2% 0.41
#>  G09   776    5.28% -1.4103 0.1205       98.9% 10.6% 0.28
#>  G10   779    2.18% -2.3098 0.2438      100.0%  0.0% 0.12
```

Three things to check, in order. The event rate must fall monotonically
from the worst decile to the best — a break means the score does not
rank. KS and Gini must be close to their development values. And the top
decile’s lift is the number the business will quote.

``` r

gains_dev <- obwoe_gains(dev, target = "default", feature = "score",
                         use_column = "direct", n_groups = 10, sort_by = "bin")

data.frame(
  sample = c("development", "out-of-time"),
  ks     = round(c(gains_dev$metrics$ks, gains_oot$metrics$ks), 2),
  gini   = round(c(gains_dev$metrics$gini, gains_oot$metrics$gini), 2),
  auc    = round(c(gains_dev$metrics$auc, gains_oot$metrics$auc), 4)
)
#>        sample    ks   gini    auc
#> 1 development 40.55 -53.85 0.2307
#> 2 out-of-time 39.10 -52.80 0.2360
```

The score rises as risk falls, so as a ranking of defaults its AUC is
below one half and its Gini negative; `1 - AUC` and the absolute Gini
are the figures usually quoted. A drop of more than a few points from
development to out-of-time is the usual signature of overfitting;
holding steady, as here, is what a stable model looks like.

``` r

op <- par(mfrow = c(2, 2), mar = c(4, 4, 2, 1))
plot(gains_oot, type = "cumulative")
plot(gains_oot, type = "ks")
plot(gains_oot, type = "lift")
plot(gains_oot, type = "woe_iv")
```

![](industrial-pipeline_files/figure-html/gains-plot-1.png)

``` r

par(op)
```

### Population stability

PSI compares the distribution of a variable between two periods:

``` math
\mathrm{PSI} = \sum_i (p_i - q_i)\,\ln\frac{p_i}{q_i}
```

which is the same Jeffreys divergence that defines IV, applied to two
vintages of one variable instead of to two classes. The conventional
reading is $`<0.10`$ stable, $`0.10`$–$`0.25`$ worth watching, $`>0.25`$
act.

``` r

psi <- function(p, q) {
  p <- pmax(p, 1e-6)
  q <- pmax(q, 1e-6)
  sum((p - q) * log(p / q))
}

share <- function(x, levels) as.numeric(table(factor(x, levels))) / length(x)

bins_dev <- obwoe_apply(dev, binning, keep_original = FALSE)
bins_oot <- obwoe_apply(oot, binning, keep_original = FALSE)

psi_vars <- vapply(final_vars, function(v) {
  levels <- binning$results[[v]]$bin
  psi(share(bins_dev[[paste0(v, "_bin")]], levels),
      share(bins_oot[[paste0(v, "_bin")]], levels))
}, numeric(1))

score_cuts <- c(-Inf, quantile(dev$score, seq(0.1, 0.9, 0.1)), Inf)
psi_score <- psi(share(cut(dev$score, score_cuts), levels(cut(dev$score, score_cuts))),
                 share(cut(oot$score, score_cuts), levels(cut(dev$score, score_cuts))))

psi_table <- data.frame(
  variable = c("SCORE", final_vars),
  psi = round(c(psi_score, psi_vars), 4),
  row.names = NULL
)
psi_table <- psi_table[order(-psi_table$psi), ]
row.names(psi_table) <- NULL
psi_table
#>         variable    psi
#> 1          SCORE 0.0024
#> 2            ltv 0.0021
#> 3   bureau_score 0.0015
#> 4    utilization 0.0010
#> 5        housing 0.0007
#> 6     occupation 0.0006
#> 7         income 0.0005
#> 8            age 0.0005
#> 9   inquiries_6m 0.0004
#> 10    delinq_12m 0.0004
#> 11 tenure_months 0.0003
#> 12       channel 0.0002
```

Comparing bin shares rather than raw quantiles is deliberate: the bins
are what the model consumes, the comparison works for numerical and
categorical variables alike, and a shift that does not cross a cut point
is a shift the model never sees.

Both vintages come from the same generator here, so everything is stable
by construction. In production this table is the monthly monitoring
report, and the score’s own PSI is the headline.

## Deployment

### To the warehouse

The scoring lives where the data lives.
[`obwoe_sql()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md)
writes the WoE transformation as SQL that reproduces
[`bake()`](https://recipes.tidymodels.org/reference/bake.html) exactly.

``` r

sql <- obwoe_sql(
  binning,
  table        = "risk.applications",
  features     = final_vars,
  keep_columns = c("application_id", "vintage"),
  dialect      = "postgres",
  style        = "view",
  view_name    = "risk.v_application_woe"
)

writeLines(head(strsplit(as.character(sql), "\n")[[1]], 28))
#> -- ---------------------------------------------------------------
#> -- Weight of Evidence transformation
#> -- Generated by OptimalBinningWoE 1.16.0
#> -- Algorithm(s): jedi
#> -- Dialect: postgres
#> -- Interval convention: (lower, upper]  -- upper bound inclusive
#> -- Variables: 11
#> --
#> -- Variable                 Type          Bins        IV
#> --   bureau_score           numerical        6   0.30363
#> --   income                 numerical        6   0.23364
#> --   occupation             categorical      6   0.08234
#> --   utilization            numerical        7   0.05207
#> --   age                    numerical        6   0.05152
#> --   inquiries_6m           numerical        4   0.04894
#> --   ltv                    numerical        6   0.04832
#> --   delinq_12m             numerical        2   0.04735
#> --   tenure_months          numerical        7   0.03292
#> --   housing                categorical      4   0.02902
#> --   channel                categorical      4   0.02779
#> -- ---------------------------------------------------------------
#> CREATE OR REPLACE VIEW risk.v_application_woe AS
#> SELECT
#> application_id,
#> vintage,
#> CASE
#>     WHEN bureau_score IS NULL THEN 0
#>     WHEN bureau_score <= 533 THEN 0.92013806448253188
```

The intervals follow the same half-open $`(a,\,b]`$ convention as
[`bake()`](https://recipes.tidymodels.org/reference/bake.html), cut
points are written at full round-trip precision, and every expression
opens with an explicit `IS NULL` branch — because `NULL <= 5` is `NULL`
in SQL, not `FALSE`, and a missing value would otherwise fall through to
`ELSE`.

Write it out and hand it to the data engineering team:

``` r

obwoe_sql(binning, table = "risk.applications", features = final_vars,
          dialect = "postgres", file = "woe_transform.sql")
```

The linear part goes with it as a small coefficient table:

``` r

data.frame(
  variable = names(coef(fit)),
  beta     = round(as.numeric(coef(fit)), 6),
  row.names = NULL
)
#>         variable   beta
#> 1    (Intercept) -1.445
#> 2   bureau_score  1.126
#> 3         income  1.123
#> 4     occupation  1.131
#> 5    utilization  1.122
#> 6            age  1.128
#> 7   inquiries_6m  1.180
#> 8            ltv  1.247
#> 9     delinq_12m  1.167
#> 10 tenure_months  1.147
#> 11       housing  1.210
#> 12       channel  1.260
```

### To R

For batch scoring in R, the recipe is the artifact. Save it with the
coefficients and the screening decisions so the model can be reproduced
and reviewed later.

``` r

artifact <- list(
  recipe       = prepped,
  coefficients = coef(fit),
  scaling      = c(factor = factor_, offset = offset_),
  screening    = sel,
  built_on     = Sys.Date(),
  package      = as.character(utils::packageVersion("OptimalBinningWoE"))
)
saveRDS(artifact, "scorecard_v1.rds")

score_batch <- function(new_data, artifact) {
  woe <- bake(artifact$recipe, new_data = new_data)
  lp <- as.numeric(cbind(1, as.matrix(woe[names(artifact$coefficients)[-1]])) %*%
                     artifact$coefficients)
  round(artifact$scaling[["offset"]] - artifact$scaling[["factor"]] * lp)
}
```

Pinning the package version matters: bin boundaries are part of the
model, and a model that cannot be reproduced cannot be defended.

## Tuning with tidymodels

[`step_obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md)
is `tunable`, so `max_bins`, `min_bins`, `bin_cutoff` and even the
algorithm can be tuned by cross-validation. The block below is not
evaluated here because it needs the Suggested tidymodels stack.

``` r

library(tidymodels)

rec_tune <- recipe(form, data = dev) |>
  step_obwoe(all_predictors(), outcome = "default_f",
             max_bins = tune(), bin_cutoff = tune())

wf <- workflow() |>
  add_recipe(rec_tune) |>
  add_model(logistic_reg() |> set_engine("glm"))

grid <- grid_regular(obwoe_max_bins(range = c(3L, 10L)),
                     obwoe_bin_cutoff(range = c(0.01, 0.10)),
                     levels = 4)

folds <- vfold_cv(dev, v = 5, strata = default_f)

tuned <- tune_grid(wf, resamples = folds, grid = grid,
                   metrics = metric_set(roc_auc))

final_wf <- finalize_workflow(wf, select_best(tuned, metric = "roc_auc"))
final_fit <- fit(final_wf, data = dev)
```

Two cautions. Cross-validating the binning is the correct thing to do —
binning is supervised, so cut points chosen on the full sample leak the
target — and it is what
[`step_obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md)
inside a `workflow()` gives you for free. But more bins almost always
raise in-sample AUC, so tune against a metric on held-out folds and keep
`max_bins` modest: a scorecard with twelve bins per variable is not a
scorecard anyone will sign.

## Governance checklist

The pipeline above produces, in order, everything a model document
needs:

| Question | Artifact |
|----|----|
| Which variables were considered? | `sel`, one row per candidate |
| Why was each one dropped? | `sel$reason`, `sel$reason_desc` |
| Is each variable’s shape defensible? | `obwoe_select(detail = "full")` |
| Is the model free of leakage? | `IV_SUSPICIOUS` fires above 0.50 |
| Are the predictors independent? | [`obcorr()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obcorr.md) on the WoE space |
| Do the coefficients make sense? | all positive on WoE predictors |
| Does it rank out of time? | gains table on the held-out vintage |
| Will it stay stable? | PSI by variable and on the score |
| Can it be reproduced? | the prepped recipe plus the package version |
| Can it be deployed? | [`obwoe_sql()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md) |

## See also

- [Optimal Binning and Weight of Evidence: A Practical
  Guide](https://evandeilton.github.io/OptimalBinningWoE/articles/introduction.md)
  — the quantities, reading a gains table, choosing an algorithm.
- [`?obwoe_select`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_select.md)
  for the full rule set and reason codes.
- [`?step_obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md)
  for the recipe step, including
  [`tunable()`](https://generics.r-lib.org/reference/tunable.html)
  support.
- [`?obwoe_sql`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md)
  for the SQL contract and the supported dialects.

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
#> [1] recipes_1.4.0            dplyr_1.2.1              OptimalBinningWoE_1.16.0
#> 
#> loaded via a namespace (and not attached):
#>  [1] xfun_0.63           bslib_0.12.0        lattice_0.23-1      vctrs_0.7.3        
#>  [5] tools_4.6.2         generics_0.1.4      parallel_4.6.2      tibble_3.3.1       
#>  [9] pkgconfig_2.0.3     Matrix_1.7-6        data.table_1.18.6.1 RColorBrewer_1.1-3 
#> [13] desc_1.4.3          lifecycle_1.0.5     compiler_4.6.2      farver_2.1.2       
#> [17] textshaping_1.1.0   codetools_0.2-20    DiceDesign_1.10     htmltools_0.5.9    
#> [21] class_7.3-24        sass_0.5.0          yaml_2.3.12         prodlim_2026.03.11 
#> [25] pillar_1.11.1       pkgdown_2.2.1       jquerylib_0.1.4     MASS_7.3-66        
#> [29] cachem_1.1.0        gower_1.0.2         rpart_4.1.27        parallelly_1.50.0  
#> [33] lava_1.11           dials_1.4.5         tidyselect_1.2.1    digest_0.6.39      
#> [37] future_1.83.0       purrr_1.2.2         listenv_1.1.0       splines_4.6.2      
#> [41] fastmap_1.2.0       grid_4.6.2          cli_3.6.6           magrittr_2.0.5     
#> [45] survival_3.8-12     utf8_1.2.6          future.apply_1.21.0 withr_3.0.3        
#> [49] scales_1.4.0        lubridate_1.9.5     timechange_0.4.0    rmarkdown_2.32     
#> [53] globals_0.20.0      otel_0.3.0          nnet_7.3-21         timeDate_4052.112  
#> [57] ragg_1.5.2          evaluate_1.0.5      knitr_1.52          hardhat_1.4.4      
#> [61] rlang_1.3.0         Rcpp_1.1.2          glue_1.8.1          ipred_0.9-16       
#> [65] jsonlite_2.0.0      R6_2.6.1            systemfonts_1.3.5   fs_2.1.0
```
