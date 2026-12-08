# Automated Variable Selection for Weight of Evidence Scorecards

Screens every binned feature of an `"obwoe"` model against the two
criteria that govern variable admission in credit risk practice:
**predictive strength**, measured by the Information Value and graded
with the Siddiqi (2006) bands, and **guaranteed rank ordering**,
measured by monotonicity of the bin event rate. The function never drops
rows: a base with 500 candidate variables yields 500 rows, each carrying
a selection flag and the exact reason behind the decision, so the
analyst can override the automatic verdict at will.

## Usage

``` r
obwoe_select(
  obj,
  detail = c("summary", "full"),
  iv_min = 0.02,
  iv_max = 0.5,
  require_monotonic = c("numeric", "all", "none"),
  monotonicity = c("weak", "strict"),
  min_bins = 2L,
  max_bins = Inf,
  min_bin_pct = 0,
  allow_degenerate = FALSE,
  top_n = NULL,
  sort_by = c("iv", "ks", "gini", "auc", "feature", "none"),
  decreasing = TRUE,
  bin_separator = "%;%",
  data = NULL,
  iv_folds = NULL,
  iv_use = c("in_sample", "oof"),
  seed = NULL
)
```

## Arguments

- obj:

  An object of class `"obwoe"` returned by
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md).
  The target must be binary; multinomial models are reported as
  unsupported rather than silently mis-scored.

- detail:

  Character string controlling the granularity of the result:

  `"summary"`

  :   One row per feature with its headline metrics and the selection
      verdict (default).

  `"full"`

  :   One row per feature *and* optimized bin, carrying the complete
      gains table of every variable alongside the feature-level verdict.

- iv_min:

  Numeric. Minimum admissible total Information Value (inclusive),
  in-sample or out-of-fold as chosen by `iv_use`. Default `0.02`, the
  *Unpredictive*/*Weak* boundary. A missing IV fails this rule.

- iv_max:

  Numeric. Exclusive upper bound on the total Information Value chosen
  by `iv_use`. Default `0.50`, the *Suspicious* threshold: variables at
  or above it are rejected because such strength usually signals target
  leakage rather than genuine signal. Use `Inf` to disable.

- require_monotonic:

  Character string selecting where the ordering constraint applies:

  `"numeric"`

  :   Only numerical features must be monotonic (default). Nominal
      categories carry no intrinsic order, so their bins can always be
      sorted by WoE and are trivially rank-orderable.

  `"all"`

  :   Categorical features must also be monotonic in the bin order
      returned by the algorithm.

  `"none"`

  :   The ordering constraint is reported but not enforced.

- monotonicity:

  Character string. `"weak"` (default) accepts non-decreasing or
  non-increasing profiles; `"strict"` rejects ties between adjacent
  bins.

- min_bins:

  Integer. Minimum number of bins a feature must have to be selected.
  Default `2`.

- max_bins:

  Numeric. Maximum admissible number of bins. Default `Inf`.

- min_bin_pct:

  Numeric in \\\[0, 1)\\. Minimum share of the smallest bin, the
  missing-value and special-value bins left out, among the rows that are
  neither missing nor special (the `min_bin_pct` column of the result).
  Default `0` (no constraint); `0.05` is the usual scorecard convention.

- allow_degenerate:

  Logical. If `FALSE` (default), features with a degenerate bin, one
  holding no events or no non-events, are rejected: its WoE rests on the
  smoothing constant (`woe_smoothing` of
  [`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md))
  rather than on observed rows of both classes, and is undefined when
  that constant is `0`. Only the bins of the engine's partition are
  checked; the missing-value and special-value bins hold whatever rows
  carry those values and are exempt.

- top_n:

  Integer or `NULL` (default). When supplied, only the `top_n` best
  features among those passing every rule stay selected; the remainder
  are flagged `"NOT_IN_TOP_N"`. Ranking follows `sort_by`, falling back
  to alphabetical order when `sort_by` names no metric.

- sort_by:

  Character string giving the ordering of the output and the ranking
  used by `top_n`: `"iv"` (default), `"ks"`, `"gini"`, `"auc"`,
  `"feature"` or `"none"`.

- decreasing:

  Logical. Sort the output in decreasing order? Default `TRUE`; ignored
  when `sort_by` is `"feature"` or `"none"`. It affects presentation
  only: `rank` and the `top_n` cut always keep the highest values of the
  ranking metric.

- bin_separator:

  Character string separating merged categories inside a categorical bin
  label. Default `"%;%"`, matching
  [`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md).
  When the argument is not supplied, the separator recorded in `obj`
  (the one it was fitted with) is used.

- data:

  A `data.frame` holding the target and the binned features, normally
  the data `obj` was fitted on. Required when `iv_folds` is set; not
  used otherwise.

- iv_folds:

  `NULL` (default) or a whole number \\k \ge 2\\. When set, the
  out-of-fold IV of every feature is computed by \\k\\-fold
  cross-validation on `data` and reported as `iv_oof` (see "Out-of-fold
  Information Value" in Details). \\k\\ may not exceed the number of
  rows of the minority class.

- iv_use:

  Which IV `iv_min`, `iv_max`, the `"iv"` ranking of `sort_by` and the
  `quality` tiers use: `"in_sample"` (default, `total_iv`) or `"oof"`
  (`iv_oof`, requires `iv_folds`). `iv_class` always grades `total_iv`.

- seed:

  `NULL` (default) or a whole number. When supplied, the folds are drawn
  after `set.seed(seed)` and the session's random number generator state
  is restored afterwards, so the result is reproducible and the caller's
  random stream is unchanged. With `NULL` the folds are drawn from the
  session's random stream.

## Value

A tibble (class `"tbl_df"`, which inherits from `data.frame`), whether
or not data.table is installed.

With `detail = "summary"` the table holds one row per feature:

|  |  |
|----|----|
| **Column** | **Meaning** |
| `feature` | Variable name |
| `type` | `"numerical"` or `"categorical"` |
| `algorithm` | Binning algorithm used |
| `n_bins` | Number of optimized bins |
| `n_obs`, `n_pos`, `n_neg` | Population and class counts |
| `event_rate` | Overall event rate |
| `total_iv` | Total Information Value, as fitted (in-sample) |
| `iv_oof` | Out-of-fold Information Value; present only when `iv_folds` is set |
| `iv_oof_folds` | Number of folds averaged into `iv_oof` (folds where the binning of the feature failed are left out); present only when `iv_folds` is set |
| `iv_class` | Siddiqi strength band; `"Undefined"` when the IV is `NA` or infinite (`woe_smoothing = 0` with a bin lacking events or non-events), `"Error"` when the binning failed |
| `ks` | Kolmogorov-Smirnov statistic of the WoE score in \\\[0, 1\]\\ |
| `gini`, `auc` | AUC of the WoE score and \\2 AUC - 1\\ (proportions) |
| `max_lift` | Largest bin lift over the base rate |
| `min_bin_pct`, `min_bin_count` | Size of the smallest bin, the missing-value and special-value bins left out; `min_bin_pct` is its share of the rows that are neither missing nor special. Both equal the columns of the same name in the [`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md) summary |
| `n_degenerate_bins` | Bins with zero events or zero non-events, the missing-value and special-value bins left out |
| `woe_min`, `woe_max`, `woe_range` | Spread of the WoE profile |
| `monotonic`, `monotonic_strict` | Event-rate ordering flags |
| `monotonic_direction` | `"increasing"`, `"decreasing"`, `"constant"` or `"non-monotonic"` |
| `n_violations` | Adjacent pairs breaking the dominant trend |
| `spearman` | Rank correlation between bin order and event rate |
| `woe_monotonic` | Ordering of the WoE actually applied |
| `converged`, `iterations` | Optimizer diagnostics |
| `error`, `error_msg` | Binning failure flag and message |
| `quality` | Excellence tier (see Details) |
| `selected` | **Selection flag** |
| `reason` | **Machine-readable reason codes** |
| `reason_desc` | **Human-readable justification** |
| `rank` | Position under `sort_by` among selectable features |

With `detail = "full"` the table holds one row per feature *and*
optimized bin. Each row carries the gains table produced by
[`obwoe_gains_score`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_gains_score.md)
(`count`, `pos`, `neg`, `pos_rate`, `lift`, `cum_pos_perc`, `precision`,
`recall`, `f1_score`, `kl_divergence`, `js_divergence`, and so on), with
`woe`, `iv` and `total_iv` replaced by the fitted values, plus:

|  |  |
|----|----|
| `bin_id`, `bin` | Bin position and label |
| `bin_lower`, `bin_upper` | Interval bounds of a numerical bin, on the half-open convention \\(lower, upper\]\\; `NA` for the missing-value and special-value bins |
| `n_categories`, `categories` | Categories merged into a categorical bin |
| `is_na_bin` | `TRUE` for the missing-value bin |
| `is_special_bin` | `TRUE` for a special-value bin |
| `woe_model` | The fitted WoE, the value applied by [`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md) (equal to `woe`) |
| `ks_bin` | Cumulative KS *at* this bin (the gains-table `ks`), renamed so that `ks` keeps its feature-level meaning |

The feature-level verdict (`iv_oof` and `iv_oof_folds` when computed,
`iv_class`, `ks`, `gini`, `auc`, the monotonicity flags, `quality`,
`selected`, `reason`, `reason_desc`, `rank`) is repeated on every bin
row. Variables whose binning failed have no bins and appear as a single
placeholder row, so the row count never hides a candidate variable.

## Details

### Predictive strength

The Information Value of a binned variable aggregates the divergence
between the event and non-event distributions:

\$\$IV = \sum\_{i=1}^{k} (p_i - q_i) \ln(p_i / q_i), \qquad p_i =
\frac{n\_{1,i} + a}{N_1 + a k}, \quad q_i = \frac{n\_{0,i} + a}{N_0 + a
k}\$\$

where \\n\_{1,i}\\ and \\n\_{0,i}\\ are the event and non-event counts
of bin \\i\\ (the missing-value bin included) and \\a\\ is
`woe_smoothing` of
[`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md).
This is the symmetrized Kullback-Leibler divergence (Jeffreys
divergence) between the two conditional distributions. `total_iv` is
read from the fitted model, so it equals `summary(obj)` and
[`obwoe_gains`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_gains.md);
objects whose results lack `is_na_bin` report their stored total IV.

Bands follow Siddiqi (2006): \\IV \< 0.02\\ unpredictive, \\\[0.02,
0.10)\\ weak, \\\[0.10, 0.30)\\ medium, \\\[0.30, 0.50)\\ strong, \\\ge
0.50\\ suspicious. The upper band is excluded by default: an IV above
0.5 on a single variable is, in practice, far more often a symptom of
leakage than of a genuinely dominant predictor.

The IV is computed on the data the binning was fitted on. It grows with
the number of bins and, for categorical variables, with the number of
levels, so a fine partition or a high-cardinality variable can rank high
on in-sample IV alone; in-sample IV overstates the predictive value of a
binning. `iv_oof` (argument `iv_folds`) is the held-out estimate.

### Out-of-fold Information Value

With `iv_folds = k`, the rows of `data` are split into \\k\\ folds
stratified by the target. For each fold \\f\\, the binning of every
feature is refitted on the other \\k - 1\\ folds with the settings
stored in `obj` (algorithm, `min_bins`, `max_bins`, `control` including
`woe_smoothing`, `min_level_count` and `special_values`,
`algorithm_args`, and the event level). The held-out rows are mapped to
the training bins by the rules of
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md):
missing values to the missing-value bin, special codes to their bins,
pooled and unseen categories to the `"(other)"` bin. Held-out rows in no
training bin (a missing value or an unseen category the training fold
has no bin for) form one extra cell with WoE 0, the value
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
gives them by default. With \\w_j^{train}\\ the training-fold WoE of bin
\\j\\, \\b_j\\ and \\g_j\\ the held-out event and non-event counts of
cell \\j\\, \\B\\ and \\G\\ their totals, \\J\\ the number of cells and
\\a\\ = `woe_smoothing`,

\$\$IV_f = \sum\_{j=1}^{J} (p_j - q_j)\\ w_j^{train}, \qquad p_j =
\frac{b_j + a}{B + a J}, \quad q_j = \frac{g_j + a}{G + a J}\$\$

and `iv_oof` is the mean of \\IV_f\\ over the folds. A binning that
carries no signal gives `iv_oof` near zero or negative however large its
in-sample IV, because the held-out shares do not follow the training
WoE. Since the binning is refitted in each fold, `iv_oof` evaluates the
binning procedure rather than the single partition in `obj`, and can
exceed `total_iv` when the fit on all rows found a weaker partition than
the fold fits. A fold where the binning of a feature fails is left out
of that feature's mean, with a warning that quotes the error of any
refit that stopped; warnings and messages of the refits themselves are
not repeated. The fold assignment and the per-fold values are stored in
the `"obwoe_criteria"` attribute (`fold_id`, the fold of each row of
`data`, and `iv_oof_by_fold`, a features by folds matrix).

### Guaranteed ordering

A variable is rank-ordering when its event rate moves in one direction
across the bin sequence. Writing the bin odds as \\\theta_i = n\_{1,i} /
n\_{0,i}\\, both quantities used in scorecards are strictly increasing
transformations of \\\theta_i\\:

\$\$\pi_i = \frac{n\_{1,i}}{n\_{1,i} + n\_{0,i}} = \frac{\theta_i}{1 +
\theta_i}, \qquad WoE_i = \ln \theta_i + \ln \frac{N_0}{N_1}\$\$

so monotonicity of the event rate \\\pi_i\\ and of the empirical WoE are
the same statement. The check is therefore performed once, on \\\pi_i\\,
which stays finite even when a bin holds a single class; the ordering of
the WoE actually applied by the algorithm is reported separately in
`woe_monotonic`.

The missing-value bin (`is_na_bin`) and the special-value bins
(`is_special_bin`) have no place in the bin order and are left out of
the monotonicity checks. They are also left out of the degenerate-bin
count: a missing-value bin of a few rows, all of one class, does not by
itself reject a feature.

For numerical variables the bin sequence is intrinsic (ordered
intervals), making monotonicity a genuine constraint. For nominal
categorical variables the sequence is a free relabeling, so a
non-monotonic profile can always be repaired by sorting; the default
`require_monotonic = "numeric"` reflects this asymmetry.

### Discrimination metrics

`ks`, `auc` and `gini` describe the *deployed* score, that is the fitted
WoE of each bin (the missing-value bin included) — exactly what
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
writes out and what a downstream logistic regression consumes. `auc` is
the AUC of the WoE score, where a larger WoE indicates a higher event
rate. Bins are sorted by decreasing WoE and merged when tied, then

\$\$KS = \max_i \left\| F_1(i) - F_0(i) \right\|, \qquad AUC =
\frac{1}{N_1 N_0} \sum_i n\_{1,i} \left( \sum\_{j : s_j \< s_i}
n\_{0,j} + \tfrac{1}{2} n\_{0,i} \right), \qquad Gini = 2\\AUC - 1\$\$

where \\s_i\\ is the bin WoE and \\F_1, F_0\\ are the cumulative event
and non-event distributions in that order. The AUC expression is the
tie-corrected Mann-Whitney U statistic and reproduces, to machine
precision, both the trapezoidal area under the binned ROC curve and the
rank-based AUC computed on the WoE-transformed observations, ties
counted one half. Ranking by WoE rather than by bin id makes `ks` the
true KS of the transformed variable even when the binning is not
monotonic. The three metrics are `NA` when a non-empty bin has an
undefined WoE (`woe_smoothing = 0` with a bin lacking events or
non-events). They are the values
[`obwoe_gains`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_gains.md)
reports (there `ks` and `gini` in percent).

### Excellence tiers

`quality` summarizes how cleanly the algorithm categorized a variable:

|  |  |
|----|----|
| **Tier** | **Definition** |
| `Excellent` | Selected, strictly monotonic, \\IV \ge 0.10\\, at least 3 bins, no degenerate bin, `min_bin_pct` \\\ge 0.05\\ |
| `Good` | Selected, monotonic, \\IV \ge 0.10\\ |
| `Fair` | Selected under every active rule but failing one of the structural refinements above |
| `Rejected` | Not selected |

### Reason codes

`reason` concatenates every violated rule with `";"`, so a variable
rejected on two counts reports both:

|  |  |
|----|----|
| `OK` | Passed every active rule |
| `BINNING_ERROR` | The algorithm failed on this variable |
| `IV_UNDEFINED` | The IV is `NA` or infinite, e.g. `woe_smoothing = 0` with a bin lacking events or non-events, or an out-of-fold IV with no successful fold |
| `IV_BELOW_MIN` | \\IV \<\\ `iv_min` |
| `IV_SUSPICIOUS` | \\IV \ge\\ `iv_max` (leakage risk) |
| `NOT_MONOTONIC` | Event rate not ordered across bins |
| `TOO_FEW_BINS` | Fewer bins than `min_bins` |
| `TOO_MANY_BINS` | More bins than `max_bins` |
| `SMALL_BIN` | Smallest engine bin below `min_bin_pct` (see `min_bin_pct` in Value) |
| `DEGENERATE_BIN` | A bin other than the missing-value and special-value bins holds no events or no non-events |
| `NOT_IN_TOP_N` | Passed the rules but ranked below `top_n` |

## References

Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
Intelligent Credit Scoring. *John Wiley & Sons*.
[doi:10.1002/9781119201731](https://doi.org/10.1002/9781119201731)

Thomas, L. C., Edelman, D. B., & Crook, J. N. (2002). Credit Scoring and
Its Applications. *SIAM Monographs on Mathematical Modeling and
Computation*.
[doi:10.1137/1.9780898718317](https://doi.org/10.1137/1.9780898718317)

Hand, D. J., & Till, R. J. (2001). A Simple Generalisation of the Area
Under the ROC Curve for Multiple Class Classification Problems. *Machine
Learning*, 45(2), 171-186.
[doi:10.1023/A:1010920819831](https://doi.org/10.1023/A%3A1010920819831)

Kullback, S., & Leibler, R. A. (1951). On Information and Sufficiency.
*The Annals of Mathematical Statistics*, 22(1), 79-86.
[doi:10.1214/aoms/1177729694](https://doi.org/10.1214/aoms/1177729694)

## See also

[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
for fitting the binning,
[`obwoe_sql`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md)
for exporting the selected variables as SQL,
[`obwoe_gains_score`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_gains_score.md)
for the underlying bin-level engine,
[`summary.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/summary.obwoe.md)
for the compact model overview.

## Examples

``` r
# \donttest{
set.seed(42)
n <- 2000
df <- data.frame(
  age = rnorm(n, 40, 12),
  income = exp(rnorm(n, 10, 0.7)),
  noise = rnorm(n),
  region = sample(c("N", "S", "E", "W"), n, replace = TRUE)
)
df$target <- rbinom(n, 1, plogis(-1.2 + 0.05 * (df$age - 40)))

model <- obwoe(df, target = "target", max_bins = 6)

# One row per variable, every candidate kept
sel <- obwoe_select(model)
sel[, c("feature", "total_iv", "iv_class", "ks", "monotonic", "selected", "reason")]
#> # A tibble: 4 × 7
#>   feature total_iv iv_class         ks monotonic selected reason      
#>   <chr>      <dbl> <fct>         <dbl> <lgl>     <lgl>    <chr>       
#> 1 age      0.225   Medium       0.186  TRUE      TRUE     OK          
#> 2 noise    0.00557 Unpredictive 0.0185 TRUE      FALSE    IV_BELOW_MIN
#> 3 income   0.00248 Unpredictive 0.0245 TRUE      FALSE    IV_BELOW_MIN
#> 4 region   0.00142 Unpredictive 0.0181 TRUE      FALSE    IV_BELOW_MIN

# Full gains detail for every optimized bin
det <- obwoe_select(model, detail = "full")
head(det[, c("feature", "bin", "count", "pos_rate", "woe", "iv", "selected")])
#> # A tibble: 6 × 7
#>   feature bin                             count pos_rate    woe      iv selected
#>   <chr>   <chr>                           <dbl>    <dbl>  <dbl>   <dbl> <lgl>   
#> 1 age     (-Inf;29.6635215374627]           400    0.115 -0.811 0.103   TRUE    
#> 2 age     (29.6635215374627;31.961509266…   100    0.18  -0.274 0.00351 TRUE    
#> 3 age     (31.9615092663081;35.305334570…   200    0.2   -0.156 0.00234 TRUE    
#> 4 age     (35.3053345704753;42.561022603…   500    0.206 -0.125 0.00377 TRUE    
#> 5 age     (42.5610226034387;52.019256728…   500    0.262  0.188 0.00923 TRUE    
#> 6 age     (52.0192567282994;+Inf]           300    0.387  0.761 0.103   TRUE    

# Screen on the out-of-fold IV (5 folds) instead of the in-sample IV
oof <- obwoe_select(model,
  data = df, iv_folds = 5, iv_use = "oof", seed = 1
)
oof[, c("feature", "total_iv", "iv_oof", "selected")]
#> # A tibble: 4 × 4
#>   feature total_iv    iv_oof selected
#>   <chr>      <dbl>     <dbl> <lgl>   
#> 1 age      0.225    0.200    TRUE    
#> 2 noise    0.00557 -0.000465 FALSE   
#> 3 income   0.00248 -0.00342  FALSE   
#> 4 region   0.00142 -0.00727  FALSE   

# Stricter policy: monotonic everywhere, 5% minimum bin, top 10 by KS
strict <- obwoe_select(model,
  require_monotonic = "all", monotonicity = "strict",
  min_bin_pct = 0.05, top_n = 10, sort_by = "ks"
)
# }
```
