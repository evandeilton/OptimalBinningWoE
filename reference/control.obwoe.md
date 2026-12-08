# Control Parameters for Optimal Binning Algorithms

Constructs a validated list of control parameters for the
[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
master interface. These parameters govern the behavior of all supported
binning algorithms, including convergence criteria, minimum bin sizes,
and optimization limits.

## Usage

``` r
control.obwoe(
  bin_cutoff = 0.05,
  max_n_prebins = 20,
  convergence_threshold = 1e-06,
  max_iterations = 1000,
  bin_separator = "%;%",
  verbose = FALSE,
  monotonic_trend = "engine",
  woe_smoothing = 0.5,
  min_level_count = 20L,
  enforce_constraints = FALSE,
  special_values = NULL,
  ...
)
```

## Arguments

- bin_cutoff:

  Numeric value in \\(0, 1)\\ specifying the minimum proportion of the
  observations the engine bins (neither missing nor special) that a bin
  should contain. Engines aim for it in their own ways and some return
  smaller bins;
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
  reports such bins (see "Binning constraints" there) and merges them
  when `enforce_constraints = TRUE`. Serves as a regularization
  mechanism to prevent overfitting and ensure statistical stability of
  WoE estimates. Recommended range: 0.02 to 0.10 for numerical features.
  For categorical features with many levels the default can cost
  predictive power: compare lower values on held-out data (see Details).
  Default is 0.05 (5%).

- max_n_prebins:

  Integer specifying the maximum number of initial bins created before
  optimization. For high-cardinality categorical features, categories
  with similar event rates are pre-merged until this limit is reached.
  Higher values preserve more granularity but increase computational
  cost. Typical range: 10 to 50. Default is 20.

- convergence_threshold:

  Numeric value specifying the tolerance for algorithm convergence.
  Iteration stops when the absolute change in Information Value between
  successive iterations falls below this threshold: \\\|IV\_{t} -
  IV\_{t-1}\| \< \epsilon\\. Smaller values yield more precise solutions
  at higher computational cost. Typical range: \\10^{-4}\\ to
  \\10^{-8}\\. Default is \\10^{-6}\\.

- max_iterations:

  Integer specifying the maximum number of optimization iterations.
  Prevents infinite loops in degenerate cases. If the algorithm does not
  converge within this limit, it returns the best solution found.
  Typical range: 100 to 10000. Default is 1000.

- bin_separator:

  Character string used to concatenate category names when multiple
  categories are merged into a single bin. Should be a string unlikely
  to appear in actual category names. Default is `"%;%"`.

- verbose:

  Logical indicating whether to print progress messages during feature
  processing. Useful for debugging or monitoring long-running jobs.
  Default is `FALSE`.

- monotonic_trend:

  Character string. Shape requested for the WoE across bins, translated
  into each engine's own argument:

  `"engine"`

  :   (default) passes nothing, so every engine runs with its own
      default.

  `"auto"`

  :   monotone, in the direction the engine chooses from the data.

  `"ascending"`, `"descending"`

  :   monotone in the given direction (WoE increasing or decreasing
      along the bins).

  `"none"`

  :   no shape constraint.

  `"peak"`, `"valley"`

  :   increasing then decreasing, or decreasing then increasing.

  A value other than `"engine"` that the chosen engine cannot honor is
  an error; it is never replaced by a different request. The table of
  engines and the values they honor is in the "Monotonic trend" section
  of
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md).

- woe_smoothing:

  Single finite number \\a \ge 0\\. Smoothing constant of the reported
  WoE and IV. With \\b_j\\ events and \\g_j\\ non-events in bin \\j\\ of
  \\J\\ (the special-value and missing-value bins included), \\B = \sum
  b_j\\ and \\G = \sum g_j\\, \\p_j = (b_j + a)/(B + aJ)\\, \\q_j =
  (g_j + a)/(G + aJ)\\, \\WoE_j = \ln(p_j/q_j)\\ and \\IV_j = (p_j -
  q_j) WoE_j\\. The value 0 gives the unsmoothed definition: a bin
  without events or without non-events then has `NA` WoE and IV, the
  feature has `NA` total IV, and a warning names it. Negative values are
  an error. Default is 0.5.

- min_level_count:

  Single non-negative integer. Levels of a categorical feature with
  fewer non-missing rows than this are pooled into one level labeled
  `"(other)"` before the engine runs (a suffix is added if a real level
  already has that label); the pooled level takes part in the search as
  a normal level.
  [`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md),
  `bake()` and
  [`obwoe_sql`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md)
  map the pooled levels and levels unseen at fit time to the bin that
  holds `"(other)"`. `0` disables pooling. Numerical features are not
  affected, and missing values are never pooled: they keep a bin of
  their own. Default is 20.

- enforce_constraints:

  Single logical. If `TRUE`, after the engine returns, the smallest
  engine bin holding less than `bin_cutoff` of the rows the engine
  binned (the first one on ties) is merged into the bin with the closest
  event rate: one of its two neighbors for a numerical feature, any
  other bin for a categorical one. Ties go to the smaller bin, then to
  the earlier one; for a multinomial target the distance is the total
  variation distance between the class shares. This repeats until no bin
  is below the cutoff or `min_bins` bins remain. The special-value and
  missing-value bins are never merged. A merge drops the cut point
  between the two bins (numerical) or joins their level sets
  (categorical); labels, counts, WoE and IV are then recomputed, the
  engine's per-bin values (`woe_engine`, `iv_engine` and the other
  engine fields) are `NA` for merged bins, `total_iv_engine` keeps the
  engine's total, and the number of merges is reported as
  `n_post_merges`. `FALSE` (default) keeps the engine's partition.

- special_values:

  Special codes of numerical features, such as `-1` for "not applicable"
  or `999999` for "not informed". `NULL` (default) declares none; a
  numeric vector declares the same codes for every numerical feature; a
  named list of numeric vectors declares codes per feature (features not
  named get none); a named vector is an error. Codes must be finite, not
  missing and distinct; the names of a list must be features of the
  [`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
  call, and naming a categorical feature is an error (a numeric vector
  is not applied to categorical features). Rows whose value equals a
  code (exact equality of doubles) are set aside before the engine runs,
  like missing values, and each code present in the data gets a bin of
  its own, labeled `"special:<value>"`, that is never merged. See
  "Missing and special values" in
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md).

- ...:

  Not used. Any argument not listed above is an error; arguments of a
  specific engine go through `obwoe(algorithm_args = list(...))`.

## Value

An S3 object of class `"obwoe_control"` containing all specified
parameters. This object is validated and can be passed directly to
[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md).

## Details

### Parameter Impact on Results

**bin_cutoff**: Lower values allow smaller bins, which may capture
subtle patterns but risk unstable WoE estimates. The variance of WoE
estimates increases as \\1/n_i\\ where \\n_i\\ is the bin size.
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
reports every WoE with the Laplace smoothing set by `woe_smoothing`,
which keeps small bins finite. A larger `woe_smoothing` pulls the event
and non-event shares of every bin toward \\1/J\\, so all WoE values tend
to 0 as it grows, although a single bin's WoE need not move toward 0 at
every step. The smoothing each engine applies internally affects only
`woe_engine` and `iv_engine`.

**bin_cutoff and high-cardinality categorical features**: the default of
0.05 is not neutral for a categorical feature with many levels. In
`jedi`, the default engine, levels that hold less than `bin_cutoff` of
the rows are pooled into one bin before the optimization, whatever their
event rates (the `min_bins` most frequent rare levels keep bins of their
own). Other engines treat rare levels in their own ways, for example by
merging a rare level with the level of closest event rate. The pooled
bin can be very heterogeneous, and it costs IV, in-sample as well as on
new data.

In a census-income case study (UCI Census-Income (KDD) data,
[doi:10.24432/C5N30T](https://doi.org/10.24432/C5N30T) ; target income
above 50,000, 143,531 adults in the fitting sample, IV measured on the
held-out file, `jedi` with `min_bins = 2` and `max_bins = 6`), 11 of the
16 education levels were pooled into one bin, putting "Less than 1st
grade" (0.1% events) together with "Doctorate degree" (52%). Held-out IV
for education was 0.67 at `bin_cutoff = 0.05` and 1.27 at 0.005; for the
47-level detailed occupation it was 0.97 and 1.64.

Any other default would move the fitted cut points of every feature, so
the cutoff is a per-feature choice: for a categorical feature with many
levels, fit at a few cutoffs (for example 0.05, 0.02 and 0.005) and
compare the IV on held-out data. In-sample IV cannot warn you off a
cutoff that is too low, because smaller bins never lower it. Stop
lowering the cutoff once the held-out IV stops improving: bins of fewer
than ~30 observations give unstable WoE estimates.

**max_n_prebins**: Critical for categorical features with many levels.
If a feature has 100 categories, setting `max_n_prebins = 20` will
pre-merge similar categories into 20 groups before optimization.

For *numerical* features this parameter is a modeling decision, not an
implementation detail, and the default of 20 is not neutral. Pre-binning
runs before any algorithm sees the data, so a heavy-tailed variable
whose signal sits in the upper tail can have that tail smeared across a
single quantile cell and lost before optimization begins. The effect is
silent: the fit reports `converged = TRUE` and no warning.

Benchmarks on two open datasets (76,020 x 369 and 590,540 x 454,
five-fold held-out IV, `min_bins` and `max_bins` held fixed) show the
size of it. Raising `max_n_prebins` from 20 to 200 moved the median
held-out IV of heavy-tailed numerical predictors by **+129%** and
**+39%** respectively, while leaving discrete and categorical predictors
untouched. The bin count barely moved, so this is the placement of cut
points changing, not extra splits.

It moves results in **both** directions, so no larger default is better
for every predictor. On one of the two benchmarks, raising it improved
the portfolio but cost 15% of held-out IV on the twenty-five strongest
predictors – exactly the ones a scorecard would keep – while inflating
IV on weak predictors no model would select. No cheap rule separated the
two cases: gating on the tail ratio worked cleanly on one dataset and
captured almost nothing on the other, and for roughly half of all
predictors the default of 20 was already the best value tested.

The practical advice is therefore per-variable rather than global: leave
the default, and tune it against *held-out* data for continuous
predictors with a long tail. Tuning on in-sample IV will always favor
more resolution and is not evidence of anything.

**convergence_threshold**: Trade-off between precision and speed. For
exploratory analysis, \\10^{-4}\\ is sufficient. For production models
requiring reproducibility, use \\10^{-8}\\ or smaller.

## See also

[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
for the main binning interface.

## Examples

``` r
# Default control parameters
ctrl_default <- control.obwoe()
print(ctrl_default)
#> $bin_cutoff
#> [1] 0.05
#> 
#> $max_n_prebins
#> [1] 20
#> 
#> $convergence_threshold
#> [1] 1e-06
#> 
#> $max_iterations
#> [1] 1000
#> 
#> $bin_separator
#> [1] "%;%"
#> 
#> $verbose
#> [1] FALSE
#> 
#> $monotonic_trend
#> [1] "engine"
#> 
#> $woe_smoothing
#> [1] 0.5
#> 
#> $min_level_count
#> [1] 20
#> 
#> $enforce_constraints
#> [1] FALSE
#> 
#> $special_values
#> NULL
#> 
#> attr(,"class")
#> [1] "obwoe_control"

# Conservative settings for production
ctrl_production <- control.obwoe(
  bin_cutoff = 0.03,
  max_n_prebins = 30,
  convergence_threshold = 1e-8,
  max_iterations = 5000
)

# Aggressive settings for exploration
ctrl_explore <- control.obwoe(
  bin_cutoff = 0.01,
  max_n_prebins = 50,
  convergence_threshold = 1e-4,
  max_iterations = 500
)
```
