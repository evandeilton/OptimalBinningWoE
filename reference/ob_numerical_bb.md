# Greedy Minimum-IV Merging for Numerical Variables (named bb)

Performs supervised discretization of continuous numerical variables by
greedy merging: starting from quantile pre-bins, it repeatedly merges
the adjacent pair whose fusion keeps the largest total Information Value
(IV), optionally enforcing monotonicity in Weight of Evidence (WoE).
Despite the name (branch and bound), nothing is branched or bounded and
the search is not exact.

## Usage

``` r
ob_numerical_bb(
  feature,
  target,
  min_bins = 3,
  max_bins = 5,
  bin_cutoff = 0.05,
  max_n_prebins = 20,
  is_monotonic = TRUE,
  convergence_threshold = 1e-06,
  max_iterations = 1000
)
```

## Arguments

- feature:

  A numeric vector representing the continuous predictor variable.
  Missing values (`NA`/`NaN`) get a bin of their own (see "Missing
  values"); `-Inf` and `+Inf` fall in the first and last bin and never
  become a cutpoint.

- target:

  An integer vector of binary outcomes (0/1) corresponding to each
  observation in `feature`. Must have the same length as `feature`.

- min_bins:

  Integer. The minimum number of bins to produce. Must be \\\ge\\ 2.
  Defaults to 3.

- max_bins:

  Integer. The maximum number of bins to produce. Must be \\\ge\\
  `min_bins`. Defaults to 5.

- bin_cutoff:

  Numeric. The minimum fraction of total observations required for a bin
  to be considered valid. Bins with frequency \< `bin_cutoff` will be
  merged with neighbors. Value must be in (0, 1). Defaults to 0.05.

- max_n_prebins:

  Integer. The number of initial quantiles to generate during the
  pre-binning phase. Higher values provide more granular starting points
  but increase computation time. Must be \\\ge\\ `min_bins`. Defaults to
  20.

- is_monotonic:

  Logical. If `TRUE`, the algorithm enforces a strict monotonic
  relationship (increasing or decreasing) between the bin indices and
  their WoE values. This makes the variable more interpretable for
  linear models. Defaults to `TRUE`.

- convergence_threshold:

  Numeric. Accepted for backward compatibility and not used: merging
  always continues until the number of bins reaches `max_bins` (or
  `max_iterations` is exhausted). Defaults to 1e-6.

- max_iterations:

  Integer. Safety limit for the maximum number of merging iterations.
  Defaults to 1000.

## Value

A list containing the binning results:

- `id`: Integer vector of bin identifiers (1 to k).

- `bin`: Character vector of bin labels in interval notation (e.g.,
  `"(0.5;1.2]"`).

- `woe`: Numeric vector of Weight of Evidence for each bin.

- `iv`: Numeric vector of Information Value contribution per bin.

- `count`: Integer vector of total observations per bin.

- `count_pos`: Integer vector of positive cases (target=1) per bin.

- `count_neg`: Integer vector of negative cases (target=0) per bin.

- `cutpoints`: Numeric vector of upper boundaries for the bins
  (excluding Inf).

- `converged`: Logical indicating if the algorithm converged properly.

- `iterations`: Integer count of iterations performed.

- `total_iv`: The total Information Value of the binned variable.

## Details

The algorithm proceeds in several phases:

1.  **Pre-binning:** The numerical feature is initially discretized into
    `max_n_prebins` using quantiles. This handles outliers and provides
    a granular starting point.

2.  **Rare Bin Management:** Bins containing fewer observations than the
    threshold defined by `bin_cutoff` are iteratively merged with their
    nearest neighbors to ensure statistical robustness.

3.  **Monotonicity Enforcement (Optional):** If `is_monotonic = TRUE`,
    the algorithm checks if the WoE trend is strictly increasing or
    decreasing. If not, it simulates merges in both directions to find
    the path that preserves the maximum possible Information Value while
    satisfying the monotonicity constraint.

4.  **Optimization Phase:** The algorithm iteratively merges the
    adjacent pair of bins whose fusion keeps the largest total
    Information Value (the total as reported, all bins renormalized
    after the merge): a greedy merge, not an exhaustive branch-and-bound
    search. With `is_monotonic = TRUE` only merges that add no WoE
    violation compete, unless none qualifies. This process continues
    until the number of bins is reduced to `max_bins`. With
    `is_monotonic = TRUE` the returned WoE is monotonic unless that
    would require fewer than `min_bins` bins.

**Information Value (IV) Interpretation:**

- \\\< 0.02\\: Not predictive

- \\0.02 \text{ to } 0.1\\: Weak predictive power

- \\0.1 \text{ to } 0.3\\: Medium predictive power

- \\0.3 \text{ to } 0.5\\: Strong predictive power

- \\\> 0.5\\: Suspiciously high (check for leakage)

## Missing values

Missing values of `feature` (`NA` and `NaN`) always get a bin of their
own, whatever their number, labeled `"NA"`, placed last and flagged by
`is_na_bin`; it is never merged with another bin. The engine bins the
other rows, so `cutpoints` and the other bins are those of the
non-missing rows. With that bin present, `woe`, `iv` and `total_iv` of
every bin are computed over all rows by the formula of
[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
(smoothing 0.5, the missing-value bin counted among the bins; one class
against the rest for a multinomial target), the engine's own values are
kept in `woe_engine`, `iv_engine` and `total_iv_engine`, and other
per-bin fields are `NA` for that bin. The engines that report no
`total_iv` (`ob_numerical_fast_mdlp`, `ob_numerical_fetb`,
`ob_numerical_jedi` and `ob_numerical_jedi_mwoe`) gain one, and their
`total_iv_engine` is the sum of `iv_engine`. The engine's scalar
summaries, such as `gini`, `ks`, `monotonic`, `total_divergence` and
`total_iv_corrected`, describe the non-missing rows only, while
`total_iv` covers all rows. Without missing values the output is the
engine's. A feature whose values are all missing, or whose non-missing
rows lack a target class, is an error.

## Examples

``` r
# Example: Binning a variable with a sigmoid relationship to target
set.seed(123)
n <- 1000
# Generate feature
feature <- rnorm(n)

# Generate target based on logistic probability
prob <- 1 / (1 + exp(-2 * feature))
target <- rbinom(n, 1, prob)

# Perform Optimal Binning
result <- ob_numerical_bb(feature, target,
  min_bins = 3,
  max_bins = 5,
  is_monotonic = TRUE
)

# Check results
print(data.frame(
  Bin = result$bin,
  Count = result$count,
  WoE = round(result$woe, 4),
  IV = round(result$iv, 4)
))
#>                     Bin Count     WoE     IV
#> 1      (-Inf;-1.267328]   100 -3.2793 0.5980
#> 2 (-1.267328;-0.486452]   200 -1.6732 0.4504
#> 3  (-0.486452;0.373732]   350 -0.1696 0.0100
#> 4   (0.373732;1.254752]   250  1.4516 0.4567
#> 5       (1.254752;+Inf]   100  3.7215 0.7293

cat("Total IV:", result$total_iv, "\n")
#> Total IV: 2.244419 
```
