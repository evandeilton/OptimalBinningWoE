# Greedy WoE Merging for Numerical Variables (named dp)

Performs supervised discretization of continuous numerical variables by
greedy merging of adjacent bins with the closest Weight of Evidence.
Despite the name, no dynamic program is solved and the search is not
exact. This method is particularly effective at strictly enforcing
monotonic trends (ascending or descending) in the Weight of Evidence
(WoE), which is critical for the interpretability of logistic regression
models in credit scoring.

## Usage

``` r
ob_numerical_dp(
  feature,
  target,
  min_bins = 3,
  max_bins = 5,
  bin_cutoff = 0.05,
  max_n_prebins = 20,
  convergence_threshold = 1e-06,
  max_iterations = 1000,
  monotonic_trend = c("auto", "ascending", "descending", "none")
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
  merged. Value must be in (0, 1). Defaults to 0.05.

- max_n_prebins:

  Integer. The number of initial quantiles to generate during the
  pre-binning phase. Defaults to 20.

- convergence_threshold:

  Numeric. Accepted for interface compatibility and not used. Defaults
  to 1e-6.

- max_iterations:

  Integer. Safety limit for the maximum number of merging iterations.
  Defaults to 1000.

- monotonic_trend:

  Character string specifying the desired direction of the Weight of
  Evidence (WoE) trend.

  - `"auto"`: Automatically determines the most likely trend (ascending
    or descending) based on the correlation between the feature and the
    target.

  - `"ascending"`: Forces the WoE to increase as the feature value
    increases.

  - `"descending"`: Forces the WoE to decrease as the feature value
    increases.

  - `"none"`: Does not enforce any monotonic constraint (allows peaks
    and valleys).

  Defaults to `"auto"`.

## Value

A list containing the binning results:

- `id`: Integer vector of bin identifiers.

- `bin`: Character vector of bin labels in interval notation.

- `woe`: Numeric vector of Weight of Evidence for each bin.

- `iv`: Numeric vector of Information Value contribution per bin.

- `count`: Integer vector of total observations per bin.

- `count_pos`: Integer vector of positive cases.

- `count_neg`: Integer vector of negative cases.

- `event_rate`: Numeric vector of the target event rate in each bin.

- `cutpoints`: Numeric vector of upper boundaries (excluding Inf).

- `total_iv`: The total Information Value of the binned variable.

- `monotonic_trend`: The actual trend enforced ("ascending",
  "descending", or "none").

- `monotonic`: Logical. TRUE when the final WoE of the regular bins is
  monotone (in the reported direction when one is fixed), checked on the
  reported WoE and on the reference WoE
  `log((count_pos + 0.5) / (count_neg + 0.5))`. When monotonicity was
  requested and this is FALSE (the merges stop at `min_bins`), a warning
  is raised.

- `execution_time_ms`: Execution time in milliseconds.

## Details

Although named "DP" (Dynamic Programming), this implementation uses a
**greedy heuristic**: it builds no dynamic-programming table. The exact
dynamic program of this package for categorical features is
[`ob_categorical_dp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_dp.md).

**Algorithm Steps:**

1.  **Pre-binning:** Generates initial granular bins based on quantiles.

2.  **Trend Determination:** If `monotonic_trend = "auto"`, calculates
    the Pearson correlation between the feature and target to decide if
    the WoE should increase or decrease.

3.  **Monotonicity Enforcement:** Iteratively merges adjacent bins that
    violate the determined or requested trend.

4.  **Constraint Satisfaction:** Merges rare bins (below `bin_cutoff`)
    and ensures the number of bins is within `[min_bins, max_bins]`.

5.  **Optimization:** Greedily merges similar bins (based on WoE
    difference) to reduce complexity while attempting to preserve
    information.

This method is often preferred when strict business logic dictates a
specific relationship direction (e.g., "higher income must imply lower
risk").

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

## See also

[`ob_numerical_cm`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_cm.md),
[`ob_numerical_bb`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_bb.md)

## Examples

``` r
# Example: forcing a descending trend
set.seed(123)
feature <- runif(1000, 0, 100)
# Target has a complex relationship, but we want to force a linear view
target <- rbinom(1000, 1, 0.5 + 0.003 * feature) # slightly positive trend

# Force "descending" (even if data suggests ascending) to see enforcement
result <- ob_numerical_dp(feature, target,
  min_bins = 3,
  max_bins = 5,
  monotonic_trend = "descending"
)
#> Warning: ob_numerical_dp: a monotonic WoE was requested but the returned WoE (or its reference estimate, 0.5 per bin and class) is not monotonic; see $monotonic.

print(result$bin)
#> [1] "(-Inf;89.189612]"      "(89.189612;95.310121]" "(95.310121;+Inf]"     
print(result$woe) # Should be strictly decreasing
#> [1] -0.05608978  0.53267052  0.61837237
```
