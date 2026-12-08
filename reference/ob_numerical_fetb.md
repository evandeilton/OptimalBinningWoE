# Optimal Binning using Fisher's Exact Test

Performs supervised discretization of continuous numerical variables
using Fisher's Exact Test. This method iteratively merges adjacent bins
that are statistically similar (highest p-value) while strictly
enforcing a monotonic Weight of Evidence (WoE) trend.

## Usage

``` r
ob_numerical_fetb(
  feature,
  target,
  min_bins = 3,
  max_bins = 5,
  max_n_prebins = 20,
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

- max_n_prebins:

  Integer. The maximum number of equal-frequency bins created during the
  pre-binning phase (at least 2). Defaults to 20.

- convergence_threshold:

  Numeric. Accepted for backward compatibility and not used: merging
  always continues until the number of bins reaches `max_bins` (or
  `max_iterations` is exhausted). Defaults to 1e-6.

- max_iterations:

  Integer. Safety limit for the maximum number of merging iterations.
  Defaults to 1000.

## Value

A list containing the binning results:

- `id`: Integer vector of bin identifiers.

- `bin`: Character vector of bin labels in interval notation.

- `woe`: Numeric vector of Weight of Evidence for each bin.

- `iv`: Numeric vector of Information Value contribution per bin.

- `count`: Integer vector of total observations per bin.

- `count_pos`: Integer vector of positive cases.

- `count_neg`: Integer vector of negative cases.

- `cutpoints`: Numeric vector of upper boundaries (excluding Inf).

- `converged`: Logical indicating if the algorithm converged.

- `iterations`: Integer count of iterations performed.

## Details

The **Fisher's Exact Test Binning (FETB)** algorithm provides a robust
statistical alternative to ChiMerge.

**Key Differences from ChiMerge:**

- **Exact Probability:** Instead of relying on the Chi-Square asymptotic
  approximation (which can be unreliable for small bin counts), FETB
  calculates the exact hypergeometric probability of independence
  between the bin index and the target.

- **Merge Criterion:** In each step, the algorithm identifies the pair
  of adjacent bins with the *highest* two-sided Fisher p-value (defined
  as in [`fisher.test`](https://rdrr.io/r/stats/fisher.test.html);
  indicating they are the most statistically indistinguishable) and
  merges them.

- **Monotonicity:** The algorithm incorporates a check after every merge
  to ensure the WoE trend remains monotonic, merging strictly violating
  bins immediately.

This method is particularly recommended when working with smaller
datasets or highly imbalanced target classes, where the assumptions of
the Chi-Square test might be violated.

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

[`ob_numerical_cm`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_cm.md)

## Examples

``` r
# Example: Binning a small dataset where Fisher's Exact Test excels
set.seed(123)
feature <- rnorm(100)
target <- rbinom(100, 1, 0.2)

result <- ob_numerical_fetb(feature, target,
  min_bins = 2,
  max_bins = 4,
  max_n_prebins = 10
)

print(result$bin)
#> [1] "(-inf; -1.06782]"    "(-1.06782; 1.36065]" "(1.36065; inf]"     
print(result$woe)
#> [1] -1.7431208  0.1035344  0.2937611
```
