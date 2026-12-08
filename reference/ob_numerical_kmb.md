# Equal-Width Initialization with Greedy Merging for Numerical Variables (named kmb)

Performs supervised discretization of continuous numerical variables
from an equal-width start: centroids are placed uniformly across the
feature range and cuts at their midpoints, which gives equal-width bins.
No k-means (Lloyd) iteration is run. The initial bins are then merged
greedily under rare-bin, monotonicity and bin-count constraints.

## Usage

``` r
ob_numerical_kmb(
  feature,
  target,
  min_bins = 3,
  max_bins = 5,
  bin_cutoff = 0.05,
  max_n_prebins = 20,
  enforce_monotonic = TRUE,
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
  observation in `feature`. Must have the same length as `feature`. A
  missing value in `target` is an error.

- min_bins:

  Integer. The minimum number of bins to produce. Must be \\\ge\\ 2.
  Defaults to 3.

- max_bins:

  Integer. The maximum number of bins to produce. Must be \\\ge\\
  `min_bins`. Defaults to 5.

- bin_cutoff:

  Numeric. The minimum fraction of total observations required for a bin
  to be considered valid. Bins smaller than this threshold are merged.
  Value must be in (0, 1). Defaults to 0.05.

- max_n_prebins:

  Integer. Upper limit on the number of initial centroids/bins; see
  Details. Defaults to 20.

- enforce_monotonic:

  Logical. If `TRUE`, the algorithm enforces a monotonic relationship in
  the Weight of Evidence (WoE) across bins. Defaults to `TRUE`.

- convergence_threshold:

  Numeric. Not used: every step of this algorithm stops on a bin-count
  or monotonicity condition. Kept for interface compatibility. Defaults
  to 1e-6.

- max_iterations:

  Integer. Safety limit for the maximum number of iterations. Defaults
  to 1000.

## Value

A list containing the binning results:

- `id`: Integer vector of bin identifiers.

- `bin`: Character vector of bin labels in interval notation.

- `woe`: Numeric vector of Weight of Evidence for each bin.

- `iv`: Numeric vector of Information Value contribution per bin.

- `count`: Integer vector of total observations per bin.

- `count_pos`: Integer vector of positive cases.

- `count_neg`: Integer vector of negative cases.

- `centroids`: Numeric vector of bin centroids (mean feature value per
  bin).

- `cutpoints`: Numeric vector of upper boundaries (excluding Inf).

- `total_iv`: The total Information Value of the binned variable.

- `converged`: Logical indicating if the algorithm converged.

- `monotonic`: Logical. TRUE when the final WoE of the regular bins is
  monotone (in the reported direction when one is fixed), checked on the
  reported WoE and on the reference WoE
  `log((count_pos + 0.5) / (count_neg + 0.5))`. When monotonicity was
  requested and this is FALSE (the merges stop at `min_bins`), a warning
  is raised.

## Details

The KMB algorithm proceeds in two steps:

1.  **Initialization (evenly spaced centroids):** Instead of using
    quantiles, \\m\\ centroids are placed uniformly, where \\m\\ is the
    smaller of `max_n_prebins` and the number of distinct values,
    clamped to `[min_bins, max_bins]`, across the range \\\[min(x),
    max(x)\]\\. Bin boundaries are then defined as the midpoints between
    adjacent centroids. This can lead to more evenly distributed initial
    bin widths in terms of the feature's scale.

2.  **Optimization:** The initialized bins undergo standard
    post-processing:

    - **Rare Bin Merging:** Bins below `bin_cutoff` are merged with
      their most similar neighbor (by event rate), as long as more than
      `min_bins` bins remain. An interval that holds no observation at
      all is always merged into its neighbor; if that leaves fewer than
      `min_bins` bins, the most populous bin is bisected at the midpoint
      of its value range until `min_bins` is reached. Only a feature
      with fewer distinct values than `min_bins` ends below it (with a
      warning).

    - **Monotonicity:** If `enforce_monotonic = TRUE`, adjacent bins
      violating the WoE trend are merged. Both directions are tried and
      the one that reaches a monotone WoE (else the larger total IV) is
      kept.

    - **Bin Count Adjustment:** If the number of bins exceeds
      `max_bins`, the algorithm greedily merges adjacent bins with the
      smallest absolute difference in Information Value.

This method can be advantageous when the underlying distribution of the
feature is relatively uniform, as it avoids creating overly granular
bins in dense regions from the start.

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

[`ob_numerical_ewb`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_ewb.md),
[`ob_numerical_cm`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_cm.md)

## Examples

``` r
# Example: Comparing KMB with EWB on uniform data
set.seed(123)
feature <- runif(1000, 0, 100)
target <- rbinom(1000, 1, plogis(0.02 * feature))

result_kmb <- ob_numerical_kmb(feature, target, max_bins = 5)
print(result_kmb$bin)
#> [1] "(-Inf;20.025318]"      "(20.025318;40.004102]" "(40.004102;59.982886]"
#> [4] "(59.982886;79.961669]" "(79.961669;+Inf]"     
print(paste("KMB Total IV:", round(result_kmb$total_iv, 4)))
#> [1] "KMB Total IV: 0.4755"
```
