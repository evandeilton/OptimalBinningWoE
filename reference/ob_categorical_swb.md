# Jensen-Shannon Divergence Merging for Categorical Variables (named swb)

This function performs binning for categorical variables by greedy
divergence-driven merging: after rare categories are pooled, it
repeatedly merges the pair of bins with the smallest Jensen-Shannon
divergence (adjacent pairs in Weight of Evidence order are preferred).
Despite the name (Sliding Window Binning), no window is slid and the
search is not exact.

## Usage

``` r
ob_categorical_swb(
  feature,
  target,
  min_bins = 3L,
  max_bins = 5L,
  bin_cutoff = 0.05,
  max_n_prebins = 20L,
  bin_separator = "%;%",
  convergence_threshold = 1e-06,
  max_iterations = 1000L
)
```

## Arguments

- feature:

  A character vector or factor representing the categorical predictor
  variable. Missing values (`NA` and the level `"NA"`) get a bin of
  their own (see "Missing values").

- target:

  An integer vector containing binary outcome values (0 or 1). Must be
  the same length as `feature`. Cannot contain missing values.

- min_bins:

  Integer. Minimum number of bins to create. Must be at least 1. Default
  is 3.

- max_bins:

  Integer. Maximum number of bins to create. Must be greater than or
  equal to `min_bins`. Default is 5.

- bin_cutoff:

  Numeric. Minimum relative frequency threshold for individual
  categories. Categories with frequency below this proportion will be
  grouped together into a single "rare" bin. Value must be between 0
  and 1. Default is 0.05 (5%).

- max_n_prebins:

  Integer. Maximum number of initial bins created after the
  frequency-based grouping step. Used to control early-stage complexity.
  Default is 20.

- bin_separator:

  Character string used to separate category names when multiple
  categories are merged into a single bin. Default is "%;%".

- convergence_threshold:

  Numeric. Threshold for determining algorithm convergence based on
  changes in total Information Value between iterations. Default is
  1e-6.

- max_iterations:

  Integer. Maximum number of iterations for the optimization process.
  Default is 1000.

## Value

A list containing the results of the optimal binning procedure:

- `id`:

  Numeric vector of bin identifiers (1 to n_bins)

- `bin`:

  Character vector of bin labels, which are combinations of original
  categories separated by `bin_separator`

- `woe`:

  Numeric vector of Weight of Evidence values for each bin

- `iv`:

  Numeric vector of Information Values for each bin

- `count`:

  Integer vector of total observations in each bin

- `count_pos`:

  Integer vector of positive outcomes in each bin

- `count_neg`:

  Integer vector of negative outcomes in each bin

- `event_rate`:

  Numeric vector of the observed event rate in each bin

- `total_iv`:

  Numeric scalar. Total Information Value across all bins

- `converged`:

  Logical. Whether the algorithm converged within specified tolerances

- `iterations`:

  Integer. Number of iterations performed

## Details

The SWB algorithm follows these steps:

1.  **Initialization**: Categories are initially grouped based on
    frequency thresholds (`bin_cutoff`), separating frequent categories
    from rare ones (pooled into one bin). When that leaves fewer than
    `min_bins` bins, the largest rare categories keep their own bins.

2.  **Preprocessing**: Initial bins are sorted by their WoE values to
    establish a baseline ordering.

3.  **Divergence Merging**: An iterative process merges the pair of bins
    (any two bins, with a small preference for WoE-adjacent pairs) with
    the smallest Jensen-Shannon divergence, then re-sorts the bins by
    WoE.

4.  **Constraint Enforcement**: The final binning respects the specified
    `min_bins` and `max_bins` limits while maintaining WoE monotonicity.

Key features of this implementation:

- **Frequency-based Pre-grouping**: Automatically identifies and groups
  rare categories to reduce dimensionality.

- **Statistical Similarity Measures**: Utilizes Jensen-Shannon
  divergence to choose the pair to merge.

- **Monotonicity Preservation**: Ensures final bins exhibit consistent
  WoE trends (either increasing or decreasing).

- **Laplace Smoothing**: Employs additive smoothing to prevent numerical
  instabilities in WoE/IV calculations.

Mathematical concepts:

Weight of Evidence (WoE) with Laplace smoothing: \$\$WoE =
\ln\left(\frac{(p\_{pos} + \alpha)/(N\_{pos} + 2\alpha)}{(p\_{neg} +
\alpha)/(N\_{neg} + 2\alpha)}\right)\$\$

Information Value (IV): \$\$IV = \left(\frac{p\_{pos} +
\alpha}{N\_{pos} + 2\alpha} - \frac{p\_{neg} + \alpha}{N\_{neg} +
2\alpha}\right) \times WoE\$\$

where \\p\_{pos}\\ and \\p\_{neg}\\ are bin-level counts, \\N\_{pos}\\
and \\N\_{neg}\\ are dataset-level totals, and \\\alpha\\ is the
smoothing parameter (default 0.5).

Jensen-Shannon Divergence between two bins: \$\$JSD(P\|\|Q) =
\frac{1}{2}\left\[KL(P\|\|M) + KL(Q\|\|M)\right\]\$\$ where \\M =
\frac{1}{2}(P+Q)\\ and \\KL\\ represents Kullback-Leibler divergence.

**Ties:** categories with equal event rates or WoE values are ordered by
ascending count, then by category name (byte-wise), and equal counts by
name, so the fitted bins do not depend on the row order of the data or
on the platform.

## Note

- Target variable must contain both 0 and 1 values.

- The algorithm prioritizes monotonicity over strict adherence to bin
  count limits when conflicts arise.

- For datasets with very few unique categories (\< 3), each category
  forms its own bin without optimization.

- Rare category grouping helps stabilize WoE estimates for infrequent
  values.

## Missing values

Missing values of `feature` (`NA`, and the level `"NA"`, with a warning
of class `"obwoe_literal_na"`) always get a bin of their own, whatever
their number, labeled `"NA"`, placed last and flagged by `is_na_bin`; it
is never merged with another bin. The engine groups the levels of the
other rows, so the other bins are those of the non-missing rows. With
that bin present, `woe`, `iv` and `total_iv` of every bin are computed
over all rows by the formula of
[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
(smoothing 0.5, the missing-value bin counted among the bins; one class
against the rest for a multinomial target), the engine's own values are
kept in `woe_engine`, `iv_engine` and `total_iv_engine`, and other
per-bin fields are `NA` for that bin. An engine that reports no
`total_iv` (`ob_categorical_fetb`) gains one, and its `total_iv_engine`
is the sum of `iv_engine`. The engine's scalar summaries, such as
`total_divergence`, `total_iv_corrected` and `log_score`, describe the
non-missing rows only, while `total_iv` covers all rows. Without missing
values the output is the engine's. A feature whose values are all
missing, or whose non-missing rows lack a target class, is an error, as
is a single non-missing level for `ob_categorical_cm`,
`ob_categorical_dmiv` and `ob_categorical_ivb`, which need two.

## Examples

``` r
# Generate sample data with varying category frequencies
set.seed(456)
n <- 5000
# Create categories with power-law frequency distribution
categories <- c(
  rep("A", 1500), rep("B", 1000), rep("C", 800),
  rep("D", 500), rep("E", 300), rep("F", 200),
  sample(letters[7:26], 700, replace = TRUE)
)
feature <- sample(categories, n, replace = TRUE)
# Create target with dependency on top categories
target_probs <- ifelse(feature %in% c("A", "B"), 0.7,
  ifelse(feature %in% c("C", "D"), 0.5, 0.3)
)
target <- rbinom(n, 1, prob = target_probs)

# Perform sliding window binning
result <- ob_categorical_swb(feature, target)
print(result[c("bin", "woe", "iv", "count")])
#> $bin
#> [1] "E"                                                                                
#> [2] "F%;%g%;%h%;%i%;%j%;%k%;%l%;%m%;%n%;%o%;%p%;%q%;%r%;%s%;%t%;%u%;%v%;%w%;%x%;%y%;%z"
#> [3] "C%;%D"                                                                            
#> [4] "A"                                                                                
#> [5] "B"                                                                                
#> 
#> $woe
#> [1] -1.1552050 -1.0541862 -0.1830370  0.6332108  0.6365736
#> 
#> $iv
#> [1] 0.073747445 0.195525930 0.008783081 0.112135969 0.076546047
#> 
#> $count
#> [1]  291  916 1303 1486 1004
#> 

# With stricter bin limits
result_strict <- ob_categorical_swb(
  feature = feature,
  target = target,
  min_bins = 4,
  max_bins = 6
)

# Handling missing values
feature_with_na <- feature
feature_with_na[sample(length(feature_with_na), 100)] <- NA
result_na <- ob_categorical_swb(feature_with_na, target)
```
