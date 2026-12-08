# Exact Dynamic Programming for Categorical Variables (named sblp)

This function performs binning for categorical variables by exact
dynamic programming: categories (after rare categories are grouped) are
sorted by event rate, and a dynamic program finds the contiguous
partition of that order that maximizes the Information Value (IV) under
the engine's own Laplace smoothing. Despite the name (Similarity-Based
Logistic Partitioning), no logistic model is fitted.

## Usage

``` r
ob_categorical_sblp(
  feature,
  target,
  min_bins = 3L,
  max_bins = 5L,
  bin_cutoff = 0.05,
  max_n_prebins = 20L,
  convergence_threshold = 1e-06,
  max_iterations = 1000L,
  bin_separator = "%;%",
  alpha = 0.5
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

  Integer. Minimum number of bins to create. Must be at least 2. Default
  is 3.

- max_bins:

  Integer. Maximum number of bins to create. Must be greater than or
  equal to `min_bins`. Default is 5.

- bin_cutoff:

  Numeric. Minimum relative frequency threshold for individual
  categories. Categories with frequency below this proportion will be
  merged with similar categories before the main optimization. Value
  must be between 0 and 1. Default is 0.05 (5%).

- max_n_prebins:

  Integer. Maximum number of initial bins/groups allowed before the
  dynamic programming optimization. If the number of unique categories
  exceeds this, similar adjacent categories are pre-merged. Default is
  20.

- convergence_threshold:

  Numeric. Kept for backward compatibility; the exact DP does not
  iterate. Must be positive. Default is 1e-6.

- max_iterations:

  Integer. Kept for backward compatibility; the exact DP does not
  iterate. Must be positive. Default is 1000.

- bin_separator:

  Character string used to separate category names when multiple
  categories are merged into a single bin. Default is "%;%".

- alpha:

  Numeric. Laplace smoothing parameter added to counts to avoid division
  by zero and stabilize WoE calculations for sparse data. Must be
  non-negative. Default is 0.5.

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

- `rate`:

  Numeric vector of the observed event rate in each bin

- `total_iv`:

  Numeric scalar. Total Information Value across all bins

- `converged`:

  Logical. `TRUE`: the DP is exact and no iteration budget can stop it
  early

- `iterations`:

  Integer. 1 when the DP ran, 0 when every (pre-merged) category already
  forms its own bin

## Details

The SBLP algorithm follows these steps:

1.  **Preprocessing**: Calculation of initial statistics on the
    non-missing rows.

2.  **Rare Category Consolidation**: Categories with frequency below
    `bin_cutoff` are merged with categories of similar smoothed event
    rate.

3.  **Sorting**: Unique categories (or merged groups) are sorted by
    their exact empirical event rate (probability of target=1).

4.  **Dynamic Programming**: for every number of bins \\K\\ in
    `[min_bins, max_bins]`, an exact DP over the sorted sequence finds
    the contiguous partition that maximizes the total IV computed with
    the same smoothing (`alpha`, \\K\\) as the reported IV; the \\K\\
    with the largest IV is kept (the smallest on ties).

The DP optimizes exactly the reported `total_iv` over every \\K\\ in
`[min_bins, max_bins]`, and categories are ordered by their exact event
rate. No post-processing merges or re-chunks the bins: bins contiguous
in event-rate order are monotone by construction.

A key feature of this implementation is the use of **Laplace Smoothing**
(controlled by the `alpha` parameter) to prevent infinite WoE values and
stabilize estimates for categories with small counts.

Mathematical definitions with smoothing:

The smoothed event rate \\p_i\\ for a bin is calculated as: \$\$p_i =
\frac{n\_{pos} + \alpha}{n\_{total} + 2\alpha}\$\$

The Weight of Evidence (WoE) is computed using smoothed proportions:
\$\$WoE_i = \ln\left(\frac{p_i^{(1)}}{p_i^{(0)}}\right)\$\$

where \\p_i^{(1)}\\ and \\p_i^{(0)}\\ are the smoothed distributions of
positive and negative classes across bins.

**Ties:** categories with equal event rates or WoE values are ordered by
ascending count, then by category name (byte-wise), and equal counts by
name, so the fitted bins do not depend on the row order of the data or
on the platform.

## Note

- Target variable must contain both 0 and 1 values.

- For a binary target the IV-optimal grouping of categories is
  contiguous in event-rate order (Fisher, 1958; Breiman et al., 1984,
  Theorem 4.5), so the DP returns the IV-optimal partition of the
  (pre-merged) categories for each number of bins.

- The bins are reported in WoE order; their event rates are monotone by
  construction.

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
# Generate sample data
set.seed(123)
n <- 1000
feature <- sample(letters[1:8], n, replace = TRUE)
# Create a relationship where 'a' and 'b' have high probability
target <- rbinom(n, 1, prob = ifelse(feature %in% c("a", "b"), 0.8, 0.2))

# Perform optimal binning
result <- ob_categorical_sblp(feature, target)
print(result[c("bin", "woe", "iv", "count")])
#> $bin
#> [1] "f"         "d%;%e"     "c%;%g%;%h" "a"         "b"        
#> 
#> $woe
#> [1] -1.1094145 -0.8567210 -0.6674771  1.8184450  2.2121155
#> 
#> $iv
#> [1] 0.1173476 0.1453568 0.1523956 0.4263670 0.5956975
#> 
#> $count
#> [1] 120 235 389 128 128
#> 

# Using a higher smoothing parameter (alpha)
result_smooth <- ob_categorical_sblp(
  feature = feature,
  target = target,
  alpha = 1.0
)

# Handling missing values
feature_with_na <- feature
feature_with_na[sample(length(feature_with_na), 50)] <- NA
result_na <- ob_categorical_sblp(feature_with_na, target)
```
