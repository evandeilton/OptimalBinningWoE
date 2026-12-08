# Jensen-Shannon Divergence Merging for Categorical Variables (named udt)

This function performs binning for categorical variables by greedy
divergence-driven merging: rare categories are pooled, then the pair of
bins with the smallest Jensen-Shannon divergence is merged until
`max_bins` remain. The search is not exact.

## Usage

``` r
ob_categorical_udt(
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
  merged into a collective "rare" bin before optimization. Value must be
  between 0 and 1. Default is 0.05 (5%).

- max_n_prebins:

  Integer. Must be at least `min_bins`; accepted for interface
  compatibility and not used. Default is 20.

- bin_separator:

  Character string used to separate category names when multiple
  categories are combined into a single bin. Default is "%;%".

- convergence_threshold:

  Numeric. Threshold for determining algorithm convergence based on
  relative changes in total Information Value. Default is 1e-6.

- max_iterations:

  Integer. Maximum number of iterations permitted for the optimization
  routine. Default is 1000.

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

  Logical. Whether the algorithm converged

- `iterations`:

  Integer. Number of iterations executed

## Details

The UDT algorithm follows these steps:

1.  **Initialization**: Each unique category is initially placed in its
    own bin.

2.  **Frequency Filtering**: Categories below the `bin_cutoff` frequency
    threshold are grouped into a single "rare" bin. A rare category
    keeps its own bin only when that is needed to reach `min_bins`, the
    largest rare categories first.

3.  **Iterative Optimization**: Bins are progressively merged based on
    statistical similarity (measured by Jensen-Shannon divergence) until
    the desired number of bins (`max_bins`) is achieved.

4.  **Monotonicity Enforcement**: Final bins are sorted by Weight of
    Evidence to ensure consistent trends.

Key characteristics of this implementation:

- **Flexible Framework**: Designed as a customizable foundation for
  categorical binning approaches.

- **Statistical Rigor**: Uses information-theoretic measures to guide
  bin combination decisions.

- **Robust Estimation**: Implements Laplace smoothing to ensure stable
  WoE/IV calculations even with sparse data.

- **Efficiency Focus**: Employs targeted merging strategies to minimize
  computational overhead.

Mathematical foundations:

Laplace-smoothed probability estimates: \$\$p\_{smoothed} =
\frac{count + \alpha}{total + 2\alpha}\$\$

Weight of Evidence calculation: \$\$WoE =
\ln\left(\frac{p\_{pos,smoothed}}{p\_{neg,smoothed}}\right)\$\$

Information Value computation: \$\$IV = (p\_{pos,smoothed} -
p\_{neg,smoothed}) \times WoE\$\$

Jensen-Shannon divergence between bins: \$\$JSD(P\|\|Q) =
\frac{1}{2}\[KL(P\|\|M) + KL(Q\|\|M)\]\$\$ where \\M =
\frac{1}{2}(P+Q)\\ and \\KL\\ denotes Kullback-Leibler divergence.

**Ties:** categories with equal event rates or WoE values are ordered by
ascending count, then by category name (byte-wise), and equal counts by
name, so the fitted bins do not depend on the row order of the data or
on the platform.

## Note

- Target variable must contain both 0 and 1 values.

- For datasets with 1 or 2 unique categories, no optimization occurs
  beyond basic WoE/IV calculation.

- The algorithm does not perform bin splitting; it only merges existing
  bins to respect `max_bins`.

- Rare category pooling improves stability of WoE estimates for
  infrequent values.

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
# Generate sample data with skewed category distribution
set.seed(789)
n <- 3000
# Power-law distributed categories
categories <- c(
  rep("X1", 1200), rep("X2", 800), rep("X3", 400),
  sample(LETTERS[4:20], 600, replace = TRUE)
)
feature <- sample(categories, n, replace = TRUE)
# Target probabilities based on category importance
probs <- ifelse(grepl("X", feature), 0.7,
  ifelse(grepl("[A-C]", feature), 0.5, 0.3)
)
target <- rbinom(n, 1, prob = probs)

# Perform user-defined technique binning
result <- ob_categorical_udt(feature, target)
print(result[c("bin", "woe", "iv", "count")])
#> $bin
#> [1] "D%;%J%;%N%;%K%;%S%;%F%;%H%;%O%;%T%;%I%;%G%;%M%;%L%;%P%;%E%;%Q%;%R"
#> [2] "X3"                                                               
#> [3] "X2"                                                               
#> [4] "X1"                                                               
#> 
#> $woe
#> [1] -1.3533321  0.2610244  0.3379009  0.3845215
#> 
#> $iv
#> [1] 0.359635966 0.009463915 0.029143017 0.055138785
#> 
#> $count
#> [1]  586  431  802 1181
#> 

# Adjust parameters for finer control
result_custom <- ob_categorical_udt(
  feature = feature,
  target = target,
  min_bins = 2,
  max_bins = 7,
  bin_cutoff = 0.03
)

# Handling missing values
feature_with_na <- feature
feature_with_na[sample(length(feature_with_na), 150)] <- NA
result_na <- ob_categorical_udt(feature_with_na, target)
```
