# Greedy IV-Loss Merging for Categorical Variables (named milp)

This function performs binning for categorical variables by greedy
merging to maximize Information Value (IV) while maintaining monotonic
Weight of Evidence (WoE). Despite its name containing "MILP", it does
NOT use Mixed Integer Linear Programming but rather a greedy
optimization algorithm.

## Usage

``` r
ob_categorical_milp(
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

  Integer. Minimum number of bins to create. Must be at least 2. Default
  is 3.

- max_bins:

  Integer. Maximum number of bins to create. Must be greater than or
  equal to `min_bins`. Default is 5.

- bin_cutoff:

  Numeric. Minimum relative frequency threshold for individual
  categories. Categories with frequency below this proportion will be
  merged with others. Value must be between 0 and 1. Default is 0.05
  (5%).

- max_n_prebins:

  Integer. Maximum number of initial bins before optimization. Used to
  control computational complexity when dealing with high-cardinality
  categorical variables. Default is 20.

- bin_separator:

  Character string used to separate category names when multiple
  categories are merged into a single bin. Default is "%;%".

- convergence_threshold:

  Numeric. Must be positive; accepted for interface compatibility and
  not used. Default is 1e-6.

- max_iterations:

  Integer. Must be positive. It does not limit the merges: merging
  always continues until `max_bins` is reached, and `converged` is
  `FALSE` when that took more than `max_iterations` merges. Default is
  1000.

## Value

A list containing the results of the optimal binning procedure:

- `id`:

  Integer vector of bin identifiers (1 to n_bins)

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

- `total_iv`:

  Numeric scalar. Total Information Value across all bins

- `converged`:

  Logical. Whether the algorithm converged within the specified
  tolerance

- `iterations`:

  Integer. Number of iterations performed

## Details

The algorithm follows these steps:

1.  Pre-binning: Each unique category becomes an initial bin

2.  Rare category handling: Categories below `bin_cutoff` frequency are
    merged with similar ones

3.  Monotonic ordering: bins are ordered by WoE (a categorical feature
    has no natural order, so this ordering is monotone by construction)

4.  Bin reduction: while there are more than `max_bins` bins, the two
    WoE-adjacent bins whose merge loses the least IV are merged

Key features include:

- Bayesian smoothing to stabilize WoE estimates for sparse categories

- Missing values in a bin of their own (see "Missing values")

- Monotonicity constraint enforcement

- Configurable minimum and maximum bin counts

- Rare category pooling based on relative frequency thresholds

Mathematical definitions: \$\$WoE_i =
\ln\left(\frac{p_i^{(1)}}{p_i^{(0)}}\right)\$\$ where \\p_i^{(1)}\\ and
\\p_i^{(0)}\\ are the proportions of positive and negative cases in bin
\\i\\, respectively, adjusted using Bayesian smoothing.

\$\$IV = \sum\_{i=1}^{n} (p_i^{(1)} - p_i^{(0)}) \times WoE_i\$\$

**Ties:** categories with equal event rates or WoE values are ordered by
ascending count, then by category name (byte-wise), and equal counts by
name, so the fitted bins do not depend on the row order of the data or
on the platform.

## Note

- Target variable must contain both 0 and 1 values.

- Empty strings in the feature vector are not allowed and will cause an
  error.

- For datasets with very few observations in either class (\<5),
  warnings will be issued as results may be unstable.

- The algorithm uses a greedy heuristic approach, not true MILP
  optimization. For exact solutions, external solvers like Gurobi or
  CPLEX would be required.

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
target <- rbinom(n, 1, prob = ifelse(feature %in% c("a", "b"), 0.7, 0.3))

# Perform optimal binning
result <- ob_categorical_milp(feature, target)
print(result[c("bin", "woe", "iv", "count")])
#> $bin
#> [1] "f%;%c%;%h" "e%;%d"     "g"         "a"         "b"        
#> 
#> $woe
#> [1] -0.5956586 -0.4119210 -0.2096304  1.1317116  1.4348044
#> 
#> $iv
#> [1] 0.122239809 0.037903254 0.005811696 0.164890413 0.256633210
#> 
#> $count
#> [1] 374 235 135 128 128
#> 

# With custom parameters
result2 <- ob_categorical_milp(
  feature = feature,
  target = target,
  min_bins = 2,
  max_bins = 4,
  bin_cutoff = 0.03
)

# Handling missing values
feature_with_na <- feature
feature_with_na[sample(length(feature_with_na), 50)] <- NA
result3 <- ob_categorical_milp(feature_with_na, target)
```
