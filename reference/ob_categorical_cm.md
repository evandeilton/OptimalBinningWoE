# Optimal Binning for Categorical Variables using Enhanced ChiMerge Algorithm

Performs supervised discretization of categorical variables using an
enhanced implementation of the ChiMerge algorithm (Kerber, 1992) with
optional Chi2 extension (Liu & Setiono, 1995). This method optimally
groups categorical levels based on their relationship with a binary
target variable to maximize predictive power while maintaining
statistical significance.

## Usage

``` r
ob_categorical_cm(
  feature,
  target,
  min_bins = 3,
  max_bins = 5,
  bin_cutoff = 0.05,
  max_n_prebins = 20,
  bin_separator = "%;%",
  convergence_threshold = 1e-06,
  max_iterations = 1000,
  chi_merge_threshold = 0.05,
  use_chi2_algorithm = FALSE
)
```

## Arguments

- feature:

  A character vector or factor representing the categorical predictor
  variable. Missing values (`NA` and the level `"NA"`) get a bin of
  their own (see "Missing values").

- target:

  An integer vector of binary outcomes (0/1) corresponding to each
  observation in `feature`.

- min_bins:

  Integer. Minimum number of bins to produce. Must be \>= 2. Defaults to
  3.

- max_bins:

  Integer. Maximum number of bins to produce. Must be \>= `min_bins`.
  Defaults to 5.

- bin_cutoff:

  Numeric. Threshold for treating categories as rare. Categories with
  frequency \< `bin_cutoff` will be merged with their most similar
  neighbors. Value must be in (0, 1). Defaults to 0.05.

- max_n_prebins:

  Integer. Maximum number of initial pre-bins before merging. Controls
  computational complexity. Must be \>= 2. Defaults to 20.

- bin_separator:

  String. Separator used when combining multiple categories into a
  single bin label. Defaults to "%;%". A warning is issued when a
  category name contains it, since such labels cannot be split back into
  categories.

- convergence_threshold:

  Numeric. Must be \> 0. Kept for compatibility; it does not stop the
  merging: ChiMerge stops only when every adjacent pair differs
  significantly at `chi_merge_threshold` or `min_bins` is reached.
  Defaults to 1e-6.

- max_iterations:

  Integer. Maximum iterations for the merging algorithm. Prevents
  infinite loops. Must be \> 0. Defaults to 1000.

- chi_merge_threshold:

  Numeric. Significance level \\\alpha\\ of the chi-square test used as
  the ChiMerge stopping rule: adjacent bins keep being merged while
  their chi-square statistic (1 degree of freedom, Yates' continuity
  correction) is below the critical value \\\chi^2\_{1,1-\alpha}\\
  (3.841 for \\\alpha = 0.05\\), i.e. while they do not differ
  significantly. Lower values merge more and create fewer bins. Value
  must be in (0, 1). Defaults to 0.05.

- use_chi2_algorithm:

  Logical. If TRUE, uses the Chi2 variant, which makes one ChiMerge pass
  at significance level 0.5 and ignores `chi_merge_threshold`,
  `bin_cutoff` and `max_n_prebins` (see Details). Defaults to FALSE.

## Value

A list containing binning results with the following components:

- `id`: Integer vector of bin identifiers (1:n_bins)

- `bin`: Character vector of bin labels (merged category names)

- `woe`: Numeric vector of Weight of Evidence for each bin

- `iv`: Numeric vector of Information Value contribution per bin

- `count`: Integer vector of total observations per bin

- `count_pos`: Integer vector of positive cases per bin

- `count_neg`: Integer vector of negative cases per bin

- `converged`: Logical indicating if algorithm converged

- `iterations`: Integer count of algorithm iterations performed

- `algorithm`: Character string identifying algorithm used

- `warnings`: Character vector of any warnings encountered

- `metadata`: List with additional diagnostic information:

  - `total_iv`: Total Information Value of the binned variable

  - `n_bins`: Final number of bins produced

  - `unique_categories`: Number of unique input categories

  - `total_obs`: Total number of observations processed

  - `execution_time_ms`: Processing time in milliseconds

  - `monotonic`: Direction of the WoE over the bins, always "increasing"

## Details

The algorithm implements two main approaches:

1\. Standard ChiMerge: Iteratively merges adjacent bins with lowest
chi-square statistics until all remaining pairs are statistically
distinguishable at the specified significance level.

2\. Chi2 variant (when `use_chi2_algorithm = TRUE`): Defines a schedule
of decreasing significance levels (0.5 → 0.001). Each pass first merges
down to `max_bins`, which ends the schedule, so only the pass at level
0.5 runs. The rare-category merging and the `max_n_prebins` limit of the
standard path are skipped.

Key features include:

- Rare category handling through pre-merging

- Bins returned in ascending order of their Weight of Evidence

- Numerical stability with underflow protection

- Efficient chi-square caching for performance

- Comprehensive input validation and error handling

Information Value interpretation:

- \< 0.02: Predictive power not useful

- 0.02-0.1: Weak predictive power

- 0.1-0.3: Medium predictive power

- 0.3-0.5: Strong predictive power

- \> 0.5: Suspiciously high (potential overfitting)

**Ties:** categories with equal event rates or WoE values are ordered by
ascending count, then by category name (byte-wise), and equal counts by
name, so the fitted bins do not depend on the row order of the data or
on the platform.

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

## References

Kerber, R. (1992). ChiMerge: Discretization of numeric attributes. In
*Proceedings of the Tenth National Conference on Artificial
Intelligence* (pp. 123-128).

Liu, H., & Setiono, R. (1995). Chi2: Feature selection and
discretization of numeric attributes. In *Proceedings of the Seventh
IEEE International Conference on Tools with Artificial Intelligence*
(pp. 388-391).
[doi:10.1109/TAI.1995.479783](https://doi.org/10.1109/TAI.1995.479783)

## Author

Developed as part of the OptimalBinningWoE package

## Examples

``` r
# Example 1: Basic usage with synthetic data
set.seed(123)
n <- 1000
categories <- c("A", "B", "C", "D", "E", "F", "G", "H")
feature <- sample(categories, n, replace = TRUE, prob = c(
  0.2, 0.15, 0.15,
  0.1, 0.1, 0.1,
  0.1, 0.1
))
# Create target with some association to categories
probs <- c(0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85) # increasing probability
target <- sapply(seq_along(feature), function(i) {
  cat_idx <- which(categories == feature[i])
  rbinom(1, 1, probs[cat_idx])
})

result <- ob_categorical_cm(feature, target)
print(result[c("bin", "woe", "iv", "count")])
#> $bin
#> [1] "A%;%B"         "C%;%D"         "E%;%G%;%F%;%H"
#> 
#> $woe
#> [1] -1.01276387 -0.01771012  1.11336392
#> 
#> $iv
#> [1] 3.715884e-01 7.275865e-05 4.130731e-01
#> 
#> $count
#> [1] 357 242 401
#> 

# View metadata
print(paste("Total IV:", round(result$metadata$total_iv, 3)))
#> [1] "Total IV: 0.785"
print(paste("Algorithm converged:", result$converged))
#> [1] "Algorithm converged: TRUE"

# Example 2: Using the Chi2 variant (one pass at level 0.5)
result_chi2 <- ob_categorical_cm(feature, target,
  use_chi2_algorithm = TRUE,
  max_bins = 6
)

# Compare number of bins
cat("Standard ChiMerge bins:", result$metadata$n_bins, "\n")
#> Standard ChiMerge bins: 3 
cat("Chi2 variant bins:", result_chi2$metadata$n_bins, "\n")
#> Chi2 variant bins: 6 
```
