# Exact Dynamic Programming for Categorical Variables

Performs supervised discretization of categorical variables by exact
dynamic programming. Categories are pooled into pre-bins and sorted by
event rate; for every number of bins in `[min_bins, max_bins]` a dynamic
program finds the contiguous partition of that order with the largest
smoothed Information Value (IV), and the best of these is returned. The
search is exact over the pre-bins; the pooling of rare categories and
the limit of `max_n_prebins` pre-bins are greedy steps.

## Usage

``` r
ob_categorical_dp(
  feature,
  target,
  min_bins = 3,
  max_bins = 5,
  bin_cutoff = 0.05,
  max_n_prebins = 20,
  convergence_threshold = 1e-06,
  max_iterations = 1000,
  bin_separator = "%;%",
  monotonic_trend = "auto"
)
```

## Arguments

- feature:

  A character vector or factor representing the categorical predictor
  variable. Missing values (`NA` and the level `"NA"`) get a bin of
  their own (see "Missing values").

- target:

  An integer vector of binary outcomes (0/1) corresponding to each
  observation in `feature`. Missing values are not permitted.

- min_bins:

  Integer. Minimum number of bins to produce. Must be \>= 2. The
  algorithm searches for solutions within \[`min_bins`, `max_bins`\]
  that maximize total IV. Defaults to 3.

- max_bins:

  Integer. Maximum number of bins to produce. Must be \>= `min_bins`.
  Defines the upper bound of the search space for the optimal solution.
  Defaults to 5.

- bin_cutoff:

  Numeric. Minimum proportion of total observations required for a
  category to remain separate. Categories below this threshold are
  merged with similar categories. Must be in (0, 1). Defaults to 0.05.

- max_n_prebins:

  Integer. Maximum number of initial bins before dynamic programming
  optimization. Controls computational complexity. Must be \>= 2.
  Defaults to 20.

- convergence_threshold:

  Numeric. Must be \> 0; accepted for interface compatibility and not
  used: the dynamic program is solved once, without iterating. Defaults
  to 1e-6.

- max_iterations:

  Integer. Must be \> 0; accepted for interface compatibility and not
  used. Defaults to 1000.

- bin_separator:

  Character string used to concatenate category names when multiple
  categories are merged into a single bin. Defaults to "%;%". A warning
  is issued when a category name contains it, since such labels cannot
  be split back into categories.

- monotonic_trend:

  Character string specifying monotonicity constraint for Weight of
  Evidence. Must be one of:

  `"auto"`

  :   Automatically determine trend direction (default)

  `"ascending"`

  :   Enforce increasing WoE across bins

  `"descending"`

  :   Enforce decreasing WoE across bins

  `"none"`

  :   No monotonicity constraint

  Categories are ordered by event rate (reversed for `"descending"`)
  before the DP, so every bin partition it considers is monotone. Equal
  rates are ordered by count, then by category name, so the result does
  not depend on the row order or the platform. Defaults to `"auto"`.

## Value

A list containing the binning results with the following components:

- `id`:

  Integer vector of bin identifiers (1-indexed)

- `bin`:

  Character vector of bin labels (merged category names)

- `woe`:

  Numeric vector of Weight of Evidence values per bin

- `iv`:

  Numeric vector of Information Value contribution per bin

- `count`:

  Integer vector of total observations per bin

- `count_pos`:

  Integer vector of positive cases (target=1) per bin

- `count_neg`:

  Integer vector of negative cases (target=0) per bin

- `event_rate`:

  Numeric vector of event rates per bin

- `total_iv`:

  Numeric total Information Value of the binning solution

- `converged`:

  Logical indicating if the DP algorithm converged

- `iterations`:

  Integer count of DP iterations performed

- `execution_time_ms`:

  Numeric execution time in milliseconds

## Details

This implementation uses dynamic programming to find the contiguous
partition of the event-rate-ordered pre-bins that maximizes the total
Information Value, for each number of bins.

**Algorithm Workflow:**

1.  Input validation and data preprocessing

2.  Rare category merging (frequencies below `bin_cutoff`), taking
    categories by ascending count, ties by name

3.  Pre-binning limitation (if categories exceed `max_n_prebins`)

4.  Category sorting by event rate (ties: ascending count, then name)

5.  Dynamic programming table initialization

6.  One exact DP for each number of bins in `[min_bins, max_bins]`; the
    largest total IV wins

7.  Backtracking to construct optimal bins

8.  Final metric computation

**Dynamic Programming Formulation:**

Let \\DP\[i\]\[k\]\\ represent the maximum total IV achievable using the
first \\i\\ categories partitioned into \\k\\ bins. The recurrence
relation is:

\$\$DP\[i\]\[k\] = \max\_{j\<i} \\DP\[j\]\[k-1\] + IV(j+1, i)\\\$\$

where \\IV(j+1, i)\\ is the Information Value of a bin containing
categories from \\j+1\\ to \\i\\. Because the categories are sorted by
event rate, the pooled event rate – and hence the WoE – of consecutive
bins is monotone for every partition, so no transition needs to be
excluded.

**Computational Complexity:**

- Time: \\O(k \cdot n^3)\\ for each number of bins \\k\\, where \\n\\ =
  pre-bins (at most `max_n_prebins`)

- Space: \\O(k \cdot n^2)\\ for DP tables

**Advantages over Heuristic Methods:**

- Exact over contiguous partitions of the ordered pre-bins

- Monotone event rates by construction

- Deterministic and reproducible results

- Efficient caching mechanism for bin statistics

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

Navas-Palencia, G. (2020). Optimal binning: mathematical programming
formulation. *arXiv preprint* arXiv:2001.08025.
[doi:10.48550/arXiv.2001.08025](https://doi.org/10.48550/arXiv.2001.08025)

Bellman, R. (1954). The theory of dynamic programming. *Bulletin of the
American Mathematical Society*, 60(6), 503-515.

Siddiqi, N. (2017). *Intelligent Credit Scoring: Building and
Implementing Better Credit Risk Scorecards* (2nd ed.). Wiley.

Thomas, L. C., Crook, J. N., & Edelman, D. B. (2017). *Credit Scoring
and Its Applications* (2nd ed.). SIAM.
[doi:10.1137/1.9781611974560](https://doi.org/10.1137/1.9781611974560)

## See also

[`ob_categorical_cm`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_cm.md)
for ChiMerge-based binning,
[`ob_categorical_dmiv`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_dmiv.md)
for divergence measure-based binning

## Examples

``` r
# \donttest{
# Example 1: Basic usage with monotonic WoE enforcement
set.seed(123)
n_obs <- 1000

# Simulate education levels with increasing default risk
education <- c("High School", "Associate", "Bachelor", "Master", "PhD")
default_probs <- c(0.20, 0.15, 0.10, 0.06, 0.03)

cat_feature <- sample(education, n_obs,
  replace = TRUE,
  prob = c(0.30, 0.25, 0.25, 0.15, 0.05)
)
bin_target <- sapply(cat_feature, function(x) {
  rbinom(1, 1, default_probs[which(education == x)])
})

# Apply DP binning with ascending monotonicity
result_dp <- ob_categorical_dp(
  cat_feature,
  bin_target,
  min_bins = 2,
  max_bins = 4,
  monotonic_trend = "ascending"
)

# Display results
print(data.frame(
  Bin = result_dp$bin,
  WoE = round(result_dp$woe, 3),
  IV = round(result_dp$iv, 4),
  Count = result_dp$count,
  EventRate = round(result_dp$event_rate, 3)
))
#>            Bin    WoE     IV Count EventRate
#> 1 PhD%;%Master -1.043 0.1455   198     0.045
#> 2     Bachelor -0.367 0.0306   261     0.088
#> 3    Associate -0.164 0.0062   245     0.106
#> 4  High School  0.688 0.1793   296     0.220

cat("Total IV:", round(result_dp$total_iv, 4), "\n")
#> Total IV: 0.3616 
cat("Converged:", result_dp$converged, "\n")
#> Converged: TRUE 

# Example 2: Comparing monotonicity constraints
result_dp_asc <- ob_categorical_dp(
  cat_feature, bin_target,
  max_bins = 3,
  monotonic_trend = "ascending"
)

result_dp_none <- ob_categorical_dp(
  cat_feature, bin_target,
  max_bins = 3,
  monotonic_trend = "none"
)

cat("\nWith monotonicity:\n")
#> 
#> With monotonicity:
cat("  Bins:", length(result_dp_asc$bin), "\n")
#>   Bins: 3 
cat("  Total IV:", round(result_dp_asc$total_iv, 4), "\n")
#>   Total IV: 0.3597 

cat("\nWithout monotonicity:\n")
#> 
#> Without monotonicity:
cat("  Bins:", length(result_dp_none$bin), "\n")
#>   Bins: 3 
cat("  Total IV:", round(result_dp_none$total_iv, 4), "\n")
#>   Total IV: 0.3597 

# Example 3: High cardinality with pre-binning
set.seed(456)
n_obs_large <- 5000

# Simulate customer segments (high cardinality)
segments <- paste0("Segment_", LETTERS[1:20])
segment_probs <- runif(20, 0.01, 0.20)

cat_feature_hc <- sample(segments, n_obs_large, replace = TRUE)
bin_target_hc <- rbinom(
  n_obs_large, 1,
  segment_probs[match(cat_feature_hc, segments)]
)

result_dp_hc <- ob_categorical_dp(
  cat_feature_hc,
  bin_target_hc,
  min_bins = 3,
  max_bins = 5,
  bin_cutoff = 0.03,
  max_n_prebins = 10
)

cat("\nHigh cardinality example:\n")
#> 
#> High cardinality example:
cat("  Original categories:", length(unique(cat_feature_hc)), "\n")
#>   Original categories: 20 
cat("  Final bins:", length(result_dp_hc$bin), "\n")
#>   Final bins: 5 
cat("  Execution time:", result_dp_hc$execution_time_ms, "ms\n")
#>   Execution time: 0 ms

# Example 4: Handling missing values
set.seed(789)
cat_feature_na <- cat_feature
cat_feature_na[sample(n_obs, 50)] <- NA # Introduce 5% missing

result_dp_na <- ob_categorical_dp(
  cat_feature_na,
  bin_target,
  min_bins = 2,
  max_bins = 4
)

# The missing values form the last bin
na_bin <- result_dp_na$bin[result_dp_na$is_na_bin]
cat("  Missing-value bin:", na_bin, "\n")
#>   Missing-value bin: NA 
# }
```
