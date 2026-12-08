# Optimal Binning for Categorical Variables using Divergence Measures

Performs supervised discretization of categorical variables using a
divergence-based hierarchical merging algorithm. This implementation
supports multiple information-theoretic and metric divergence measures
as described by Zeng (2013), enabling flexible optimization of binning
structures for credit scoring and binary classification tasks.

## Usage

``` r
ob_categorical_dmiv(
  feature,
  target,
  min_bins = 3,
  max_bins = 5,
  bin_cutoff = 0.05,
  max_n_prebins = 20,
  bin_separator = "%;%",
  convergence_threshold = 1e-06,
  max_iterations = 1000,
  bin_method = "woe",
  divergence_method = "l2"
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

  Integer. Minimum number of bins to produce. Must be \>= 2. If the
  final number of bins after merging falls below this threshold, the
  algorithm will attempt to split bins. Defaults to 3.

- max_bins:

  Integer. Maximum number of bins to produce. Must be \>= `min_bins`.
  The algorithm performs hierarchical merging until this constraint is
  satisfied. Defaults to 5.

- bin_cutoff:

  Numeric. Frequency threshold for rare category handling. Categories
  with relative frequency below this value are pooled with their
  neighbors in event-rate order before the merging phase (see
  Pre-binning Strategy). Must be in (0, 1). Defaults to 0.05.

- max_n_prebins:

  Integer. Maximum number of bins entering the main merging phase: above
  it, adjacent bins (in event-rate order) with the smallest divergence
  are merged first. Must be \>= 2. Defaults to 20.

- bin_separator:

  Character string used to concatenate category names when multiple
  categories are merged into a single bin. Defaults to "%;%". A warning
  is issued when a category name contains it, since such labels cannot
  be split back into categories.

- convergence_threshold:

  Numeric. Convergence tolerance for the iterative merging process. When
  the change in minimum divergence between iterations falls below this
  threshold, the fit is recorded as converged. It does not stop the
  merging: `max_bins` is a hard constraint, so merging continues by the
  same criterion until the bin count meets it. Must be \> 0. Defaults to
  1e-6.

- max_iterations:

  Integer. Iteration budget for the merge phase. Must be \> 0. Defaults
  to 1000. When it is used up before the convergence tolerance is met,
  `converged` is `FALSE`; merging still continues until `max_bins` is
  satisfied, since `max_bins` is a hard constraint.

- bin_method:

  Character string specifying the formula of the returned `woe`, with
  \\b_i\\ events and \\g_i\\ non-events in bin \\i\\, and totals \\B\\
  and \\G\\. Must be one of:

  `"woe"`

  :   (default) standard WoE without smoothing,
      \\\ln\[(b_i/B)/(g_i/G)\]\\, each share floored at \\10^{-10}\\

  `"woe1"`

  :   Zeng's log odds \\\ln\[(b_i + 0.5)/(g_i + 0.5)\]\\, which differs
      from WoE by about \\\ln(G/B)\\

  The bins are ordered by this WoE before they are merged, and ties in
  divergence go to the first pair in that order, so the value can change
  the level groups when divergences tie, and it sets the order of the
  returned bins.
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
  uses `"woe1"`.

- divergence_method:

  Character string specifying the divergence measure used for
  determining bin similarity. Must be one of:

  `"he"`

  :   Hellinger Distance: \\\sum(\sqrt{p_i} - \sqrt{n_i})^2\\

  `"kl"`

  :   Symmetrized Kullback-Leibler Divergence

  `"klj"`

  :   Jeffreys J-Divergence: \\(p-n)\ln(p/n)\\

  `"tr"`

  :   Triangular Discrimination: \\(p-n)^2/(p+n)\\

  `"sc"`

  :   Symmetric Chi-Square: \\(p-n)^2(p+n)/(pn)\\

  `"js"`

  :   Jensen-Shannon Divergence

  `"l1"`

  :   L1 Metric (Manhattan Distance): \\\|p-n\|\\

  `"l2"`

  :   L2 Metric (Euclidean Distance): \\\sqrt{\sum(p-n)^2}\\

  `"ln"`

  :   L-infinity Metric (Chebyshev Distance): \\\max\|p-n\|\\

  Defaults to `"l2"`.

## Value

A list containing the binning results with the following components:

- `id`:

  Integer vector of bin identifiers (1-indexed)

- `bin`:

  Character vector of bin labels (merged category names)

- `woe`:

  Numeric vector of Weight of Evidence values per bin

- `divergence`:

  Numeric vector of divergence contribution per bin

- `count`:

  Integer vector of total observations per bin

- `count_pos`:

  Integer vector of positive cases (target=1) per bin

- `count_neg`:

  Integer vector of negative cases (target=0) per bin

- `converged`:

  Logical indicating algorithm convergence

- `iterations`:

  Integer count of merge operations performed

- `total_divergence`:

  Numeric total divergence of the binning solution

- `bin_method`:

  Character string of WoE method used

- `divergence_method`:

  Character string of divergence measure used

## Details

The algorithm implements a hierarchical agglomerative approach where
bins are iteratively merged based on minimum pairwise divergence until
the `max_bins` constraint is satisfied or convergence is achieved.

**Algorithm Workflow:**

1.  Input validation and frequency computation

2.  Pre-binning: rare categories (frequency \< `bin_cutoff`) are pooled
    in event-rate order, then adjacent bins are merged down to
    `max_n_prebins`

3.  Initialization of pairwise divergence matrix

4.  Iterative merging of most similar bin pairs

5.  Splitting of heterogeneous bins (if bins \< `min_bins`)

6.  Final metric computation and WoE-based sorting

**Divergence Measure Selection:** The choice of divergence measure
affects the binning structure:

- Information-theoretic measures (`"kl"`, `"js"`, `"klj"`): Emphasize
  distributional differences; sensitive to rare events

- Metric measures (`"l1"`, `"l2"`, `"ln"`): Provide geometric
  interpretation; robust to outliers

- Chi-square family (`"sc"`, `"tr"`): Balance between information
  content and robustness

- Hellinger distance (`"he"`): Bounded measure; suitable for probability
  distributions

**Pre-binning Strategy:** Categories holding less than `bin_cutoff` of
the observations are rare. With all categories in event-rate order, each
run of consecutive rare categories is pooled, a pool being closed as
soon as it reaches `bin_cutoff`; a pool still below it joins the
adjacent bin with the closer event rate. Frequent categories keep their
own bin. While more than `max_n_prebins` bins remain, the adjacent pair
(in event-rate order) with the smallest divergence is merged. Pooled
bins are labeled with the categories they contain, so they can be mapped
when the binning is applied. Pooling is skipped when it would leave
fewer than `min_bins` bins.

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

Zeng, G. (2013). Metric Divergence Measures and Information Value in
Credit Scoring. *Journal of Mathematics*, 2013, Article ID 848271.
[doi:10.1155/2013/848271](https://doi.org/10.1155/2013/848271)

Kullback, S., & Leibler, R. A. (1951). On Information and Sufficiency.
*The Annals of Mathematical Statistics*, 22(1), 79-86.

Lin, J. (1991). Divergence Measures Based on the Shannon Entropy. *IEEE
Transactions on Information Theory*, 37(1), 145-151.

## See also

[`ob_categorical_cm`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_cm.md)
for ChiMerge-based categorical binning

## Examples

``` r
# \donttest{
# Example 1: Basic usage with synthetic credit data
set.seed(42)
n <- 1000

# Simulate occupation categories with varying default rates
occupations <- c(
  "Engineer", "Doctor", "Teacher", "Sales",
  "Manager", "Clerk", "Other"
)
default_probs <- c(0.05, 0.03, 0.08, 0.15, 0.07, 0.12, 0.20)

feature <- sample(occupations, n,
  replace = TRUE,
  prob = c(0.15, 0.10, 0.20, 0.18, 0.12, 0.15, 0.10)
)
target <- sapply(feature, function(x) {
  rbinom(1, 1, default_probs[which(occupations == x)])
})

# Apply optimal binning with L2 divergence
result <- ob_categorical_dmiv(feature, target,
  min_bins = 2,
  max_bins = 4,
  divergence_method = "l2"
)

# Examine binning results
print(data.frame(
  bin = result$bin,
  woe = round(result$woe, 3),
  count = result$count,
  event_rate = round(result$count_pos / result$count, 3)
))
#>                  bin    woe count event_rate
#> 1             Doctor -1.834   111      0.018
#> 2 Engineer%;%Teacher -0.416   355      0.070
#> 3    Manager%;%Clerk  0.064   275      0.109
#> 4      Sales%;%Other  0.632   259      0.178

# Example 2: Comparing divergence methods
result_js <- ob_categorical_dmiv(feature, target,
  divergence_method = "js",
  max_bins = 4
)
result_kl <- ob_categorical_dmiv(feature, target,
  divergence_method = "kl",
  max_bins = 4
)

cat("Jensen-Shannon bins:", length(result_js$bin), "\n")
#> Jensen-Shannon bins: 4 
cat("Kullback-Leibler bins:", length(result_kl$bin), "\n")
#> Kullback-Leibler bins: 4 

# Example 3: High cardinality feature with pre-binning
set.seed(123)
postal_codes <- paste0("ZIP_", sprintf("%03d", 1:50))
feature_high_card <- sample(postal_codes, 2000, replace = TRUE)
target_high_card <- rbinom(2000, 1, 0.1)

result_prebin <- ob_categorical_dmiv(
  feature_high_card,
  target_high_card,
  max_n_prebins = 15,
  max_bins = 5
)

cat("Final bins after pre-binning:", length(result_prebin$bin), "\n")
#> Final bins after pre-binning: 5 
cat("Algorithm converged:", result_prebin$converged, "\n")
#> Algorithm converged: TRUE 
# }
```
