# Optimal Binning using MDLP with Monotonicity Constraints

Performs supervised discretization of continuous numerical variables
using the Minimum Description Length Principle (MDLP) algorithm,
enhanced with optional monotonicity constraints on the Weight of
Evidence (WoE). This method is particularly suitable for creating
interpretable bins for logistic regression models in domains like credit
scoring.

## Usage

``` r
ob_numerical_fast_mdlp(
  feature,
  target,
  min_bins = 2L,
  max_bins = 5L,
  bin_cutoff = 0.05,
  max_n_prebins = 100L,
  convergence_threshold = 1e-06,
  max_iterations = 1000L,
  force_monotonicity = TRUE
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
  Defaults to 2.

- max_bins:

  Integer. The maximum number of bins to produce. Must be \\\ge\\
  `min_bins`. Defaults to 5.

- bin_cutoff:

  Numeric. Accepted for interface compatibility and not used. Defaults
  to 0.05.

- max_n_prebins:

  Integer. Accepted for interface compatibility and not used. Defaults
  to 100.

- convergence_threshold:

  Numeric. The threshold for determining convergence during the
  iterative monotonicity enforcement process. Defaults to 1e-6.

- max_iterations:

  Integer. Safety limit for the maximum number of iterations in the
  monotonicity enforcement phase. Defaults to 1000.

- force_monotonicity:

  Logical. If `TRUE`, the algorithm enforces a strict monotonic
  relationship (increasing or decreasing) between the bin indices and
  their Weight of Evidence (WoE) values. Defaults to `TRUE`.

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

- `converged`: Logical indicating if the monotonicity enforcement
  converged.

- `iterations`: Integer count of iterations in monotonicity phase.

## Details

This function implements a sophisticated hybrid approach combining the
classic MDLP algorithm with modern monotonicity constraints.

**Algorithm Pipeline:**

1.  **Data Preparation:** Sorts the non-missing rows by feature value.

2.  **MDLP Discretization (Fayyad & Irani, 1993):**

    - Recursively evaluates the binary splits of the sorted data. Only
      boundary points (cuts that do not fall between two values holding
      observations of a single, common class) are candidates: the
      entropy-minimizing cut is always one of them (Fayyad & Irani,
      1992).

    - For each candidate split, calculates the Information Gain (IG).

    - Applies the MDLP stopping criterion to the best split \\T\\ of a
      set \\S\\ into \\S_1\\ and \\S_2\\: \$\$IG \> \frac{\log_2(N-1) +
      \Delta}{N}\$\$ where \\N\\ is the number of samples in \\S\\ and
      \\\Delta = \log_2(3^k - 2) - \[k E(S) - k_1 E(S_1) - k_2
      E(S_2)\]\\, with \\k\\, \\k_1\\, \\k_2\\ the number of classes
      present in \\S\\, \\S_1\\ and \\S_2\\.

    - Only accepts splits that significantly reduce entropy beyond what
      would be expected by chance, balancing model fit with complexity.

3.  **Constraint Enforcement:**

    - **Max Bins:** Accepted splits are applied best-first, in
      decreasing order of the entropy reduction they achieve, and at
      most `max_bins - 1` of them are kept. When `max_bins` is not
      binding this yields exactly the MDLP partition.

    - **Min Bins:** When MDLP accepts fewer splits, the accepted splits
      are kept and each missing split bisects the bin with the most
      observations at a boundary between distinct values (the target is
      not used to place them: they are splits the MDL test rejected).
      This completion is used only if, against the completion that
      ignores the target altogether (all splits spread evenly over the
      distinct values), it shortens the class-label code length \\N
      \cdot H(Y \mid \mathrm{bins})\\ by more than \\\log_2(N - 1)\\
      bits per kept MDL split, the cost of transmitting a cut position
      in the Fayyad-Irani two-part code; otherwise, and when MDLP
      accepts no split, the evenly spread splits are used.

    - **Monotonicity (if enabled):** Iteratively merges adjacent bins
      with the most similar WoE values until a strictly increasing or
      decreasing trend is achieved across all bins, or only `min_bins`
      bins remain.

**Technical Notes:**

- The algorithm uses Laplace smoothing (\\\alpha = 0.5\\) when
  calculating WoE to prevent \\\log(0)\\ errors for bins with pure class
  distributions.

- When all feature values are identical a single bin is returned, with a
  warning. When the feature has fewer distinct values than `min_bins`,
  each distinct value becomes its own bin and a warning reports that
  `min_bins` could not be met: a bin boundary can only fall between two
  different values.

- The monotonicity enforcement phase is iterative and uses the
  `convergence_threshold` to determine when changes in WoE become
  negligible.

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

## References

Fayyad, U. M., & Irani, K. B. (1993). Multi-interval discretization of
continuous-valued attributes for classification learning. *Proceedings
of the 13th International Joint Conference on Artificial Intelligence*,
1022-1029.

Fayyad, U. M., & Irani, K. B. (1992). On the handling of
continuous-valued attributes in decision tree generation. *Machine
Learning*, 8, 87-102.

Kurgan, L. A., & Musilek, P. (2006). A survey of techniques. *IEEE
Transactions on Knowledge and Data Engineering*, 18(5), 673-689.

Garcia, S., Luengo, J., & Herrera, F. (2013). Data preprocessing in data
mining. *Springer Science & Business Media*.

## See also

[`ob_numerical_cm`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_cm.md)
for ChiMerge-based approaches,
[`ob_numerical_dp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_dp.md)
for dynamic programming methods.

## Examples

``` r
# Example: Standard usage with monotonicity
set.seed(123)
feature <- rnorm(1000)
target <- rbinom(1000, 1, plogis(2 * feature)) # Positive relationship

result <- ob_numerical_fast_mdlp(feature, target,
  min_bins = 3,
  max_bins = 6,
  force_monotonicity = TRUE
)

print(result$bin)
#> [1] "(-Inf;-0.506334]"     "(-0.506334;0.299594]" "(0.299594;1.214589]" 
#> [4] "(1.214589;+Inf]"     
print(result$woe) # Should show a monotonic trend
#> [1] -2.1085564 -0.2907929  1.3818394  3.8182297

# Example: Disabling monotonicity for exploratory analysis
result_no_mono <- ob_numerical_fast_mdlp(feature, target,
  min_bins = 3,
  max_bins = 6,
  force_monotonicity = FALSE
)

print(result_no_mono$woe) # May show non-monotonic patterns
#> [1] -2.1085564 -0.2907929  1.3818394  3.8182297
```
