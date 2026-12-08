# Greedy Multiclass IV-Loss Merging for Numerical Variables (named jedi_mwoe)

Performs supervised discretization of continuous numerical variables for
**multiclass** target variables (e.g., 0, 1, 2) by greedy merging: it
extends
[`ob_numerical_jedi`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_jedi.md)
to the one-vs-rest Multinomial Weight of Evidence (M-WOE) of each class,
merging the adjacent pair that loses the least IV summed over classes.
No entropy is computed and the search is not exact.

## Usage

``` r
ob_numerical_jedi_mwoe(
  feature,
  target,
  min_bins = 3,
  max_bins = 5,
  bin_cutoff = 0.05,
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

  An integer vector of multiclass outcomes (0, 1, ..., K-1)
  corresponding to each observation in `feature`. Must have at least 2
  distinct classes. A missing value in `target` is an error.

- min_bins:

  Integer. The minimum number of bins to produce. Must be \\\ge\\ 2.
  Defaults to 3.

- max_bins:

  Integer. The maximum number of bins to produce. Must be \\\ge\\
  `min_bins`. Defaults to 5.

- bin_cutoff:

  Numeric. The minimum fraction of total observations required for a bin
  to be considered valid. Bins smaller than this threshold are merged.
  Defaults to 0.05.

- max_n_prebins:

  Integer. The number of initial quantiles to generate during the
  pre-binning phase. Defaults to 20.

- convergence_threshold:

  Numeric. The threshold for the change in total Multinomial IV to
  determine convergence. Defaults to 1e-6.

- max_iterations:

  Integer. Safety limit for the maximum number of iterations. Defaults
  to 1000.

## Value

A list containing the binning results:

- `id`: Integer vector of bin identifiers.

- `bin`: Character vector of bin labels in interval notation.

- `woe`: A numeric matrix where each column represents the WoE for a
  specific class (One-vs-Rest).

- `iv`: A numeric matrix where each column represents the IV
  contribution for a specific class.

- `count`: Integer vector of total observations per bin.

- `class_counts`: A matrix of observation counts per class per bin.

- `cutpoints`: Numeric vector of upper boundaries (excluding Inf).

- `n_classes`: The number of distinct target classes found.

## Details

**Multinomial Weight of Evidence (M-WOE):** For a target with \\K\\
classes, the WoE for class \\k\\ in bin \\i\\ is defined using a
"One-vs-Rest" approach: \$\$WOE\_{i,k} = \ln\left(\frac{P(X \in bin_i \|
Y=k)}{P(X \in bin_i \| Y \neq k)}\right)\$\$

**Algorithm Workflow:**

1.  **Multiclass Initialization:** The algorithm starts with
    quantile-based bins and computes the initial event rates for all
    \\K\\ classes.

2.  **Monotonicity (binary target only):** With \\K = 2\\ classes the
    WoE is made monotonic by merging violating neighbors (the two
    one-vs-rest curves mirror each other). With \\K \ge 3\\ no
    monotonicity is imposed: the one-vs-rest WoE of a middle class of an
    ordinal target is typically unimodal, and forcing all \\K\\ curves
    to be monotone at once would merge bins until one held most of the
    data.

3.  **Greedy IV Merging:** When reducing the number of bins to
    `max_bins`, the algorithm repeatedly merges the adjacent pair of
    bins whose fusion loses the least IV summed over all classes,
    \\\sum\_{k=0}^{K-1} (IV\_{i,k} + IV\_{i+1,k} - IV\_{i \cup
    i+1,k})\\.

This method is ideal for use cases like:

- predicting loan status (Current, Late, Default)

- customer churn levels (Active, Dormant, Churned)

- ordinal survey responses.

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

[`ob_numerical_jedi`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_jedi.md)
for the binary version.

## Examples

``` r
# Example: Multiclass target (0, 1, 2)
set.seed(123)
feature <- rnorm(1000)
# Class 0: low feature, Class 1: medium, Class 2: high
target <- cut(feature + rnorm(1000, 0, 0.5),
  breaks = c(-Inf, -0.5, 0.5, Inf),
  labels = FALSE
) - 1

result <- ob_numerical_jedi_mwoe(feature, target,
  min_bins = 3,
  max_bins = 5
)

# Check WoE for Class 2 (High values)
print(result$woe[, 3]) # Column 3 corresponds to Class 2
#> [1] -20.4501899 -21.5488022  -0.6263399   2.5074083  21.1001435
```
