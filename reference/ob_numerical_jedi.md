# Greedy IV-Loss Merging for Numerical Variables (named jedi)

Performs supervised discretization of continuous numerical variables by
greedy merging: pre-bins at evenly spaced ranks of the distinct values
are merged under rare-bin and monotonicity constraints, then the
adjacent pair whose fusion loses the least Information Value (IV) is
merged until `max_bins` is met. Despite the name (Joint Entropy-Driven
Interval discretization), no entropy is computed and the search is not
exact.

## Usage

``` r
ob_numerical_jedi(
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

  Integer. The number of initial quantiles to generate during the
  initialization phase. Defaults to 20.

- convergence_threshold:

  Numeric. The threshold for the change in total IV to determine
  convergence during the iterative optimization. Defaults to 1e-6.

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

- `cutpoints`: Numeric vector of upper boundaries (excluding Inf).

- `converged`: Logical. `TRUE` when the total IV changed by less than
  `convergence_threshold` between two iterations, or when the feature
  has at most two distinct values. It does not mean that the WoE is
  monotone.

- `iterations`: Integer count of iterations performed.

## Details

The JEDI algorithm is designed to be a robust "all-rounder" for credit
scoring and risk modeling. Its methodology proceeds in four distinct
stages:

1.  **Initialization (Quantile Pre-binning):** The feature space is
    divided into up to `max_n_prebins` segments whose edges are equally
    spaced over the sorted *distinct* feature values (for a continuous
    feature without ties these are equal-frequency segments). A feature
    with fewer distinct values than `min_bins` gets one bin per distinct
    value, so the result can then hold fewer than `min_bins` bins; no
    empty bin is ever created.

2.  **Stabilization (Rare Bin Merging):** Adjacent bins with frequencies
    below `bin_cutoff` are merged into the smaller of their two
    neighbors (the outermost bins into their only neighbor).

3.  **Monotonicity Enforcement:** Adjacent bins that violate a trend of
    the Weight of Evidence (WoE) are merged iteratively. Stages 3 and 4
    run once for an increasing and once for a decreasing trend, and one
    result is kept: the one that reaches its trend, else a monotone one
    over a non-monotone one; the larger empirical-Bayes IV (defined in
    stage 4) decides between equals. Merging stops at `min_bins`, which
    takes precedence over the trend, so the reported WoE can be
    non-monotone, for example when the feature carries little signal or
    its relationship with the target is not monotone. A smaller
    `min_bins` leaves more room for a monotone result.

4.  **IV Optimization:** If the number of bins exceeds `max_bins`, the
    algorithm repeatedly merges the pair of adjacent bins whose fusion
    loses the least total Information Value (all bins renormalized after
    the merge). The IV that decides the merge is an empirical-Bayes IV:
    each bin's event rate is shrunk towards the overall rate by a beta
    prior worth 50 pseudo-observations, so a bin isolating a handful of
    rows with an extreme observed rate earns little IV (minimum evidence
    per bin). The reported WoE and IV are not shrunk.

The combination of IV-driven merging and stability constraints makes
JEDI effective for datasets with noise or non-monotonic initial
distributions that require smoothing.

**WoE and IV of an empty cell.** WoE and IV use the raw class shares
\\p_i = n\_{i,1}/N_1\\ and \\q_i = n\_{i,0}/N_0\\, with no smoothing. A
bin with no events (or no non-events) has the zero share replaced by
\\10^{-10}\\, so its WoE is \\\ln(10^{-10}/q_i)\\ (or
\\\ln(p_i/10^{-10})\\), about \\-20\\ to \\-22\\ (or \\+20\\ to \\+22\\)
for shares of 5% to 30%. It is not clamped to \\\pm 20\\, the limit
several other engines apply. The IV contribution (of order 1 or more) is
an artifact of that floor, not evidence of predictive power. Treat such
a bin as a sign that `min_bins`, `bin_cutoff` or the data need
attention.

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

[`ob_numerical_cm`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_cm.md),
[`ob_numerical_ir`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_ir.md)

## Examples

``` r
# Example: Binning a variable with a complex relationship
set.seed(123)
feature <- rnorm(1000)
# Target probability has a quadratic component (non-monotonic)
# JEDI will try to force a monotonic approximation that maximizes IV
target <- rbinom(1000, 1, plogis(0.5 * feature + 0.1 * feature^2))

result <- ob_numerical_jedi(feature, target,
  min_bins = 3,
  max_bins = 6,
  max_n_prebins = 20
)

print(result$bin)
#> [1] "(-Inf;-1.052513]"      "(-1.052513;-0.097412]" "(-0.097412;0.126316]" 
#> [4] "(0.126316;0.373241]"   "(0.373241;0.664416]"   "(0.664416;+Inf]"      
```
