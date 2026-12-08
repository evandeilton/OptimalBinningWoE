# Optimal Binning for Numerical Variables using Entropy-Based Partitioning

Implements a supervised binning algorithm that uses Information Gain
(Entropy) to identify the most informative initial split points,
followed by a bottom-up merging process to satisfy constraints (minimum
frequency, monotonicity, max bins).

Despite the name (`udt`, for "Unsupervised Decision Trees"), this method
is strictly \*\*supervised\*\* (uses target variable) and operates
\*\*bottom-up\*\* after an initial entropy-based selection of cutpoints.
It is particularly effective when the relationship between feature and
target is non-linear but highly informative in specific regions.

## Usage

``` r
ob_numerical_udt(
  feature,
  target,
  min_bins = 3,
  max_bins = 5,
  bin_cutoff = 0.05,
  max_n_prebins = 20,
  laplace_smoothing = 0.5,
  monotonicity_direction = "none",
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

  Integer vector of binary target values (must contain only 0 and 1).
  Must have the same length as `feature`.

- min_bins:

  Minimum number of bins (default: 3). Must be at least 2.

- max_bins:

  Maximum number of bins (default: 5). Must be greater than or equal to
  `min_bins`. It is a ceiling, not a target: the number of bins is
  chosen by BIC in `[min_bins, max_bins]` (see Details, Phase 4).

- bin_cutoff:

  Minimum fraction of total observations per bin (default: 0.05). Bins
  below this threshold are merged based on Event Rate similarity.

- max_n_prebins:

  Maximum number of pre-bins (default: 20). The algorithm grows a tree
  of at most `max_n_prebins` cutpoints chosen by Information Gain.
  **Performance Note**: High values (\>50) may significantly slow down
  processing for large datasets: every tree split rescans its leaf (O(N)
  per split).

- laplace_smoothing:

  Laplace smoothing parameter (default: 0.5) for WoE calculation.

- monotonicity_direction:

  String specifying monotonicity constraint:

  - `"none"` (default): No monotonicity enforcement.

  - `"increasing"`: WoE must be non-decreasing.

  - `"decreasing"`: WoE must be non-increasing.

  - `"auto"`: Automatically determined by Pearson correlation.

- convergence_threshold:

  Convergence threshold for IV optimization (default: 1e-6).

- max_iterations:

  Maximum iterations for optimization loop (default: 1000).

## Value

A list containing:

- id:

  Integer bin identifiers (1-based).

- bin:

  Character bin intervals `"(lower;upper]"`.

- woe:

  Numeric WoE values.

- iv:

  Numeric IV contributions.

- event_rate:

  Numeric event rates.

- count:

  Integer total observations.

- count_pos:

  Integer positive class counts.

- count_neg:

  Integer negative class counts.

- cutpoints:

  Numeric bin boundaries.

- total_iv:

  Total Information Value.

- gini:

  Gini index (2\*AUC - 1) calculated on the binned data.

- ks:

  Kolmogorov-Smirnov statistic calculated on the binned data.

- converged:

  Logical convergence flag.

- monotonic:

  Logical. TRUE when the final WoE of the regular bins is monotone (in
  the reported direction when one is fixed), checked on the reported WoE
  and on the reference WoE `log((count_pos + 0.5) / (count_neg + 0.5))`.
  When monotonicity was requested and this is FALSE (the merges stop at
  `min_bins`), a warning is raised.

- iterations:

  Integer iteration count.

## Details

**Algorithm Overview**

The UDT algorithm executes in four phases:

**Phase 1: Entropy-Based Pre-binning**

The algorithm evaluates every possible cutpoint \\c\\ (midpoints between
sorted unique values) using Information Gain (IG): \$\$IG(S, c) = H(S) -
\left( \frac{\|S_L\|}{\|S\|} H(S_L) + \frac{\|S_R\|}{\|S\|} H(S_R)
\right)\$\$

Pre-bins are grown as a best-first recursive tree: the IG of every
cutpoint is recomputed inside each current leaf, the leaf whose best
split removes the most entropy (\\\|S\| \cdot IG\\) is split next, and
both children must hold at least
`max(ceiling(bin_cutoff * N), min(7, N %/% min_bins))` observations (7
is the usual minimum leaf size of CART, `rpart`'s `minbucket`; it only
binds for small samples). Splitting stops at `max_n_prebins` cutpoints
or when no split has a positive gain (if fewer than `min_bins` leaves
exist at that point, the largest leaf is split at its median). Splitting
inside each leaf keeps the cutpoints from piling up next to a single
change point.

**Phase 2: Rare Bin Merging**

Bins with frequency \\\< \text{bin\\cutoff}\\ are merged. The merge
partner is chosen to minimize the difference in Event Rates:
\$\$\text{merge\\idx} = \arg\min\_{j \in \\i-1, i+1\\} \|ER_i -
ER_j\|\$\$ This differs from IV-based methods and aims to preserve local
risk probability smoothness.

**Phase 3: Monotonicity Enforcement**

If requested, monotonicity is enforced by iteratively merging bins that
violate the specified direction (`"increasing"`, `"decreasing"`, or
`"auto"`). Auto-direction is determined by the sign of the Pearson
correlation between feature and target.

**Phase 4: Constraint Satisfaction**

If \\k \> \text{max\\bins}\\, bins are merged minimizing IV loss until
the constraint is met. The merges then continue down to `min_bins`, and
the partition with the largest Schwarz (1978) BIC of the binned
event-rate model, \$\$\mathrm{BIC} = \sum_j \left\[ n^+\_j \log \hat
p_j + n^-\_j \log (1 - \hat p_j) \right\] - \frac{K - 1}{2} \log N,\$\$
is kept (ties: fewer bins). A bin is kept only when it raises the
log-likelihood by more than \\\log(N) / 2\\, so `max_bins` is a ceiling,
not a target; always returning `max_bins` bins over-split small samples
and rare events.

**Warning on Complexity**

The pre-binning phase evaluates Information Gain for *all* unique
values, once per tree split: \\O(N \log N + N \cdot P)\\ for \\P\\
pre-bins.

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

- Quinlan, J. R. (1986). "Induction of Decision Trees". *Machine
  Learning*, 1(1), 81-106.

- Fayyad, U. M., & Irani, K. B. (1992). "On the Handling of
  Continuous-Valued Attributes in Decision Tree Generation". *Machine
  Learning*, 8, 87-102.

- Liu, H., et al. (2002). "Discretization: An Enabling Technique". *Data
  Mining and Knowledge Discovery*, 6(4), 393-423.

## See also

[`ob_numerical_mdlp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mdlp.md)
for a pure MDL-based approach,
[`ob_numerical_sketch`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_sketch.md)
for fast approximation on large data.

## Author

Lopes, J. E.
