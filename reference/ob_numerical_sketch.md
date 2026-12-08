# Exact Dynamic Programming over Quantile-Sketch Candidates for Numerical Variables (sketch)

Bins a numerical feature by exact dynamic programming over candidate cut
points taken from a compactor quantile sketch in the style of the KLL
sketch (Karnin, Lang, Liberty, 2016). For each number of bins between
`min_bins` and `max_bins`, the dynamic program finds the contiguous
partition of the intervals between consecutive candidates with the
largest smoothed Information Value (with the minimum bin size and,
optionally, monotonicity inside the search); the number of bins is then
chosen by BIC. The search is exact over the candidates, which are at
most 36 sketch quantiles (every boundary between distinct values when N
\<= 50).

The sketch only proposes candidates: the whole feature is held in memory
and every bin statistic is computed exactly from the data, so the method
does not reduce memory use. A final pass merges adjacent bins that
violate monotonicity or `bin_cutoff`; it changes the result only when
the search could not meet those constraints.

## Usage

``` r
ob_numerical_sketch(
  feature,
  target,
  min_bins = 3,
  max_bins = 5,
  bin_cutoff = 0.05,
  max_n_prebins = 20,
  monotonic = TRUE,
  convergence_threshold = 1e-06,
  max_iterations = 1000,
  sketch_k = 200
)
```

## Arguments

- feature:

  A numeric vector representing the continuous predictor variable.
  Missing values (`NA`/`NaN`) get a bin of their own (see "Missing
  values"); `-Inf` and `+Inf` fall in the first and last bin and never
  become a cutpoint. The sketch summarizes the finite values; with fewer
  than two distinct finite values a single bin is returned.

- target:

  Integer vector of binary target values (must contain only 0 and 1).
  Must have the same length as `feature`. Missing values are not
  permitted.

- min_bins:

  Minimum number of bins (default: 3). Must be at least 2.

- max_bins:

  Maximum number of bins (default: 5). Must be \>= `min_bins`. It is a
  ceiling, not a target: the number of bins is chosen by BIC in
  `[min_bins, max_bins]` (see Details, Phase 3).

- bin_cutoff:

  Minimum fraction of total observations per bin (default: 0.05). Must
  be in (0, 1). Bins with fewer observations will be merged with
  neighbors.

- max_n_prebins:

  Accepted for compatibility with the other binning functions (default:
  20; must be in \[2, 1000\]). It does not bound the candidates: the
  candidate grid is a fixed set of at most 36 sketch quantiles.

- monotonic:

  Logical flag to enforce WoE monotonicity (default: TRUE). Uses a
  monotone constraint inside the cutpoint optimization, then pools
  adjacent violators. Direction (increasing/decreasing) is the one with
  the larger BIC.

- convergence_threshold:

  Convergence threshold (default: 1e-6). Must be positive; accepted for
  compatibility and not used: the selected cutpoints never exceed
  `max_bins - 1`, so no iterative bin-count reduction is needed.

- max_iterations:

  Integer (default: 1000). Must be at least 1; accepted for
  compatibility and not used: the dynamic program over the candidates
  does not iterate.

- sketch_k:

  Integer parameter controlling sketch accuracy (default: 200). Larger
  values improve quantile precision and enlarge the sketch.
  **Approximation error**: observed rank error about \\1/k\\ of the
  sample size (200 → about 0.5%). **Valid range**: \[10, 1000\]. Typical
  values: 50 (fast), 200 (balanced), 500 (precise).

## Value

A list of class `c("OptimalBinningSketch", "OptimalBinning", "list")`
containing:

- id:

  Numeric vector of bin identifiers (1-based indexing).

- bin:

  Character vector of right-closed bin labels `"(lower;upper]"`; the
  first bin is labeled from `-Inf` and the last one up to `+Inf`.

- bin_lower:

  Numeric vector of lower bin boundaries: the observed minimum
  (included) for the first bin, the previous cutpoint (excluded)
  otherwise.

- bin_upper:

  Numeric vector of upper bin boundaries (included); the observed
  maximum for the last bin.

- woe:

  Numeric vector of Weight of Evidence values. Monotonic if
  `monotonic = TRUE`.

- iv:

  Numeric vector of Information Value contributions per bin.

- count:

  Integer vector of total observations per bin.

- count_pos:

  Integer vector of positive class (target = 1) counts per bin.

- count_neg:

  Integer vector of negative class (target = 0) counts per bin.

- total_iv:

  Total Information Value (sum of bin IVs).

- cutpoints:

  Numeric vector of bin split points (length = number of bins - 1).
  These are the internal boundaries between bins.

- converged:

  Logical flag indicating whether optimization converged.

- monotonic:

  Logical. TRUE when the final WoE of the regular bins is monotone (in
  the reported direction when one is fixed), checked on the reported WoE
  and on the reference WoE `log((count_pos + 0.5) / (count_neg + 0.5))`.
  When monotonicity was requested and this is FALSE (the merges stop at
  `min_bins`), a warning is raised.

- iterations:

  Integer number of optimization iterations performed.

## Details

**Algorithm Overview**

The sketch-based binning algorithm executes in four phases:

**Phase 1: KLL Sketch Construction**

The KLL Sketch maintains a compressed, multi-level representation of the
data distribution:

\$\$\text{Sketch} = \\\text{Compactor}\_0, \text{Compactor}\_1, \ldots,
\text{Compactor}\_L\\\$\$

where each \\\text{Compactor}\_\ell\\ stores items with weight
\\2^\ell\\. When a compactor exceeds capacity \\k\\ (controlled by
`sketch_k`), it is compacted.

**Theoretical Guarantees** (Karnin et al., 2016):

For a quantile \\q\\ with estimated value \\\hat{q}\\:

\$\$\|\text{rank}(\hat{q}) - q \cdot N\| \le \epsilon \cdot N\$\$

where \\\epsilon \approx O(1/k)\\ and space complexity is \\O(k
\log(N/k))\\.

This implementation compacts deterministically (the kept element of each
pair alternates between levels) instead of using KLL's random coin, so
results are reproducible without a seed. Its worst-case rank error is
\\O(\log(N/k)/k)\\; the observed error is about \\1/k\\. The quantiles
only propose candidate cutpoints: every bin statistic is then computed
exactly from the data.

**Phase 2: Candidate Extraction**

At most 36 quantiles are extracted from the sketch, finer in the tails:
the 1%, 2%, ..., 10% and 90%, 91%, ..., 99% quantiles and the 10% to 85%
quantiles in steps of 5%. Duplicate values are dropped.

**Phase 3: Optimal Cutpoint Selection**

An exact Dynamic Programming over the intervals between consecutive
candidates (at most 36 sketch quantiles; for N \<= 50, the boundaries
between consecutive distinct values) returns the partition with the
largest total IV for each number of bins \\K\\ between `min_bins` and
`max_bins`. Among them, the one with the largest Schwarz (1978) BIC of
the binned event-rate model, \$\$\mathrm{BIC} = \sum_j \left\[ n^+\_j
\log \hat p_j + n^-\_j \log (1 - \hat p_j) \right\] - \frac{K - 1}{2}
\log N,\$\$ is kept (ties: fewer bins): a bin is added only when it
raises the log-likelihood by more than \\\log(N) / 2\\, so `max_bins` is
a ceiling, not a target. Picking the \\K\\ with the largest training IV
over-split small samples and rare events. With `monotonic = TRUE` the
optimization is restricted to partitions with a monotone (smoothed) WoE,
in both directions, and the BIC decides between them. The objective is
the IV with normalized Jeffreys smoothing (0.5 per bin and class), and
every bin must hold at least `ceiling(bin_cutoff * N)` observations
inside the optimization. When no number of bins in that range can give
every bin that many observations, `min_bins` bins as large as possible
are used.

**Phase 4: Bin Refinement**

Bins are refined through frequency constraint enforcement, monotonicity
enforcement (if requested). Bins that hold no observation are always
merged.

**Computational Complexity**

With \\C\\ candidates (\\C \le 36\\, or the number of distinct values
minus one when N \<= 50) and \\K\_{max}\\ = `max_bins`:

- **Time**: one pass over the data to build the sketch; \\O(N \log C)\\
  to assign the rows to the \\C + 1\\ intervals between candidates;
  \\O(K C^3)\\ for the dynamic program with \\K\\ bins, so about
  \\O(K\_{max}^2 C^3)\\ over the range `[min_bins, max_bins]` (twice
  that with `monotonic = TRUE`, which searches both directions).

- **Space**: the feature and target are held in memory (\\O(N)\\); the
  dynamic program tables take \\O(K C^2)\\.

**When to Use Sketch-based Binning**

The cost of the search does not grow with N beyond the passes that build
the sketch and assign the rows, which suits large samples held in
memory. The method does not reduce memory use and does not process data
streams.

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

- Karnin, Z., Lang, K., & Liberty, E. (2016). "Optimal Quantile
  Approximation in Streams". *Proceedings of the 57th Annual IEEE
  Symposium on Foundations of Computer Science (FOCS)*, 71-78.
  [doi:10.1109/FOCS.2016.17](https://doi.org/10.1109/FOCS.2016.17)

- Greenwald, M., & Khanna, S. (2001). "Space-efficient online
  computation of quantile summaries". *ACM SIGMOD Record*, 30(2), 58-66.
  [doi:10.1145/376284.375670](https://doi.org/10.1145/376284.375670)

- Barlow, R. E., Bartholomew, D. J., Bremner, J. M., & Brunk, H. D.
  (1972). *Statistical Inference Under Order Restrictions*. Wiley.

- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and
  Implementing Intelligent Credit Scoring*. Wiley.
  [doi:10.1002/9781119201731](https://doi.org/10.1002/9781119201731)

## See also

[`ob_numerical_mdlp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mdlp.md),
[`ob_numerical_mblp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mblp.md)

## Author

Lopes, J. E.

## Examples

``` r
# \donttest{
# Example 1: Basic usage with simulated data
set.seed(123)
feature <- rnorm(500, mean = 100, sd = 20)
target <- rbinom(500, 1, prob = plogis((feature - 100) / 20))

result <- ob_numerical_sketch(
  feature = feature,
  target = target,
  min_bins = 3,
  max_bins = 5
)

# Display results
print(data.frame(
  Bin = result$id,
  Count = result$count,
  WoE = round(result$woe, 4),
  IV = round(result$iv, 4)
))
#>   Bin Count     WoE     IV
#> 1   1   102 -1.6296 0.4423
#> 2   2    97 -0.6650 0.0825
#> 3   3   225  0.3892 0.0676
#> 4   4    76  1.7973 0.3985

# Example 2: Comparing different sketch_k values
set.seed(456)
x <- rnorm(1000, 50, 15)
y <- rbinom(1000, 1, prob = 0.3)

result_k50 <- ob_numerical_sketch(x, y, sketch_k = 50)
result_k200 <- ob_numerical_sketch(x, y, sketch_k = 200)

cat("K=50 IV:", sum(result_k50$iv), "\n")
#> K=50 IV: 0.00906071 
cat("K=200 IV:", sum(result_k200$iv), "\n")
#> K=200 IV: 0.01046609 
# }
```
