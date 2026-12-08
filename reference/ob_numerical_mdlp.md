# Bottom-Up MDL-Cost Merging for Numerical Features (mdlp)

Discretizes numerical features by bottom-up merging under a Minimum
Description Length (MDL) cost: starting from equal-frequency pre-bins,
it merges, one adjacent pair at a time, the pair whose merge lowers the
cost \\\log_2(k-1) + \sum_i m_i \mathrm{Ent}(S_i)\\ the most, and stops
at a local optimum of that cost, at `max_bins` or at `min_bins`. Further
merges then enforce `max_bins`, `bin_cutoff` and monotonicity. The
search is greedy, not exact, and it is not the recursive Fayyad-Irani
criterion, which
[`ob_numerical_fast_mdlp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_fast_mdlp.md)
implements.

## Usage

``` r
ob_numerical_mdlp(
  feature,
  target,
  min_bins = 3,
  max_bins = 5,
  bin_cutoff = 0.05,
  max_n_prebins = 20,
  convergence_threshold = 1e-06,
  max_iterations = 1000,
  laplace_smoothing = 0.5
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
  Must have the same length as `feature`. Missing values are not
  permitted (an error is raised).

- min_bins:

  Minimum number of bins to generate (default: 3). Must be at least 2.
  If the number of unique feature values is less than `min_bins`, the
  algorithm adjusts automatically.

- max_bins:

  Maximum number of bins to generate (default: 5). Must be greater than
  or equal to `min_bins`. Acts as a hard constraint after MDLP
  optimization. When the MDL criterion would stop at more bins than
  `max_bins` allows, merging continues past the MDL optimum, each step
  taking the pair with the smallest increase in MDL cost, until the cap
  is met. `min_bins` is never violated to satisfy it.

- bin_cutoff:

  Minimum fraction of total observations required in each bin (default:
  0.05). Bins with frequency below this threshold are merged with
  adjacent bins to ensure statistical reliability. Must be in the range
  (0, 1).

- max_n_prebins:

  Maximum number of pre-bins before MDLP optimization (default: 20).
  Higher values allow finer granularity but increase computational cost.
  Must be at least 2.

- convergence_threshold:

  Convergence threshold for iterative optimization (default: 1e-6).
  Accepted for interface compatibility and not used: the MDL cost
  function and `max_iterations` decide when merging stops.

- max_iterations:

  Maximum number of iterations for bin merging operations (default:
  1000). Prevents infinite loops in pathological cases. A warning is
  issued if this limit is reached.

- laplace_smoothing:

  Laplace smoothing parameter for WoE calculation (default: 0.5).
  Prevents division by zero and stabilizes WoE estimates in bins with
  zero counts for one class. Must be non-negative. Higher values
  increase regularization but may dilute signal in small bins.

## Value

A list containing:

- id:

  Integer vector of bin identifiers (1-based indexing).

- bin:

  Character vector of bin intervals in the format `"(lower;upper]"`. The
  first bin starts with `-Inf` and the last bin ends with `+Inf`.

- woe:

  Numeric vector of Weight of Evidence values for each bin, computed
  with Laplace smoothing.

- iv:

  Numeric vector of Information Value contributions for each bin.

- count:

  Integer vector of total observations in each bin.

- count_pos:

  Integer vector of positive class (target = 1) counts per bin.

- count_neg:

  Integer vector of negative class (target = 0) counts per bin.

- cutpoints:

  Numeric vector of cutpoints defining bin boundaries (excluding -Inf
  and +Inf). These are the upper bounds of bins 1 to k-1.

- total_iv:

  Numeric scalar representing the total Information Value (sum of all
  bin IVs).

- converged:

  Logical flag indicating whether the algorithm converged. Set to
  `FALSE` if `max_iterations` was reached during any merging phase.

- iterations:

  Integer count of iterations performed across all optimization phases
  (MDL merging, rare bin merging, monotonicity enforcement).

## Details

**Algorithm Overview**

The MDLP algorithm executes in five sequential phases:

**Phase 1: Data Preparation and Validation**

Input data is validated for:

- Binary target (only 0 and 1 values)

- Parameter consistency (`min_bins <= max_bins`, valid ranges)

- Missing values: `NA`/`NaN` rows get a bin of their own, and `Inf`
  values are kept in the extreme bins

Feature-target pairs are sorted by feature value in ascending order,
enabling efficient bin assignment via linear scan.

**Phase 2: Equal-Frequency Pre-binning**

Initial bins are created by dividing the sorted data into approximately
equal-sized groups:

\$\$n\_{\text{records/bin}} = \max\left(1, \left\lfloor
\frac{N}{\text{max\\n\\prebins}} \right\rfloor\right)\$\$

This ensures each pre-bin has sufficient observations for stable entropy
estimation. Bin boundaries are set to feature values at split points,
with first and last boundaries at \\-\infty\\ and \\+\infty\\.

For each bin \\i\\, Shannon entropy is computed:

\$\$H(S_i) = -p_i \log_2(p_i) - q_i \log_2(q_i)\$\$

where \\p_i = n_i^{+} / n_i\\ (proportion of positives) and \\q_i = 1 -
p_i\\. Pure bins (\\p_i = 0\\ or \\p_i = 1\\) have \\H(S_i) = 0\\.

**Performance Note**: Entropy calculation uses a precomputed lookup
table for bin counts 0-100, achieving 30-50% speedup compared to runtime
computation.

**Phase 3: MDL-Based Greedy Merging**

The core optimization minimizes the Minimum Description Length, defined
as:

\$\$\text{MDL}(k) = L\_{\text{model}}(k) + L\_{\text{data}}(k)\$\$

where:

- **Model Cost**: \\L\_{\text{model}}(k) = \log_2(k - 1)\\

  Encodes the number of bins. Increases logarithmically with bin count,
  penalizing complex models.

- **Data Cost**: \\L\_{\text{data}}(k) = \sum\_{i=1}^{k} n_i \cdot
  H(S_i)\\

  Measures unexplained uncertainty after binning. Lower values indicate
  better class separation.

The algorithm iteratively evaluates all \\k-1\\ adjacent bin pairs,
computing \\\text{MDL}(k-1)\\ for each potential merge. The pair
minimizing MDL cost is merged, continuing until:

1.  \\k = \text{min\\bins}\\, or

2.  No merge reduces MDL cost (local optimum), or

3.  `max_iterations` is reached

**Phase 4: Rare Bin Handling**

Bins with frequency \\n_i / N \< \text{bin\\cutoff}\\ are merged with
adjacent bins. The merge direction (left or right) is chosen by
minimizing post-merge entropy:

\$\$\text{direction} = \arg\min\_{d \in \\\text{left}, \text{right}\\}
H(S_i \cup S\_{i+d})\$\$

This preserves class homogeneity while ensuring statistical reliability.

**Phase 5: Monotonicity Enforcement (Optional)**

If WoE values violate monotonicity (\\\text{WoE}\_i \<
\text{WoE}\_{i-1}\\), bins are iteratively merged until:

\$\$\text{WoE}\_1 \le \text{WoE}\_2 \le \cdots \le \text{WoE}\_k\$\$

Merge decisions prioritize preserving Information Value:

\$\$\Delta \text{IV} = \text{IV}\_i + \text{IV}\_{i+1} -
\text{IV}\_{\text{merged}}\$\$

Merges proceed only if \\\text{IV}\_{\text{merged}} \ge 0.5 \times
(\text{IV}\_i + \text{IV}\_{i+1})\\.

**Weight of Evidence Computation**

WoE for bin \\i\\ includes Laplace smoothing to handle zero counts:

\$\$\text{WoE}\_i = \ln\left(\frac{n_i^{+} + \alpha}{n^{+} + k\alpha}
\bigg/ \frac{n_i^{-} + \alpha}{n^{-} + k\alpha}\right)\$\$

where \\\alpha = \text{laplace\\smoothing}\\ and \\k\\ is the number of
bins.

**Edge cases**:

- If \\n_i^{+} + \alpha = n_i^{-} + \alpha = 0\\: \\\text{WoE}\_i = 0\\

- If \\n_i^{+} + \alpha = 0\\: \\\text{WoE}\_i = -20\\ (capped)

- If \\n_i^{-} + \alpha = 0\\: \\\text{WoE}\_i = +20\\ (capped)

Information Value is computed as:

\$\$\text{IV}\_i = \left(\frac{n_i^{+} + \alpha}{n^{+} + k\alpha} -
\frac{n_i^{-} + \alpha}{n^{-} + k\alpha}\right) \times \text{WoE}\_i\$\$

**Comparison with Other Methods**

|  |  |  |
|----|----|----|
| **Method** | **Stopping Criterion** | **Optimality** |
| MDLP | Information-theoretic (MDL cost) | Local optimum of the MDL cost (greedy) |
| LDB | Heuristic (density minima) | No formal optimality |
| MBLP | Heuristic (IV loss threshold) | Greedy approximation |
| ChiMerge | Statistical (\\\chi^2\\ test) | Dependent on significance level |

**Computational Complexity**

- Sorting: \\O(N \log N)\\

- Pre-binning: \\O(N)\\

- MDL optimization: \\O(k^3 \times I)\\ where \\I\\ is the number of
  merge iterations (typically \\I \approx k\\)

- Total: \\O(N \log N + k^3 \times I)\\

For typical credit scoring datasets (\\N \sim 10^5\\, \\k \sim 5\\),
runtime is dominated by sorting.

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

- Fayyad, U. M., & Irani, K. B. (1993). "Multi-Interval Discretization
  of Continuous-Valued Attributes for Classification Learning".
  *Proceedings of the 13th International Joint Conference on Artificial
  Intelligence (IJCAI)*, pp. 1022-1027.

- Rissanen, J. (1978). "Modeling by shortest data description".
  *Automatica*, 14(5), 465-471.

- Shannon, C. E. (1948). "A Mathematical Theory of Communication". *Bell
  System Technical Journal*, 27(3), 379-423.

- Dougherty, J., Kohavi, R., & Sahami, M. (1995). "Supervised and
  Unsupervised Discretization of Continuous Features". *Proceedings of
  the 12th International Conference on Machine Learning (ICML)*, pp.
  194-202.

- Witten, I. H., Frank, E., & Hall, M. A. (2011). *Data Mining:
  Practical Machine Learning Tools and Techniques* (3rd ed.). Morgan
  Kaufmann.

- Cerqueira, V., & Torgo, L. (2019). "Automatic Feature Engineering for
  Predictive Modeling of Multivariate Time Series". arXiv:1910.01344.

## See also

[`ob_numerical_ldb`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_ldb.md)
for density-based binning,
[`ob_numerical_mblp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mblp.md)
for monotonicity-constrained binning.

## Author

Lopes, J. E. (algorithm implementation based on Fayyad & Irani, 1993)

## Examples

``` r
# \donttest{
# Simulate overdispersed credit scoring data with noise
set.seed(2024)
n <- 10000

# Create feature with multiple regimes and noise
feature <- c(
  rnorm(3000, mean = 580, sd = 70), # High-risk cluster
  rnorm(4000, mean = 680, sd = 50), # Medium-risk cluster
  rnorm(2000, mean = 740, sd = 40), # Low-risk cluster
  runif(1000, min = 500, max = 800) # Noise (uniform distribution)
)

target <- c(
  rbinom(3000, 1, 0.30), # 30% default rate
  rbinom(4000, 1, 0.12), # 12% default rate
  rbinom(2000, 1, 0.04), # 4% default rate
  rbinom(1000, 1, 0.15) # Noisy segment
)

# Apply MDLP with default parameters
result <- ob_numerical_mdlp(
  feature = feature,
  target = target,
  min_bins = 3,
  max_bins = 5,
  bin_cutoff = 0.05,
  max_n_prebins = 20
)

# Inspect results
print(result$bin)
#> [1] "(-Inf;510.448911]"       "(510.448911;603.704976]"
#> [3] "(603.704976;667.853713]" "(667.853713;721.516875]"
#> [5] "(721.516875;+Inf]"      
print(data.frame(
  Bin = result$bin,
  WoE = round(result$woe, 4),
  IV = round(result$iv, 4),
  Count = result$count
))
#>                       Bin     WoE     IV Count
#> 1       (-Inf;510.448911]  0.7667 0.0372   500
#> 2 (510.448911;603.704976]  0.5199 0.0638  2000
#> 3 (603.704976;667.853713]  0.1584 0.0066  2500
#> 4 (667.853713;721.516875] -0.3299 0.0243  2500
#> 5       (721.516875;+Inf] -0.7151 0.0996  2500

cat(sprintf("\nTotal IV: %.4f\n", result$total_iv))
#> 
#> Total IV: 0.2315
cat(sprintf("Converged: %s\n", result$converged))
#> Converged: TRUE
cat(sprintf("Iterations: %d\n", result$iterations))
#> Iterations: 3

# Verify monotonicity
is_monotonic <- all(diff(result$woe) >= -1e-10)
cat(sprintf("WoE Monotonic: %s\n", is_monotonic))
#> WoE Monotonic: FALSE

# Compare with different Laplace smoothing
result_nosmooth <- ob_numerical_mdlp(
  feature = feature,
  target = target,
  laplace_smoothing = 0.0 # No smoothing (risky for rare bins)
)

result_highsmooth <- ob_numerical_mdlp(
  feature = feature,
  target = target,
  laplace_smoothing = 2.0 # Higher regularization
)

# Compare WoE stability
data.frame(
  Bin = seq_along(result$woe),
  WoE_default = result$woe,
  WoE_no_smooth = result_nosmooth$woe,
  WoE_high_smooth = result_highsmooth$woe
)
#>   Bin WoE_default WoE_no_smooth WoE_high_smooth
#> 1   1   0.7667188     0.7659946       0.7688491
#> 2   2   0.5198715     0.5204231       0.5182245
#> 3   3   0.1584371     0.1588396       0.1572366
#> 4   4  -0.3298914    -0.3300563      -0.3293986
#> 5   5  -0.7150561    -0.7158989      -0.7125453

# Visualize binning structure
oldpar <- par(mfrow = c(1, 2))

# WoE plot
plot(result$woe,
  type = "b", col = "blue", pch = 19,
  xlab = "Bin", ylab = "WoE",
  main = "Weight of Evidence by Bin"
)
grid()

# IV contribution plot
barplot(result$iv,
  names.arg = seq_along(result$iv),
  col = "steelblue", border = "white",
  xlab = "Bin", ylab = "IV Contribution",
  main = sprintf("Total IV = %.4f", result$total_iv)
)
grid()

par(oldpar)
# }
```
