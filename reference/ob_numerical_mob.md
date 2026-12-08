# Optimal Binning for Numerical Features using Monotonic Optimal Binning

Implements Monotonic Optimal Binning (MOB), a greedy supervised
discretization algorithm that merges adjacent bins by Information Value
loss and enforces monotonicity in Weight of Evidence (WoE) values; the
search is not exact. MOB is designed for credit scoring and risk
modeling applications where monotonicity is a **regulatory requirement**
or essential for model interpretability and stakeholder acceptance.

Unlike heuristic methods that treat monotonicity as a post-processing
step, MOB integrates monotonicity constraints into the merge loop,
aiming for \\\text{WoE}\_1 \le \text{WoE}\_2 \le \cdots \le
\text{WoE}\_k\\ (or the reverse for decreasing patterns); the
monotonicity merges stop at `min_bins` and `max_iterations`, so a
violation can remain.

## Usage

``` r
ob_numerical_mob(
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
  become a cutpoint. The engine's totals for WoE, IV and `bin_cutoff`
  cover the non-missing rows.

- target:

  Integer vector of binary target values (must contain only 0 and 1).
  Must have the same length as `feature`.

- min_bins:

  Minimum number of bins to generate (default: 3). Must be at least 2.
  Acts as a hard constraint during monotonicity enforcement; the
  algorithm will not merge below this threshold even if violations
  persist.

- max_bins:

  Maximum number of bins to generate (default: 5). Must be greater than
  or equal to `min_bins`. The algorithm reduces bins via greedy merging
  if the initial count exceeds this limit.

- bin_cutoff:

  Minimum fraction of total observations required in each bin (default:
  0.05). Bins with frequency below this threshold are merged with
  adjacent bins. Must be in the range (0, 1).

- max_n_prebins:

  Maximum number of pre-bins before optimization (default: 20). Controls
  granularity of initial equal-frequency discretization. Must be at
  least equal to `min_bins`.

- convergence_threshold:

  Convergence threshold for iterative optimization (default: 1e-6). Must
  be positive; accepted for interface compatibility and not used:
  `max_iterations` is the stopping limit.

- max_iterations:

  Maximum number of iterations for bin merging and monotonicity
  enforcement (default: 1000). Prevents infinite loops in pathological
  cases. When the limit is reached with merges still pending,
  `converged` is `FALSE`.

- laplace_smoothing:

  Laplace smoothing parameter for WoE calculation (default: 0.5).
  Prevents division by zero and stabilizes WoE estimates in bins with
  zero counts for one class. Must be non-negative. Standard values: 0.5
  (Laplace), 1.0 (Jeffreys prior).

## Value

A list containing:

- id:

  Integer vector of bin identifiers (1-based indexing).

- bin:

  Character vector of right-closed bin intervals in the format
  `"(lower;upper]"`. The first bin starts with `-Inf` and the last bin
  ends with `+Inf`.

- woe:

  Numeric vector of Weight of Evidence values for each bin. Monotonic
  (either non-decreasing or non-increasing) unless `min_bins` or
  `max_iterations` stops the merging first (no warning is issued; check
  the returned WoE).

- iv:

  Numeric vector of Information Value contributions for each bin.

- count:

  Integer vector of total observations in each bin.

- count_pos:

  Integer vector of positive class (target = 1) counts per bin.

- count_neg:

  Integer vector of negative class (target = 0) counts per bin.

- event_rate:

  Numeric vector of event rates (proportion of positives) per bin.

- cutpoints:

  Numeric vector of cutpoints defining bin boundaries (excluding -Inf
  and +Inf). These are the upper bounds of bins 1 to k-1.

- total_iv:

  Numeric scalar representing the total Information Value (sum of all
  bin IVs).

- converged:

  Logical flag indicating whether the algorithm converged within
  `max_iterations`. `FALSE` indicates the iteration limit was reached
  during rare bin merging or monotonicity enforcement.

- iterations:

  Integer count of iterations performed across all optimization phases
  (rare bin merging + monotonicity enforcement + bin reduction).

## Details

**Algorithm Overview**

The MOB algorithm executes in five sequential phases with strict
monotonicity enforcement integrated throughout:

**Phase 1: Equal-Frequency Pre-binning**

Initial bins are created by dividing sorted data into approximately
equal-sized groups:

\$\$n\_{\text{bin}} = \left\lfloor \frac{N}{\min(\text{max\\n\\prebins},
n\_{\text{unique}})} \right\rfloor\$\$

Bin boundaries are set to feature values at split points, ensuring no
gaps between consecutive bins. First and last boundaries are set to
\\-\infty\\ and \\+\infty\\.

This approach balances statistical stability (sufficient observations
per bin) with granularity (ability to detect local patterns).

**Phase 2: Rare Bin Merging**

Bins with total count below `bin_cutoff` \\\times N\\ are iteratively
merged. The merge direction (left or right) is chosen to minimize
Information Value loss, i.e. to keep the largest total IV over all \\k -
1\\ bins after the merge:

\$\$\text{direction} = \arg\max\_{d \in \\\text{left}, \text{right}\\}
\sum\_{j=1}^{k-1} \text{IV}^{EB}\_j(\text{merge } i, i+d)\$\$

where \\\text{IV}^{EB}\\ is an empirical-Bayes IV: each bin's event rate
is shrunk towards the overall rate by a beta prior worth 50
pseudo-observations, so a few rows with an extreme observed rate are not
kept apart on weak evidence. The shrinkage only decides the direction;
reported WoE and IV are unchanged.

Merging continues until all bins meet the frequency threshold or
`min_bins` is reached.

**Phase 3: Initial WoE/IV Calculation**

Weight of Evidence for each bin \\i\\ is computed with Laplace
smoothing:

\$\$\text{WoE}\_i = \ln\left(\frac{n_i^{+} + \alpha}{n^{+} + k\alpha}
\bigg/ \frac{n_i^{-} + \alpha}{n^{-} + k\alpha}\right)\$\$

where \\\alpha = \text{laplace\\smoothing}\\ and \\k\\ is the current
number of bins. Information Value is:

\$\$\text{IV}\_i = \left(\frac{n_i^{+} + \alpha}{n^{+} + k\alpha} -
\frac{n_i^{-} + \alpha}{n^{-} + k\alpha}\right) \times \text{WoE}\_i\$\$

**Edge case handling**:

- If both distributions approach zero: \\\text{WoE}\_i = 0\\

- If only positive distribution is zero: \\\text{WoE}\_i = -20\\
  (capped)

- If only negative distribution is zero: \\\text{WoE}\_i = +20\\
  (capped)

**Phase 4: Monotonicity Enforcement**

The algorithm first determines the desired monotonicity direction by
majority vote over adjacent bins (as MRBLP does):

\$\$\text{should\\increase} = \begin{cases} \text{TRUE} & \text{if }
\\\\\text{WoE}\_i \> \text{WoE}\_{i-1}\\ \ge \\\\\text{WoE}\_i \<
\text{WoE}\_{i-1}\\ \\ \text{FALSE} & \text{otherwise} \end{cases}\$\$

A vote over all adjacent pairs keeps sampling noise in the two lowest
pre-bins from reversing the direction.

For each bin \\i\\ from 1 to \\k-1\\, violations are detected as:

\$\$\text{violation} = \begin{cases} \text{WoE}\_i \< \text{WoE}\_{i-1}
& \text{if should\\increase} \\ \text{WoE}\_i \> \text{WoE}\_{i-1} &
\text{if } \neg\text{should\\increase} \end{cases}\$\$

When a violation is found at index \\i\\, the algorithm attempts two
merge strategies:

1.  **Merge with previous bin**: Combine bins \\i-1\\ and \\i\\, then
    verify the merged bin's WoE is compatible with neighbors:
    \$\$\text{WoE}\_{i-2} \le \text{WoE}\_{\text{merged}} \le
    \text{WoE}\_{i+1} \quad \text{(if should\\increase)}\$\$

2.  **Merge with next bin**: If strategy 1 fails, merge bins \\i\\ and
    \\i+1\\.

Merging continues iteratively until either:

- All WoE values satisfy monotonicity constraints

- The number of bins reaches `min_bins`

- `max_iterations` is exceeded (`converged = FALSE`)

After each merge, WoE and IV are recalculated for all bins to reflect
updated distributions.

**Phase 5: Bin Count Reduction**

If the number of bins exceeds `max_bins` after monotonicity enforcement,
additional merges are performed. The algorithm identifies the pair of
adjacent bins that minimizes IV loss when merged:

\$\$\text{merge\\idx} = \arg\min\_{i=0}^{k-2} \left( \text{IV}\_i +
\text{IV}\_{i+1} - \text{IV}\_{\text{merged}} \right)\$\$

This greedy approach continues until \\k \le \text{max\\bins}\\.

**Theoretical Foundations**

- **Monotonicity as a Binning Criterion**: Zeng (2014) gives a necessary
  condition for a good binning algorithm in credit scoring, and a
  monotone WoE pattern is easier to explain and defend than one that
  changes direction.

- **Model Validation**: a monotone relationship between a risk driver
  and the default rate is easy to justify when a rating system is
  validated (BCBS, 2005, discusses the validation of internal rating
  systems).

- **Information Preservation**: Enforcing monotonicity reduces model
  flexibility; the IV lost against an unconstrained binning depends on
  the data and can be measured by fitting both.

**Comparison with Related Methods**

|  |  |  |  |
|----|----|----|----|
| **Method** | **Monotonicity** | **Enforcement** | **Use Case** |
| MOB | Enforced (down to min_bins) | During optimization | Regulatory scorecards |
| MBLP | Target | Iterative post-process | General credit models |
| MDLP | Optional | Post-hoc merging | Exploratory analysis |
| LDB | Optional | Post-hoc merging | Research/prototyping |

**Computational Complexity**

- Sorting: \\O(N \log N)\\

- Pre-binning: \\O(N)\\

- Rare bin merging: \\O(k^2 \times I\_{\text{rare}})\\ where
  \\I\_{\text{rare}}\\ is the number of rare bins

- Monotonicity enforcement: \\O(k^2 \times I\_{\text{mono}})\\ where
  \\I\_{\text{mono}}\\ is the number of violations (worst case:
  \\O(k)\\)

- Bin reduction: \\O(k \times (k\_{\text{initial}} -
  \text{max\\bins}))\\

- Total: \\O(N \log N + k^2 \times \text{max\\iterations})\\

For typical credit scoring datasets (\\N \sim 10^5\\, \\k \sim 5\\),
runtime is dominated by sorting. Pathological cases (e.g., perfectly
alternating WoE values) may require \\O(k^2)\\ merges.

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

- Mironchyk, P., & Tchistiakov, V. (2017). "Monotone optimal binning
  algorithm for credit risk modeling". Working paper.
  [doi:10.13140/RG.2.2.31885.44003](https://doi.org/10.13140/RG.2.2.31885.44003)

- Zeng, G. (2014). "A Necessary Condition for a Good Binning Algorithm
  in Credit Scoring". *Applied Mathematical Sciences*, 8(65), 3229-3242.

- Thomas, L. C., Edelman, D. B., & Crook, J. N. (2002). *Credit Scoring
  and Its Applications*. SIAM.

- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and
  Implementing Intelligent Credit Scoring*. Wiley.

- Basel Committee on Banking Supervision (2005). "Studies on the
  Validation of Internal Rating Systems". *Bank for International
  Settlements Working Paper No. 14*.

- Naeem, B., Huda, N., & Aziz, A. (2013). "Developing Scorecards with
  Constrained Logistic Regression". *Proceedings of the International
  Workshop on Data Mining Applications*.

## See also

[`ob_numerical_mblp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mblp.md)
for monotonicity-targeted binning with correlation-based direction
detection,
[`ob_numerical_mdlp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mdlp.md)
for information-theoretic binning without monotonicity constraints.

## Author

Lopes, J. E. (algorithm implementation based on Mironchyk & Tchistiakov,
2017)

## Examples

``` r
# \donttest{
# Simulate non-monotonic credit scoring data
set.seed(42)
n <- 12000

# Create feature with inherent monotonic relationship + noise
feature <- c(
  rnorm(4000, mean = 600, sd = 50), # Low scores (high risk)
  rnorm(5000, mean = 680, sd = 45), # Medium scores
  rnorm(3000, mean = 740, sd = 35) # High scores (low risk)
)

target <- c(
  rbinom(4000, 1, 0.25), # 25% default
  rbinom(5000, 1, 0.10), # 10% default
  rbinom(3000, 1, 0.03) # 3% default
)

# Apply MOB
result <- ob_numerical_mob(
  feature = feature,
  target = target,
  min_bins = 2,
  max_bins = 5,
  bin_cutoff = 0.05,
  max_n_prebins = 20
)

# Verify monotonicity
print(result$woe)
#> [1]  0.76074361  0.43537076 -0.07088068 -0.54044132 -1.06483783
stopifnot(all(diff(result$woe) <= 1e-10)) # Non-increasing WoE

# Inspect binning quality
binning_table <- data.frame(
  Bin = result$bin,
  WoE = round(result$woe, 4),
  IV = round(result$iv, 4),
  Count = result$count,
  EventRate = round(result$event_rate, 4)
)
print(binning_table)
#>                       Bin     WoE     IV Count EventRate
#> 1       (-Inf;589.503086]  0.7607 0.1126  1800    0.2517
#> 2 (589.503086;640.518853]  0.4354 0.0442  2400    0.1954
#> 3 (640.518853;692.217368] -0.0709 0.0012  3000    0.1277
#> 4 (692.217368;731.558694] -0.5404 0.0478  2400    0.0838
#> 5       (731.558694;+Inf] -1.0648 0.1532  2400    0.0512

cat(sprintf("\nTotal IV: %.4f\n", result$total_iv))
#> 
#> Total IV: 0.3591
cat(sprintf(
  "Converged: %s (iterations: %d)\n",
  result$converged, result$iterations
))
#> Converged: TRUE (iterations: 15)

# Visualize monotonic pattern
oldpar <- par(mfrow = c(1, 2))

# WoE monotonicity
plot(result$woe,
  type = "b", col = "darkgreen", pch = 19, lwd = 2,
  xlab = "Bin", ylab = "WoE",
  main = "Monotonic WoE"
)
grid()

# Event rate vs WoE relationship
plot(result$event_rate, result$woe,
  pch = 19, col = "steelblue",
  xlab = "Event Rate", ylab = "WoE",
  main = "WoE vs Event Rate"
)
abline(lm(result$woe ~ result$event_rate), col = "red", lwd = 2)
grid()

par(oldpar)
# }
```
