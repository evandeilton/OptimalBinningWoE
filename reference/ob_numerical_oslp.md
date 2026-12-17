# Greedy IV Merging for Numerical Variables (named oslp)

Implements a greedy binning algorithm with quantile-based pre-binning
and monotonicity enforcement. **Important Note**: Despite "Optimal
Supervised Learning Partitioning" and "LP" in the name, the algorithm
uses **greedy heuristics** without formal Linear Programming or convex
optimization. The method is functionally equivalent to
[`ob_numerical_mrblp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mrblp.md)
with minor differences in pre-binning strategy and bin reduction
criteria.

For an exact search over contiguous partitions of numerical pre-bins,
see
[`ob_numerical_orbe`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_orbe.md).

## Usage

``` r
ob_numerical_oslp(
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

  Integer or numeric vector of binary target values (must contain only 0
  and 1). Must have the same length as `feature`. Unlike other binning
  methods, OSLP internally uses `double` for target, allowing implicit
  conversion from integer.

- min_bins:

  Minimum number of bins (default: 3). Must be at least 2.

- max_bins:

  Maximum number of bins (default: 5). Must be greater than or equal to
  `min_bins`.

- bin_cutoff:

  Minimum fraction of total observations per bin (default: 0.05). Must
  be in (0, 1).

- max_n_prebins:

  Maximum number of pre-bins (default: 20). Must be at least equal to
  `min_bins`.

- convergence_threshold:

  Convergence threshold (default: 1e-6). Must be positive; accepted for
  compatibility and not used. Monotonicity enforcement merges violations
  until none is left (or `min_bins` / `max_iterations` is reached).

- max_iterations:

  Maximum iterations (default: 1000).

- laplace_smoothing:

  Laplace smoothing parameter (default: 0.5). Must be non-negative.

## Value

A list containing:

- id:

  Integer bin identifiers (1-based).

- bin:

  Character right-closed bin intervals `"(lower;upper]"`.

- woe:

  Numeric WoE values (monotonic unless `min_bins` or `max_iterations`
  stops the merging first).

- iv:

  Numeric IV contributions per bin.

- count:

  Integer total observations per bin.

- count_pos:

  Integer positive class counts.

- count_neg:

  Integer negative class counts.

- event_rate:

  Numeric event rates.

- cutpoints:

  Numeric bin boundaries (excluding ±Inf).

- total_iv:

  Total Information Value.

- converged:

  Logical flag; `FALSE` only when `max_iterations` was exhausted while
  merges were still pending.

- iterations:

  Integer iteration count.

## Details

**Algorithm Overview**

OSLP executes in five phases:

**Phase 1: Quantile-Based Pre-binning**

Unlike equal-frequency methods that ensure balanced bin sizes, OSLP
places cutpoints at quantiles of **unique feature values**:

\$\$\text{edge}\_i = \text{unique\\vals}\left\[\left\lfloor p_i \times
(n\_{\text{unique}} - 1) \right\rfloor\right\]\$\$

where \\p_i = i / \text{max\\n\\prebins}\\.

**Critique**: If unique values are clustered (e.g., many observations at
specific values), bins may have vastly different sizes, violating the
equal-frequency principle that ensures statistical stability.

**Phase 2: Rare Bin Merging**

Bins with \\n_i / N \< \text{bin\\cutoff}\\ are merged. The merge
direction minimizes IV loss:

\$\$\Delta \text{IV} = \text{IV}\_i + \text{IV}\_{i+d} -
\text{IV}\_{\text{merged}}\$\$

where \\d \in \\-1, +1\\\\ (left or right neighbor).

**Phase 2b: Evidence for Pure Bins**

A bin with no events (or no non-events) has a large smoothed IV, so the
IV criterion alone would never merge it. Two rules apply after Phase 2,
always respecting `min_bins`:

1.  adjacent pure bins of the same class are merged (the binomial
    likelihood is unchanged, \\G^2 = 0\\);

2.  a pure bin with \\n\\ rows stays alone only if the exact binomial
    test of zero occurrences under the overall event rate \\r_0\\
    rejects chance, \$\$P_0 = (1 - r_0)^{n} \le 0.01\$\$ (\\r_0^{n}\\
    for a bin without non-events), roughly \\n r_0 \ge 4.6\\. Otherwise
    the least supported pure bin is merged with the neighbor whose merge
    keeps the largest total IV, and the test is repeated.

With rare events (a handful of training events) this keeps blocks that
are empty of events only by chance from staying as separate bins; a
perfect separator (\\n r_0\\ large) is unaffected.

**Phase 3: Initial WoE/IV Calculation**

Standard WoE with Laplace smoothing:

\$\$\text{WoE}\_i = \ln\left(\frac{n_i^{+} + \alpha}{n^{+} + k\alpha}
\bigg/ \frac{n_i^{-} + \alpha}{n^{-} + k\alpha}\right)\$\$

**Phase 4: Monotonicity Enforcement**

The bins are merged twice from the same starting point, once toward an
increasing and once toward a decreasing WoE, and the better result is
kept: the one whose WoE reached its own direction; otherwise one that is
monotone the other way; at equal rank, the one with the larger total IV.
The direction of the majority of the WoE increments goes first and wins
ties. A vote alone is easily misled by noise, because many small
increments can outnumber one large change.

The bins \\i-1\\ and \\i\\ of the first violation are merged. If the
merged bin violates the order with the bin before it, those two are
merged next, so only bins that break the order are pooled.

MRBLP uses the same rules.

**Phase 5: Bin Count Reduction**

If \\k \> \text{max\\bins}\\, merge the adjacent pair whose fusion keeps
the **largest total IV**:

\$\$\text{merge\\idx} = \arg\max\_{i=0}^{k-2}
\text{IV}\_{\text{total}}\left(\text{bins after merging } i,
i+1\right)\$\$

where the total is computed exactly as reported (`laplace_smoothing` per
bin, all \\k-1\\ bins renormalized), i.e. a greedy step on the reported
objective. The pair is not chosen by the smallest *sum* \\\text{IV}\_i +
\text{IV}\_{i+1}\\, which never merges two neighbors with the same
extreme WoE. The same IV change chooses the neighbor of a rare bin in
Phase 2.

**Theoretical Foundations**

Despite the name "Optimal Supervised Learning Partitioning", the
algorithm lacks:

- **Global optimality guarantees**: Greedy merging is myopic

- **Formal loss function**: No explicit objective being minimized

- **LP formulation**: No constraint matrix, simplex solver, or dual
  variables

A true optimal partitioning approach would formulate the problem as:

\$\$\min\_{\mathbf{z}, \mathbf{b}} \left\\ -\sum\_{i=1}^{k}
\text{IV}\_i(\mathbf{b}) + \lambda k \right\\\$\$

subject to: \$\$\sum\_{j=1}^{k} z\_{ij} = 1 \quad \forall i \in \\1,
\ldots, N\\\$\$ \$\$\text{WoE}\_j \le \text{WoE}\_{j+1} \quad \forall
j\$\$ \$\$z\_{ij} \in \\0, 1\\, \quad b_j \in \mathbb{R}\$\$

where \\z\_{ij}\\ indicates observation \\i\\ assigned to bin \\j\\, and
\\\lambda\\ is a complexity penalty. This requires MILP solvers (CPLEX,
Gurobi) and is intractable for \\N \> 10^4\\.

**Comparison with Related Methods**

|  |  |  |  |  |
|----|----|----|----|----|
| **Method** | **Pre-binning** | **Direction** | **Merge (max_bins)** | **Target Type** |
| OSLP | Quantile (unique vals) | Both tried | Min IV loss | double |
| MRBLP | Equal-frequency | Both tried | Min IV loss | int |
| MOB | Equal-frequency | Both tried | Min IV loss | int |
| MBLP | Quantile (data) | Correlation | Min IV loss | int |

**When to Use OSLP**

- **OSLP**: greedy merging of quantile pre-bins (monotone WoE with both
  directions tried, merges that keep the largest total IV), with results
  close to MRBLP. Not recommended when a globally optimal partition is
  required (each merge is chosen myopically) or when a
  linear-programming solution is expected from the name: no LP is
  solved.

- **Use MBLP**: For a direction taken from the correlation.

- **Use MDLP**: For information-theoretic stopping criteria.

- **Use ORBE**: For an exact search over contiguous partitions of the
  pre-bins
  ([`ob_numerical_orbe`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_orbe.md)).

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

- Fayyad, U. M., & Irani, K. B. (1993). "Multi-Interval Discretization
  of Continuous-Valued Attributes". *IJCAI*, pp. 1022-1027.

- Good, I. J. (1952). "Rational Decisions". *Journal of the Royal
  Statistical Society B*, 14(1), 107-114.

- Siddiqi, N. (2006). *Credit Risk Scorecards*. Wiley.

- Clopper, C. J., & Pearson, E. S. (1934). "The use of confidence or
  fiducial limits illustrated in the case of the binomial".
  *Biometrika*, 26(4), 404-413. \[Exact binomial test behind the
  pure-bin rule\]

- Hanley, J. A., & Lippman-Hand, A. (1983). "If nothing goes wrong, is
  everything all right? Interpreting zero numerators". *JAMA*, 249(13),
  1743-1745.

## See also

[`ob_numerical_mrblp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mrblp.md)
for nearly identical algorithm with better pre-binning,
[`ob_numerical_mblp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mblp.md)
for correlation-based direction detection,
[`ob_numerical_mdlp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mdlp.md)
for merging by an MDL cost.

## Author

Lopes, J. E.

## Examples

``` r
# \donttest{
set.seed(123)
n <- 5000
feature <- c(
  rnorm(2000, 600, 50),
  rnorm(2000, 680, 40),
  rnorm(1000, 740, 30)
)
target <- c(
  rbinom(2000, 1, 0.25),
  rbinom(2000, 1, 0.10),
  rbinom(1000, 1, 0.03)
)

result <- ob_numerical_oslp(
  feature = feature,
  target = target,
  min_bins = 3,
  max_bins = 5
)

print(result$woe)
#> [1]  0.91838635  0.54328305  0.07707107 -0.49113613 -1.36667625
print(result$total_iv)
#> [1] 0.406261

# Compare with MRBLP (should be nearly identical)
result_mrblp <- ob_numerical_mrblp(
  feature = feature,
  target = target,
  min_bins = 3,
  max_bins = 5
)

data.frame(
  Method = c("OSLP", "MRBLP"),
  Total_IV = c(result$total_iv, result_mrblp$total_iv),
  N_Bins = c(length(result$woe), length(result_mrblp$woe))
)
#>   Method Total_IV N_Bins
#> 1   OSLP 0.406261      5
#> 2  MRBLP 0.406261      5
# }
```
