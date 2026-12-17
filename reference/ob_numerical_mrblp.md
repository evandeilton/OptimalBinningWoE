# Greedy IV Merging with Monotonicity for Numerical Features (named mrblp)

Implements a greedy binning algorithm with monotonicity enforcement and
a **trend chosen by merging in both directions**. *Important Note*:
Despite the "Likelihood Ratio Pre-binning" designation in the name, the
algorithm uses **equal-frequency pre-binning** without likelihood ratio
statistics. The algorithm is functionally a variant of Monotonic Optimal
Binning (MOB) with minor differences in merge strategies.

This method is suitable for credit scoring applications requiring
monotonic WoE patterns, but users should be aware that it does not
employ the statistical rigor implied by "Likelihood Ratio" in the name.

## Usage

``` r
ob_numerical_mrblp(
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
  Must have the same length as `feature`.

- min_bins:

  Minimum number of bins to generate (default: 3). Must be at least 2.
  Acts as a hard constraint during monotonicity enforcement.

- max_bins:

  Maximum number of bins to generate (default: 5). Must be greater than
  or equal to `min_bins`.

- bin_cutoff:

  Minimum fraction of total observations required in each bin (default:
  0.05). Bins with frequency below this threshold are merged. Must be in
  the range (0, 1).

- max_n_prebins:

  Maximum number of pre-bins before optimization (default: 20). Must be
  at least equal to `min_bins`.

- convergence_threshold:

  Convergence threshold (default: 1e-6). Must be positive; accepted for
  compatibility and not used. Merging stops when the WoE is monotonic,
  `min_bins` is reached or `max_iterations` is exhausted.

- max_iterations:

  Maximum number of iterations for bin merging and monotonicity
  enforcement (default: 1000). Prevents infinite loops.

- laplace_smoothing:

  Laplace smoothing parameter for WoE calculation (default: 0.5). Must
  be non-negative.

## Value

A list containing:

- id:

  Integer vector of bin identifiers (1-based indexing).

- bin:

  Character vector of right-closed bin intervals `"(lower;upper]"`.

- woe:

  Numeric vector of Weight of Evidence values. Monotonic unless
  `min_bins` or `max_iterations` stops the merging first.

- iv:

  Numeric vector of Information Value contributions per bin.

- count:

  Integer vector of total observations per bin.

- count_pos:

  Integer vector of positive class counts per bin.

- count_neg:

  Integer vector of negative class counts per bin.

- event_rate:

  Numeric vector of event rates per bin.

- cutpoints:

  Numeric vector of bin boundaries (excluding -Inf and +Inf).

- total_iv:

  Total Information Value (sum of bin IVs).

- converged:

  Logical flag; `FALSE` only when `max_iterations` was exhausted while
  merges were still pending.

- iterations:

  Integer count of iterations performed.

## Details

**Algorithm Overview**

The MRBLP algorithm executes in five phases:

**Phase 1: Equal-Frequency Pre-binning**

Initial bins are created by dividing sorted data into approximately
equal-sized groups:

\$\$n\_{\text{bin}} = \max\left(1, \left\lfloor
\frac{N}{\text{max\\n\\prebins}} \right\rfloor\right)\$\$

**Note**: Despite "Likelihood Ratio Pre-binning" in the name, no
likelihood ratio statistics are computed. A true likelihood ratio
approach would compute:

\$\$\text{LR}(c) = \prod\_{x \le c} \frac{P(x\|y=1)}{P(x\|y=0)} \times
\prod\_{x \> c} \frac{P(x\|y=1)}{P(x\|y=0)}\$\$

and select cutpoints \\c\\ that maximize \\\|\log \text{LR}(c)\|\\. This
is **not implemented** in the current version.

**Phase 2: Rare Bin Merging**

Bins with total count below `bin_cutoff` \\\times N\\ are merged. The
merge direction (left or right) is chosen to minimize IV loss:

\$\$\text{direction} = \arg\min\_{d \in \\\text{left}, \text{right}\\}
\left( \text{IV}\_i + \text{IV}\_{i+d} - \text{IV}\_{\text{merged}}
\right)\$\$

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

Weight of Evidence for bin \\i\\:

\$\$\text{WoE}\_i = \ln\left(\frac{n_i^{+} + \alpha}{n^{+} + k\alpha}
\bigg/ \frac{n_i^{-} + \alpha}{n^{-} + k\alpha}\right)\$\$

where \\\alpha = \text{laplace\\smoothing}\\ and \\k\\ is the number of
bins.

**Phase 4: Monotonicity Enforcement**

The bins are merged twice from the same starting point, once toward an
increasing and once toward a decreasing WoE, and the better result is
kept: the one whose WoE reached its own direction; otherwise one that is
monotone the other way; at equal rank, the one with the larger total IV.
The direction of the majority of the WoE increments goes first and wins
ties. A vote alone is easily misled by noise, because many small
increments can outnumber one large change.

MOB and OSLP choose between the two results in the same way. **MBLP**
uses the Pearson correlation between bin indices and WoE instead.

Violations are detected as: \$\$\text{violation} = \begin{cases}
\text{WoE}\_i \< \text{WoE}\_{i-1} & \text{if increasing} \\
\text{WoE}\_i \> \text{WoE}\_{i-1} & \text{if decreasing}
\end{cases}\$\$

The bins \\i-1\\ and \\i\\ of the first violation are merged. If the
merged bin violates the order with the bin before it, those two are
merged next, so only bins that break the order are pooled.

Merging stops when the WoE is monotonic or `min_bins` is reached.

**Phase 5: Bin Count Reduction**

If the number of bins exceeds `max_bins`, the algorithm merges the
adjacent pair whose fusion keeps the **largest total IV**:

\$\$\text{merge\\idx} = \arg\max\_{i=0}^{k-2}
\text{IV}\_{\text{total}}\left(\text{bins after merging } i,
i+1\right)\$\$

where the total is computed exactly as reported (`laplace_smoothing` per
bin, all \\k-1\\ bins renormalized), i.e. a greedy step on the reported
objective. The pair is not chosen by the smallest \\\|\text{IV}\_i -
\text{IV}\_{i+1}\|\\, which is 0 for two bins with opposite WoE and
equal IV, the most distinct pair. The same IV change chooses the
neighbor of a rare bin in Phase 2.

**Theoretical Foundations**

- **Monotonicity Enforcement**: Based on Zeng (2014), ensuring stability
  under data distribution shifts.

- **Likelihood Ratio (Theoretical)**: Neyman-Pearson lemma establishes
  likelihood ratio as the optimal test statistic for hypothesis testing.
  For binning, cutpoints maximizing LR would theoretically yield optimal
  class separation. **However, this is not implemented**.

- **Practical Equivalence**: The algorithm is functionally equivalent to
  MOB with minor differences in how rare and pure bins are merged.

**Comparison with Related Methods**

|            |                 |                         |                     |
|------------|-----------------|-------------------------|---------------------|
| **Method** | **Pre-binning** | **Direction Detection** | **Merge Criterion** |
| MRBLP      | Equal-frequency | Both tried              | Min IV loss         |
| MOB        | Equal-frequency | Both tried              | Min IV loss         |
| MBLP       | Quantile-based  | Pearson correlation     | Min IV loss         |
| MDLP       | Equal-frequency | N/A (optional)          | MDL cost            |

**Computational Complexity**

Identical to MOB: \\O(N \log N + k^2 \times \text{max\\iterations})\\

**When to Use MRBLP vs Alternatives**

- **Use MRBLP**: If bins without events or without non-events should
  stay apart only when the data support them.

- **Use MOB**: For the base algorithm without that rule.

- **Use MBLP**: For a direction taken from the correlation.

- **Use MDLP**: For merging by an MDL cost without mandatory
  monotonicity.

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

- Neyman, J., & Pearson, E. S. (1933). "On the Problem of the Most
  Efficient Tests of Statistical Hypotheses". *Philosophical
  Transactions of the Royal Society A*, 231(694-706), 289-337.
  \[Theoretical foundation for likelihood ratio, not implemented in
  code\]

- Mironchyk, P., & Tchistiakov, V. (2017). "Monotone optimal binning
  algorithm for credit risk modeling". Working paper.
  [doi:10.13140/RG.2.2.31885.44003](https://doi.org/10.13140/RG.2.2.31885.44003)

- Zeng, G. (2014). "A Necessary Condition for a Good Binning Algorithm
  in Credit Scoring". *Applied Mathematical Sciences*, 8(65), 3229-3242.

- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and
  Implementing Intelligent Credit Scoring*. Wiley.

- Anderson, R. (2007). *The Credit Scoring Toolkit: Theory and Practice
  for Retail Credit Risk Management and Decision Automation*. Oxford
  University Press.

- Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied
  Logistic Regression* (3rd ed.). Wiley.

- Clopper, C. J., & Pearson, E. S. (1934). "The use of confidence or
  fiducial limits illustrated in the case of the binomial".
  *Biometrika*, 26(4), 404-413. \[Exact binomial test behind the
  pure-bin rule\]

- Hanley, J. A., & Lippman-Hand, A. (1983). "If nothing goes wrong, is
  everything all right? Interpreting zero numerators". *JAMA*, 249(13),
  1743-1745.

## See also

[`ob_numerical_mob`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mob.md)
for the base monotonic binning algorithm,
[`ob_numerical_mblp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mblp.md)
for correlation-based direction detection,
[`ob_numerical_mdlp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mdlp.md)
for information-theoretic binning.

## Author

Lopes, J. E.

## Examples

``` r
# \donttest{
# Simulate credit scoring data
set.seed(2024)
n <- 10000
feature <- c(
  rnorm(4000, mean = 620, sd = 50),
  rnorm(4000, mean = 690, sd = 45),
  rnorm(2000, mean = 740, sd = 35)
)
target <- c(
  rbinom(4000, 1, 0.20),
  rbinom(4000, 1, 0.10),
  rbinom(2000, 1, 0.04)
)

# Apply MRBLP
result <- ob_numerical_mrblp(
  feature = feature,
  target = target,
  min_bins = 3,
  max_bins = 5
)

# Compare with MOB (should be very similar)
result_mob <- ob_numerical_mob(
  feature = feature,
  target = target,
  min_bins = 3,
  max_bins = 5
)

# Compare results
data.frame(
  Method = c("MRBLP", "MOB"),
  N_Bins = c(length(result$woe), length(result_mob$woe)),
  Total_IV = c(result$total_iv, result_mob$total_iv),
  Iterations = c(result$iterations, result_mob$iterations)
)
#>   Method N_Bins  Total_IV Iterations
#> 1  MRBLP      5 0.1744501         16
#> 2    MOB      5 0.1744501         15
# }
```
