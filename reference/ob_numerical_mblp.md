# Greedy IV Merging with Monotonicity for Numerical Features (named mblp)

Implements a greedy optimization algorithm for supervised discretization
of numerical features with \*\*enforced monotonicity\*\* in Weight of
Evidence (WoE). Monotonicity is not guaranteed: the merges stop at
`min_bins`, and the `monotonic` field (with a warning) reports when it
was not reached. Despite the "Linear Programming" designation, this
method employs an iterative heuristic based on quantile pre-binning,
Information Value (IV) optimization, and monotonicity enforcement
through adaptive bin merging.

**Important Note**: This algorithm does not use formal Linear
Programming solvers (e.g., simplex method). The name reflects the
conceptual formulation of binning as a constrained optimization problem,
but the implementation uses a deterministic greedy heuristic for
computational efficiency.

## Usage

``` r
ob_numerical_mblp(
  feature,
  target,
  min_bins = 3,
  max_bins = 5,
  bin_cutoff = 0.05,
  max_n_prebins = 20,
  force_monotonic_direction = 0,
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
  Must have the same length as `feature`. Missing values are not
  permitted (an error is raised).

- min_bins:

  Minimum number of bins to generate (default: 3). Must be at least 2.

- max_bins:

  Maximum number of bins to generate (default: 5). Must be greater than
  or equal to `min_bins`.

- bin_cutoff:

  Minimum fraction of total observations in each bin (default: 0.05).
  Bins with frequency below this threshold are merged with adjacent
  bins. Must be in the range (0, 1).

- max_n_prebins:

  Maximum number of pre-bins before optimization (default: 20). Controls
  granularity of initial quantile-based discretization.

- force_monotonic_direction:

  Integer flag to force a specific monotonicity direction (default: 0).
  Valid values:

  - `0`: Automatically determine direction via correlation between bin
    indices and WoE values.

  - `1`: Force increasing monotonicity (WoE increases with feature
    value).

  - `-1`: Force decreasing monotonicity (WoE decreases with feature
    value).

- convergence_threshold:

  Convergence threshold for iterative optimization (default: 1e-6).
  Validated but not used as a stopping rule: stopping on a small change
  in total IV would end the loop before monotonicity is enforced. The
  loop stops when WoE is monotone or when no merge is possible without
  going below `min_bins`.

- max_iterations:

  Maximum number of iterations for the optimization loop (default:
  1000). Prevents infinite loops in pathological cases.

## Value

A list containing:

- id:

  Integer vector of bin identifiers (1-based indexing).

- bin:

  Character vector of bin intervals in the format `"(lower;upper]"`.

- woe:

  Numeric vector of Weight of Evidence values for each bin.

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
  and +Inf).

- converged:

  Logical flag indicating whether the algorithm converged within
  `max_iterations`.

- monotonic:

  Logical. TRUE when the final WoE of the regular bins is monotone (in
  the reported direction when one is fixed), checked on the reported WoE
  and on the reference WoE `log((count_pos + 0.5) / (count_neg + 0.5))`.
  When monotonicity was requested and this is FALSE (the merges stop at
  `min_bins`), a warning is raised.

- iterations:

  Integer count of iterations performed during optimization.

- total_iv:

  Numeric scalar representing the total Information Value (sum of all
  bin IVs).

- monotonicity:

  Character string indicating monotonicity status: `"increasing"`,
  `"decreasing"`, or `"none"`.

## Details

**Algorithm Overview**

The Monotonic Binning via Linear Programming (MBLP) algorithm operates
in four sequential phases designed to balance predictive power (IV
maximization) and interpretability (monotonic WoE):

**Phase 1: Quantile-Based Pre-binning**

Initial bin boundaries are determined using empirical quantiles of the
feature distribution. For \\k\\ pre-bins, cutpoints are computed as:

\$\$q_i = x\_{(\lceil p_i \times (N - 1) \rceil)}, \quad p_i =
\frac{i}{k}, \quad i = 1, 2, \ldots, k-1\$\$

where \\x\_{(j)}\\ denotes the \\j\\-th smallest *distinct* value and
\\N\\ the number of distinct values. This approach ensures
equal-frequency bins under the assumption of continuous data, though
ties may cause deviations in practice. When \\k\\ is at least the number
of distinct values, every distinct value gets its own pre-bin. The first
and last boundaries are set to \\-\infty\\ and \\+\infty\\,
respectively.

**Phase 2: Frequency-Based Bin Merging**

Bins with total count below `bin_cutoff` \\\times N\\ are iteratively
merged with adjacent bins to ensure statistical reliability. The merge
strategy selects the neighbor with the smallest count (greedy
heuristic), continuing until all bins meet the frequency threshold or
`min_bins` is reached.

**Phase 3: Monotonicity Direction Determination**

If `force_monotonic_direction = 0`, the algorithm computes the Pearson
correlation between bin indices and WoE values:

\$\$\rho = \frac{\sum\_{i=1}^{k} (i - \bar{i})(\text{WoE}\_i -
\overline{\text{WoE}})}{\sqrt{\sum\_{i=1}^{k} (i - \bar{i})^2
\sum\_{i=1}^{k} (\text{WoE}\_i - \overline{\text{WoE}})^2}}\$\$

The monotonicity direction is set as: \$\$\text{direction} =
\begin{cases} 1 & \text{if } \rho \ge 0 \text{ (increasing)} \\ -1 &
\text{if } \rho \< 0 \text{ (decreasing)} \end{cases}\$\$

If `force_monotonic_direction` is explicitly set to 1 or -1, that value
overrides the correlation-based determination.

**Phase 4: Iterative Optimization Loop**

The core optimization alternates between two enforcement steps until
convergence:

1.  **Cardinality Constraint**: If the number of bins \\k\\ exceeds
    `max_bins`, the algorithm identifies the pair of adjacent bins \\(i,
    i+1)\\ that minimizes the IV loss when merged: \$\$\Delta
    \text{IV}\_{i,i+1} = \text{IV}\_i + \text{IV}\_{i+1} -
    \text{IV}\_{\text{merged}}\$\$ where \\\text{IV}\_{\text{merged}}\\
    is recalculated using combined counts and WoE/IV of all bins are
    refreshed after every merge. Merges that preserve monotonicity
    (checked via WoE comparison with neighboring bins) are preferred;
    when none does, the cheapest merge is taken, so `max_bins` is always
    met.

2.  **Monotonicity Enforcement**: For each pair of consecutive bins,
    violations are detected as:

    - **Increasing**: \\\text{WoE}\_i \< \text{WoE}\_{i-1} - \epsilon\\

    - **Decreasing**: \\\text{WoE}\_i \> \text{WoE}\_{i-1} + \epsilon\\

    where \\\epsilon = 10^{-10}\\ (numerical tolerance). Violating bins
    are immediately merged.

3.  **Termination**: The loop terminates when the WoE sequence is
    monotone in the chosen direction, or when a violation remains but
    `min_bins` has been reached (no further merge is allowed). Both are
    reported as `converged = TRUE`; `converged = FALSE` (with a warning)
    means `max_iterations` was exhausted first.

**Weight of Evidence Computation**

WoE for bin \\i\\ uses Laplace smoothing (\\\alpha = 0.5\\) to handle
zero counts:

\$\$\text{WoE}\_i =
\ln\left(\frac{\text{DistGood}\_i}{\text{DistBad}\_i}\right)\$\$

where: \$\$\text{DistGood}\_i = \frac{n_i^{+} + \alpha}{n^{+} +
k\alpha}, \quad \text{DistBad}\_i = \frac{n_i^{-} + \alpha}{n^{-} +
k\alpha}\$\$

and \\k\\ is the current number of bins. The Information Value
contribution is:

\$\$\text{IV}\_i = (\text{DistGood}\_i - \text{DistBad}\_i) \times
\text{WoE}\_i\$\$

**Theoretical Foundations**

- **Monotonicity Requirement**: Zeng (2014) gives a necessary condition
  for a good binning algorithm in credit scoring. Non-monotonic patterns
  often indicate overfitting to noise.

- **Greedy Optimization**: Unlike an exact mixed-integer formulation
  solved by a MILP solver, greedy merging provides no optimality
  guarantee; it costs O(k²) per iteration.

- **Quantile Binning**: Ensures initial bins have approximately equal
  sample sizes, reducing variance in WoE estimates (especially critical
  for minority classes).

**Comparison with True Linear Programming**

Formal LP formulations for binning (Belotti et al., 2016) express the
problem as:

\$\$\max\_{\mathbf{z}, \mathbf{b}} \sum\_{i=1}^{k}
\text{IV}\_i(\mathbf{b})\$\$

subject to: \$\$\text{WoE}\_i \le \text{WoE}\_{i+1} \quad \forall i
\quad \text{(monotonicity)}\$\$ \$\$\sum\_{j=1}^{N} z\_{ij} = 1 \quad
\forall j \quad \text{(assignment)}\$\$ \$\$z\_{ij} \in \\0, 1\\, \quad
b_i \in \mathbb{R}\$\$

where \\z\_{ij}\\ indicates if observation \\j\\ is in bin \\i\\, and
\\b_i\\ are bin boundaries. Such formulations require MILP solvers
(CPLEX, Gurobi) and scale poorly beyond \\N \> 10^4\\. MBLP sacrifices
global optimality for **scalability** and **determinism**.

**Computational Complexity**

- Initial sorting: \\O(N \log N)\\

- Quantile computation: \\O(k)\\

- Per-iteration operations: \\O(k^2)\\ (pairwise comparisons for
  merging)

- Total: \\O(N \log N + k^2 \times \text{max\\iterations})\\

For typical credit scoring datasets (\\N \sim 10^5\\, \\k \sim 5\\),
runtime is dominated by sorting. Pathological cases (highly
non-monotonic data) may require many iterations to enforce monotonicity.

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

- Zeng, G. (2014). "A Necessary Condition for a Good Binning Algorithm
  in Credit Scoring". *Applied Mathematical Sciences*, 8(65), 3229-3242.

- Mironchyk, P., & Tchistiakov, V. (2017). "Monotone optimal binning
  algorithm for credit risk modeling". Working paper.
  [doi:10.13140/RG.2.2.31885.44003](https://doi.org/10.13140/RG.2.2.31885.44003)

- Belotti, P., Bonami, P., Fischetti, M., Lodi, A., Monaci, M.,
  Nogales-Gómez, A., & Salvagnin, D. (2016). "On handling indicator
  constraints in mixed integer programming". *Computational Optimization
  and Applications*, 65(3), 545-566.

- Thomas, L. C., Edelman, D. B., & Crook, J. N. (2002). *Credit Scoring
  and Its Applications*. SIAM.

- Louzada, F., Ara, A., & Fernandes, G. B. (2016). "Classification
  methods applied to credit scoring: Systematic review and overall
  comparison". *Surveys in Operations Research and Management Science*,
  21(2), 117-134.

- Naeem, B., Huda, N., & Aziz, A. (2013). "Developing Scorecards with
  Constrained Logistic Regression". *Proceedings of the International
  Workshop on Data Mining Applications*.

## See also

[`ob_numerical_ldb`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_ldb.md)
for density-based binning,
[`ob_numerical_mdlp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mdlp.md)
for entropy-based discretization with MDLP criterion.

## Author

Lopes, J. E. (implemented algorithm based on Mironchyk & Tchistiakov,
2017)

## Examples

``` r
# \donttest{
# Simulate non-monotonic credit scoring data
set.seed(123)
n <- 8000
feature <- c(
  rnorm(2000, mean = 550, sd = 60), # High-risk segment (low scores)
  rnorm(3000, mean = 680, sd = 50), # Medium-risk segment
  rnorm(2000, mean = 720, sd = 40), # Low-risk segment
  rnorm(1000, mean = 620, sd = 55) # Mixed segment (creates non-monotonicity)
)
target <- c(
  rbinom(2000, 1, 0.25), # 25% default rate
  rbinom(3000, 1, 0.10), # 10% default rate
  rbinom(2000, 1, 0.03), # 3% default rate
  rbinom(1000, 1, 0.15) # 15% default rate (violates monotonicity)
)

# Apply MBLP with automatic monotonicity detection
result_auto <- ob_numerical_mblp(
  feature = feature,
  target = target,
  min_bins = 3,
  max_bins = 5,
  bin_cutoff = 0.05,
  max_n_prebins = 20,
  force_monotonic_direction = 0 # Auto-detect
)

print(result_auto$monotonicity) # Check detected direction
#> [1] "decreasing"
print(result_auto$total_iv) # Should be > 0.1 for predictive features
#> [1] 0.4106877

# Force decreasing monotonicity (higher score = lower WoE = lower risk)
result_forced <- ob_numerical_mblp(
  feature = feature,
  target = target,
  min_bins = 4,
  max_bins = 6,
  force_monotonic_direction = -1 # Force decreasing
)

# Verify monotonicity enforcement
stopifnot(all(diff(result_forced$woe) <= 1e-9)) # Should be non-increasing

# Compare convergence
cat(sprintf(
  "Auto mode: %d iterations, IV = %.4f\n",
  result_auto$iterations, result_auto$total_iv
))
#> Auto mode: 1 iterations, IV = 0.4107
cat(sprintf(
  "Forced mode: %d iterations, IV = %.4f\n",
  result_forced$iterations, result_forced$total_iv
))
#> Forced mode: 1 iterations, IV = 0.4128

# Visualize binning quality
oldpar <- par(mfrow = c(1, 2))
plot(result_auto$woe,
  type = "b", col = "blue", pch = 19,
  xlab = "Bin", ylab = "WoE", main = "Auto-Detected Monotonicity"
)
plot(result_forced$woe,
  type = "b", col = "red", pch = 19,
  xlab = "Bin", ylab = "WoE", main = "Forced Decreasing"
)

par(oldpar)
# }
```
