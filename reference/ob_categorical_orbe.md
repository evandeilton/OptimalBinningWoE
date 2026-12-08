# Optimal Binning for Categorical Variables using Order-Restricted Bayesian Evidence

Groups the categories of a feature by a Bayesian score of a constant
event rate per group, searched by dynamic programming over groupings
contiguous in the order of the observed event rates. Reports
posterior-mean WoE with credible intervals.

## Usage

``` r
ob_categorical_orbe(
  feature,
  target,
  min_bins = 2,
  max_bins = 10,
  bin_cutoff = 0.05,
  max_n_prebins = 200,
  bin_separator = "%;%",
  prior_strength = 1,
  credible_level = 0.95,
  bin_penalty = 0,
  criterion = "evidence",
  se_rule = 1,
  partition_prior = "bins"
)
```

## Arguments

- feature:

  A character vector or factor representing the categorical predictor
  variable. Missing values (`NA` and the level `"NA"`) get a bin of
  their own (see "Missing values").

- target:

  A binary vector (0/1 or logical) with the same length as `feature`.
  Missing values are an error.

- min_bins:

  Minimum number of bins (default: 2). It is honored whenever a grouping
  with that many bins satisfies `bin_cutoff`; otherwise the largest
  feasible number of bins is returned. With `min_bins = 1` a single bin
  is returned when the score does not support any split.

- max_bins:

  Maximum number of bins (default: 10). The number of bins is selected
  by the score between `min_bins` and `max_bins`.

- bin_cutoff:

  Minimum fraction of the rows in a bin, in \\\[0, 1)\\ (default: 0.05).
  It is a constraint of the optimization. With `bin_cutoff = 0` rare
  categories are merged only by the score.

- max_n_prebins:

  Maximum number of atoms, the candidate units the bins are built from
  (default: 200). A feature with at most this many categories is
  searched over every boundary between categories in the order of their
  observed event rates. Above it, categories adjacent in that order are
  grouped into atoms of about equal frequency. Values above 1000 are
  treated as 1000, and the limit is lowered further when `max_bins` is
  large, to bound memory.

- bin_separator:

  String placed between the categories of a merged bin in its label
  (default: `"%;%"`). A warning is issued when it occurs inside a
  category name.

- prior_strength:

  Strength of the Beta prior of the group event rates, in pseudo-events
  of the minority class (default: 1): \\\min(a, b)\\ equals
  `prior_strength`, with mean \\\pi_0\\. Its prior standard deviation on
  the WoE scale is between 1.28 and 1.81 for the default, whatever
  \\\pi_0\\. Larger values shrink rare categories more strongly toward
  the overall event rate.

- credible_level:

  Probability content of the WoE credible intervals, in \\(0, 1)\\
  (default: 0.95).

- bin_penalty:

  Additional cost of each bin beyond the first, in units of the log
  score, at most 1e6 (default: 0). Positive values give fewer bins.

- criterion:

  Score of a grouping: `"evidence"` (default), its log marginal
  likelihood plus the log prior of the grouping (see `partition_prior`),
  or `"predictive"`, the leave-one-out log predictive probability of the
  rows. The evidence returns a single group for a feature unrelated to
  the target with high probability. The predictive score behaves like
  AIC: it favors out-of-sample accuracy and keeps more groups. With the
  evidence, `bin_cutoff = 0`, `min_bins = 1` and at most `max_n_prebins`
  categories, its best grouping is found over all groupings of the
  categories (see Details).

- se_rule:

  Tolerance of the selection of the number of bins under
  `criterion = "predictive"`, in standard errors, in \\\[0, 10^6\]\\
  (default: 1). Among the groupings whose score is within `se_rule`
  standard errors of the best score, the one with the fewest bins is
  returned (the one-standard-error rule); `se_rule = 0` returns the best
  score. Ignored by the evidence. See Details.

- partition_prior:

  Prior over the groupings, used with `criterion = "evidence"`: `"bins"`
  (default) gives a grouping into \\k\\ groups a prior weight inversely
  proportional to the number of groupings of the categories into at most
  \\k\\ groups; `"uniform"` makes every grouping equally likely, which
  favors more groups. See Details.

## Value

A list with one element per bin in the vectors below, in increasing
order of WoE:

- id:

  Bin identifiers (1-based).

- bin:

  Bin labels: the categories joined by `bin_separator`.

- woe:

  Posterior-mean Weight of Evidence.

- iv:

  Information Value contribution, \\(p_i - q_i) \\ \mathrm{WoE}\_i\\,
  with \\p_i\\ and \\q_i\\ the observed shares of events and non-events.

- count, count_pos, count_neg:

  Rows, events and non-events.

- event_rate:

  Observed event rate.

- woe_se:

  Posterior standard deviation of the WoE.

- woe_lower, woe_upper:

  Limits of the equal-tailed credible interval of the WoE.

and the following:

- total_iv:

  Sum of `iv`.

- total_iv_corrected:

  Plug-in IV of the bins, \\\sum_i (p_i - q_i) \log(p_i / q_i)\\ with
  the observed shares, minus its second-order sampling bias for fixed
  bins, floored at zero. When a bin has no events or no non-events, 1/2
  is added to every count first. The bias from choosing the groups on
  the same data is not removed. See
  [`ob_numerical_orbe`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_orbe.md).

- log_score:

  Score of the grouping returned, including the prior over groupings
  under the evidence.

- log_score_by_bins:

  Score of the best grouping with \\1, 2, \ldots\\ bins; `NA` where no
  grouping is feasible.

- criterion:

  The criterion used.

- order_probability:

  Posterior probability that the event rates of the bins are in the
  reported order. The order is taken from the same data, so it is a
  description of the fit, not a test.

- converged:

  Always `TRUE`.

- iterations:

  Number of bin counts evaluated.

## Details

**Model.** The event rates of the groups are independent
\\\mathrm{Beta}(a, b)\\ with mean equal to the overall event rate
\\\pi_0\\ and \\\min(a, b)\\ equal to `prior_strength`. For a group with
\\n_i\\ rows and \\e_i\\ events, write \\A_i = a + e_i\\ and \\B_i = b +
n_i - e_i\\.

**Prior over groupings.** Let \\u\\ be the number of categories of the
non-missing rows, and \\M_k = \sum\_{j=1}^{k} S(u, j)\\ the number of
groupings of the categories into at most \\k\\ groups, where \\S(u, j)\\
is the Stirling number of the second kind. With
`partition_prior = "bins"` a grouping into \\k\\ groups has prior weight
proportional to \\1 / M_k\\. The count is over all groupings of the
categories, not only those contiguous in the order of the observed rates
and not only those of the atoms pooled above `max_n_prebins`, because
both the order and the pooling are chosen from the data. With \\u\\
categories the second group costs \\(u - 1)\log 2\\, so a feature with
many categories needs stronger evidence before it is split. With
`"uniform"` every grouping has the same weight.

**Criterion.** A grouping is scored by \\\sum_i f(n_i, e_i)\\ minus
`bin_penalty` for each group beyond the first and, for the evidence,
minus \\\log M_k\\ under `partition_prior = "bins"`. With
`criterion = "predictive"`, \\f\\ is the leave-one-out log predictive
probability of the rows of the group, \$\$f(n_i, e_i) = e_i
\log\frac{A_i - 1}{A_i + B_i - 1} + (n_i - e_i) \log\frac{B_i - 1}{A_i +
B_i - 1} ,\$\$ and with `criterion = "evidence"` it is the log marginal
likelihood \$\$f(n_i, e_i) = \log \frac{B(A_i, B_i)}{B(a, b)} .\$\$ Both
scores fall when a group is split into groups with equal observed event
rates: by about one unit for the predictive score, as in AIC, and by an
amount that grows as \\\frac{1}{2}\log n_i\\ for the evidence, as in
BIC, which therefore returns fewer groups in large samples. The grouping
is chosen among many candidates; with the evidence the prior over
groupings accounts for them, and with the predictive score `se_rule`
limits the extra groups. With the evidence `bin_penalty` multiplies the
prior weight of a grouping by \\e^{-\mathrm{penalty}}\\ for each
additional group; with the predictive score it is a cost per group.

**Selection.** Let \\S_K\\ be the score of the best grouping with \\K\\
bins and \\K^\*\\ the number of bins with the largest score between
`min_bins` and `max_bins`. With `criterion = "predictive"` the score is,
apart from the bin penalty, a sum over the rows, so the difference
between the scores of two groupings is a sum of row-wise differences
\\d_1, \ldots, d_N\\ with standard error \\\sqrt{N}\\ \mathrm{sd}(d)\\
(Vehtari et al., 2017). The grouping returned is the one with the
smallest \\K \ge\\ `min_bins` such that \$\$S_K \ge S\_{K^\*} -
\mathtt{se\\rule} \times \mathrm{se}(S_K - S\_{K^\*}) ,\$\$ the
one-standard-error rule of Breiman et al. (1984) for `se_rule = 1`:
groupings whose scores differ by less than the sampling error of the
difference are treated as equally good, and the simplest one is kept.
`log_score` is the score of the grouping returned, which can be below
`max(log_score_by_bins)`. The standard error is large in small samples,
where the rule merges more categories, and it ignores that both
groupings are chosen from the same data. With the evidence the grouping
with the largest score is returned.

**Search.** Categories are ordered by their observed event rate \\e/n\\.
Ties are broken by count and then by name, compared byte by byte, so the
result does not depend on the row order or the locale. The engine then
finds, by dynamic programming, the grouping into bins contiguous in that
order that maximizes the score, subject to `bin_cutoff` and the limits
on the number of bins. The groups are returned in increasing order of
posterior WoE. The evidence is a convex function of the event and
non-event counts of a group and the prior weight of a grouping does not
increase with the number of groups, so the best of all groupings of the
categories into at most `max_bins` groups is contiguous in the order of
the observed rates (categories with equal rates together). Hence, with
`criterion = "evidence"`, `bin_cutoff = 0`, `min_bins = 1` and each
category an atom of its own (see `max_n_prebins`), the search is exact
over all groupings. Otherwise (a positive `bin_cutoff`, a binding
`min_bins`, or the predictive score, which is not convex) it is exact
among groupings contiguous in that order, and a grouping that is not
contiguous can score higher.

**Rare categories.** Merging two groups changes the score by \\f(n_g +
n_h, e_g + e_h) - f(n_g, e_g) - f(n_h, e_h)\\. A category with few rows
rarely raises the score as a group of its own, so with `bin_cutoff = 0`
it is merged by the score, not by a frequency threshold. With the
predictive score, a positive `se_rule` merges further when the loss in
score is within the tolerance.

**WoE.** As in
[`ob_numerical_orbe`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_orbe.md),
\$\$\mathrm{WoE}\_i = \psi(A_i) - \psi(B_i) - \log\frac{\pi_0}{1 -
\pi_0},\$\$ with posterior variance \\\psi'(A_i) + \psi'(B_i)\\. The
credible intervals are conditional on the selected bins.

## Missing values

Missing values of `feature` (`NA`, and the level `"NA"`, with a warning
of class `"obwoe_literal_na"`) always get a bin of their own, whatever
their number, labeled `"NA"`, placed last and flagged by `is_na_bin`; it
is never merged with another bin. The engine groups the levels of the
other rows, so the other bins are those of the non-missing rows. With
that bin present, `woe`, `iv` and `total_iv` of every bin are computed
over all rows by the formula of
[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
(smoothing 0.5, the missing-value bin counted among the bins; one class
against the rest for a multinomial target), the engine's own values are
kept in `woe_engine`, `iv_engine` and `total_iv_engine`, and other
per-bin fields are `NA` for that bin. An engine that reports no
`total_iv` (`ob_categorical_fetb`) gains one, and its `total_iv_engine`
is the sum of `iv_engine`. The engine's scalar summaries, such as
`total_divergence`, `total_iv_corrected` and `log_score`, describe the
non-missing rows only, while `total_iv` covers all rows. Without missing
values the output is the engine's. A feature whose values are all
missing, or whose non-missing rows lack a target class, is an error, as
is a single non-missing level for `ob_categorical_cm`,
`ob_categorical_dmiv` and `ob_categorical_ivb`, which need two.

## References

Boullé, M. (2005). A Bayes optimal approach for partitioning the values
of categorical attributes. *Journal of Machine Learning Research*, 6,
1431-1452.

Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984).
*Classification and regression trees*. Wadsworth.

Geisser, S., & Eddy, W. F. (1979). A predictive approach to model
selection. *Journal of the American Statistical Association*, 74(365),
153-160.

Vehtari, A., Gelman, A., & Gabry, J. (2017). Practical Bayesian model
evaluation using leave-one-out cross-validation and WAIC. *Statistics
and Computing*, 27(5), 1413-1432.

## See also

[`ob_numerical_orbe`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_orbe.md)
for numerical features and
[`ob_categorical_dp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_dp.md)
for dynamic programming on the Information Value.

## Examples

``` r
set.seed(123)
levels <- c(paste0("region_", 1:8), "rare_a", "rare_b")
prob <- c(rep(0.1, 8), 0.01, 0.01)
feature <- sample(levels, 3000, replace = TRUE, prob = prob)
rate <- c(0.05, 0.06, 0.10, 0.11, 0.20, 0.21, 0.35, 0.36, 0.15, 0.15)
target <- rbinom(3000, 1, rate[match(feature, levels)])

# bin_cutoff = 0 leaves the rare categories to the score
fit <- ob_categorical_orbe(feature, target, bin_cutoff = 0)

data.frame(
  bin = fit$bin, count = fit$count,
  woe = round(fit$woe, 3),
  lower = round(fit$woe_lower, 3),
  upper = round(fit$woe_upper, 3)
)
#>                                         bin count    woe  lower  upper
#> 1 region_1%;%region_2%;%region_3%;%region_4  1451 -0.947 -1.142 -0.759
#> 2              rare_a%;%region_6%;%region_5   771  0.040 -0.143  0.219
#> 3              rare_b%;%region_8%;%region_7   778  0.946  0.800  1.092

# The predictive score keeps more groups
fit_p <- ob_categorical_orbe(feature, target,
  bin_cutoff = 0, criterion = "predictive", se_rule = 0
)
length(fit_p$bin)
#> [1] 4
```
