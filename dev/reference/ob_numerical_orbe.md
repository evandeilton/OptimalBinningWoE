# Optimal Binning for Numerical Variables using Order-Restricted Bayesian Evidence

Chooses the cutpoints and the number of bins by a Bayesian score of a
piecewise-constant event rate. A dynamic program maximizes the score
exactly for each number of bins, with the shape of the Weight of
Evidence (monotone, peak or valley) as a constraint of the search.
Reports posterior-mean WoE with credible intervals.

## Usage

``` r
ob_numerical_orbe(
  feature,
  target,
  min_bins = 2,
  max_bins = 10,
  bin_cutoff = 0.05,
  max_n_prebins = 200,
  monotonic_trend = "auto",
  prior_strength = 1,
  credible_level = 0.95,
  bin_penalty = 0,
  criterion = "predictive",
  se_rule = 0
)
```

## Arguments

- feature:

  A numeric vector of feature values. `NA` and `NaN` rows are excluded
  from the fit. `-Inf` and `+Inf` are kept and fall in the first and
  last bin.

- target:

  A binary vector (0/1 or logical) with the same length as `feature`.
  Missing values are an error.

- min_bins:

  Minimum number of bins (default: 2). It is honored whenever a
  partition with that many bins satisfies the shape and `bin_cutoff`;
  otherwise the largest feasible number of bins is returned. With
  `min_bins = 1` a single bin is returned when the score does not
  support any cut.

- max_bins:

  Maximum number of bins (default: 10). The number of bins is selected
  by the score between `min_bins` and `max_bins`. When the event rate
  changes smoothly with the feature, the score of either criterion can
  keep rising up to `max_bins` in large samples, so the fit then has
  `max_bins` bins; a positive `bin_penalty` gives fewer.

- bin_cutoff:

  Minimum fraction of the non-missing rows in a bin, in \\\[0, 1)\\
  (default: 0.05). It is a constraint of the optimization.

- max_n_prebins:

  Maximum number of atoms, the candidate units the bins are built from
  (default: 200). A feature with at most this many distinct values is
  searched over every boundary between distinct values. Above it,
  adjacent distinct values are grouped into atoms of about equal
  frequency, which restricts the candidate cutpoints. Values above 1000
  are treated as 1000, and the limit is lowered further when `max_bins`
  is large, to bound memory.

- monotonic_trend:

  Shape of the WoE across bins: `"auto"` (default; ascending or
  descending, whichever has the larger score), `"ascending"`,
  `"descending"`, `"peak"` (increasing then decreasing), `"valley"`
  (decreasing then increasing) or `"none"`. A fit with a single bin
  reports `"none"`.

- prior_strength:

  Weight of the prior, in pseudo-events of the minority class (default:
  1). Larger values shrink the WoE of small bins more strongly toward
  zero. The prior is worth \\a + b = \mathtt{prior\\strength} /
  \min(\pi_0, 1 - \pi_0)\\ rows, so it is strong when events are rare:
  with \\\pi_0 = 0.002\\ and the default it is \\\mathrm{Beta}(1,
  499)\\, worth 500 rows.

- credible_level:

  Probability content of the WoE credible intervals, in \\(0, 1)\\
  (default: 0.95).

- bin_penalty:

  Cost of each bin beyond the first, in units of the log score, at most
  1e6 (default: 0). Positive values give fewer bins and guard against
  splitting a feature unrelated to the target.

- criterion:

  Score of a bin: `"predictive"` (default), the leave-one-out log
  predictive probability of its rows, or `"evidence"`, its log marginal
  likelihood. The predictive score behaves like AIC: it favors
  out-of-sample accuracy and tends to use more bins, and it does not
  settle on the bins of constant event rate as the sample grows. The
  evidence charges more for each bin in large samples and, under the
  conditions in Details, recovers the bins of constant event rate (the
  coarsest such partition) with probability tending to one. Under a
  monotone or unimodal shape the evidence includes an order term that
  grows with the number of bins, so it does not always return fewer bins
  than the predictive score.

- se_rule:

  Tolerance of the selection of the number of bins, in standard errors,
  in \\\[0, 10^6\]\\ (default: 0). With `se_rule = 0` the partition with
  the best score is returned. With a positive value, the partition with
  the fewest bins among those whose score is within `se_rule` standard
  errors of the best score is returned (the one-standard-error rule).
  Used only with `criterion = "predictive"`. See Details.

## Value

A list with one element per bin in the vectors below:

- id:

  Bin identifiers (1-based).

- bin:

  Interval labels, e.g. `"(-Inf;1.500000]"`.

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

- cutpoints:

  Upper limits of all bins but the last.

- total_iv:

  Sum of `iv`.

- total_iv_corrected:

  Plug-in IV of the bins, \\\sum_i (p_i - q_i) \log(p_i / q_i)\\ with
  the observed shares, minus its second-order sampling bias for fixed
  bins, floored at zero. When a bin has no events or no non-events, 1/2
  is added to every count first. The bias from choosing the bins on the
  same data is not removed. See Details.

- log_score:

  Score of the selected partition.

- log_score_by_bins:

  Score of the best partition with \\1, 2, \ldots\\ bins under the
  selected shape; `NA` where no partition is feasible.

- criterion:

  The criterion used.

- monotonic_trend:

  Shape of the selected model; `"none"` for a single bin.

- order_probability:

  Posterior probability that the bin event rates follow the selected
  shape.

- converged:

  Always `TRUE`.

- iterations:

  Number of bin counts evaluated.

## Details

**Model.** Let bin \\i\\ hold \\n_i\\ rows and \\e_i\\ events, and let
\\\pi_0\\ be the overall event rate. The event rates of the bins are
independent \\\mathrm{Beta}(a, b)\\ with mean \\\pi_0\\ and \\\min(a,
b)\\ equal to `prior_strength`, which is the uniform prior when \\\pi_0
= 0.5\\. Its weight, \\a + b = \mathtt{prior\\strength} / \min(\pi_0,
1 - \pi_0)\\ rows, grows as events become rare, which shrinks small bins
strongly toward \\\pi_0\\. Write \\A_i = a + e_i\\ and \\B_i = b + n_i -
e_i\\.

**Criterion.** A partition is scored by \\\sum_i f(n_i, e_i)\\ minus
`bin_penalty` for each bin beyond the first. With
`criterion = "predictive"`, \\f\\ is the leave-one-out log predictive
probability of the rows of the bin, each row predicted from the
posterior given the other rows of its bin: \$\$f(n_i, e_i) = e_i
\log\frac{A_i - 1}{A_i + B_i - 1} + (n_i - e_i) \log\frac{B_i - 1}{A_i +
B_i - 1} .\$\$ With `criterion = "evidence"`, \\f\\ is the log marginal
likelihood \$\$f(n_i, e_i) = \log \frac{B(A_i, B_i)}{B(a, b)} .\$\$ Both
scores fall when a bin is split into bins with equal observed event
rates: by about one unit for the predictive score, as in AIC, and by an
amount that grows as \\\frac{1}{2}\log n_i\\ for the evidence, as in
BIC. The evidence therefore returns fewer bins in large samples. Let the
true bins be the coarsest partition of the distinct values into runs of
constant event rate (rates 0.1, 0.3, 0.1 give three bins). With a fixed
set of distinct values, a number of true bins between `min_bins` and
`max_bins`, a shape that the true event rates satisfy strictly and a
`bin_cutoff` below the smallest true bin share, the evidence selects the
true bins with probability tending to one as \\N \to \infty\\; the
predictive score keeps a positive probability of extra bins. With a
continuous feature the event rate is rarely piecewise constant, and both
scores use more bins as the sample grows. The cutpoints are chosen among
many candidates, so with `bin_penalty = 0` a feature unrelated to the
target can still be split, more often under `"predictive"`. A positive
`bin_penalty` controls this. With the evidence it multiplies the prior
weight of a partition by \\e^{-\mathrm{penalty}}\\ for each additional
bin; with the predictive score it is a cost per bin with no prior
interpretation.

**Optimization.** For each number of bins \\K\\, a dynamic program finds
the partition into contiguous bins that maximizes the additive score
\\\sum_i f(n_i, e_i)\\ subject to `bin_cutoff` and the shape. The state
of the dynamic program is the last bin of a partial partition, and a bin
may follow another only when its posterior WoE respects the shape, so
the reported WoE satisfies the shape strictly. The search is exact over
the atoms and takes \\O(K u^2 \log u)\\ time for \\u\\ atoms.

**Order restriction.** With `criterion = "evidence"`, restricting \\K\\
exchangeable rates to an order multiplies the marginal likelihood by the
ratio of the posterior to the prior probability of that order (Klugkist
et al., 2005). The prior probability is \\1/K!\\ for a given monotone
direction, \\2/K!\\ for `"auto"` and \\2^{K-1}/K!\\ for a peak or a
valley. The logarithm of this ratio is added to the score of the best
partition of each size, found by the dynamic program, before the number
of bins and, for `"auto"`, the direction are selected; it does not enter
the search within a size. The predictive score is not a marginal
likelihood, so this term is not added to it. `order_probability` is the
posterior probability of the order, reported for both criteria.

**Selection.** Let \\S_K\\ be the score of the best partition with \\K\\
bins and \\K^\*\\ the number of bins with the largest score between
`min_bins` and `max_bins`. With `criterion = "predictive"` and a
positive `se_rule`, the partition returned is the one with the smallest
\\K \ge\\ `min_bins` such that \\S_K \ge S\_{K^\*} - \mathtt{se\\rule}
\times \mathrm{se}\\, where \\\mathrm{se} = \sqrt{N}\\ \mathrm{sd}(d)\\
and \\d_1, \ldots, d_N\\ are the row-wise differences between the
leave-one-out log predictive probabilities of the two partitions
(Breiman et al., 1984; Vehtari et al., 2017). The bin penalty enters
\\S_K\\ but not the standard error, which ignores that both partitions
are chosen from the same data. For `"auto"` the best partition of each
direction is a candidate for each \\K\\, the one with the larger score
first, and the direction returned is that of the selected partition.

**WoE.** The reported WoE is the posterior mean \$\$\mathrm{WoE}\_i =
\psi(A_i) - \psi(B_i) - \log\frac{\pi_0}{1 - \pi_0},\$\$ where \\\psi\\
is the digamma function. Its posterior variance is \\\psi'(A_i) +
\psi'(B_i)\\ and the interval limits are the logits of the Beta
quantiles. The WoE is finite for bins without events or without
non-events. The baseline \\\pi_0\\ is held fixed at the observed rate,
and the credible intervals are conditional on the selected bins.

**IV.** `total_iv` uses the posterior-mean WoE. For fixed bins the
plug-in IV \\g(\hat p, \hat q) = \sum_i (\hat p_i - \hat q_i) \log(\hat
p_i / \hat q_i)\\, with \\\hat p_i = e_i / E\\ and \\\hat q_i = (n_i -
e_i) / (N - E)\\, has second-order bias \$\$\sum_i \frac{(1 - p_i)(1 +
q_i / p_i)}{2E} + \sum_i \frac{(1 - q_i)(1 + p_i / q_i)}{2(N - E)} ,\$\$
which is \\(K - 1)(1/E + 1/(N - E))\\ when the feature is unrelated to
the target. `total_iv_corrected` subtracts this bias, evaluated at the
observed shares, from \\g\\. The expansion needs several events and
non-events in every bin; with fewer it can overcorrect. It does not
remove the upward bias from choosing the bins on the same data.

## References

Boullé, M. (2006). MODL: A Bayes optimal discretization method for
continuous attributes. *Machine Learning*, 65(1), 131-165.

Geisser, S., & Eddy, W. F. (1979). A predictive approach to model
selection. *Journal of the American Statistical Association*, 74(365),
153-160.

Barlow, R. E., Bartholomew, D. J., Bremner, J. M., & Brunk, H. D.
(1972). *Statistical inference under order restrictions*. John Wiley &
Sons.

Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984).
*Classification and regression trees*. Wadsworth.

Klugkist, I., Kato, B., & Hoijtink, H. (2005). Bayesian model selection
using encompassing priors. *Statistica Neerlandica*, 59(1), 57-69.

Vehtari, A., Gelman, A., & Gabry, J. (2017). Practical Bayesian model
evaluation using leave-one-out cross-validation and WAIC. *Statistics
and Computing*, 27(5), 1413-1432.

## See also

[`ob_categorical_orbe`](https://evandeilton.github.io/OptimalBinningWoE/dev/reference/ob_categorical_orbe.md)
for categorical features,
[`ob_numerical_ir`](https://evandeilton.github.io/OptimalBinningWoE/dev/reference/ob_numerical_ir.md)
for isotonic regression binning and
[`ob_numerical_mdlp`](https://evandeilton.github.io/OptimalBinningWoE/dev/reference/ob_numerical_mdlp.md)
for entropy-based binning.

## Examples

``` r
set.seed(123)
feature <- rnorm(2000)
target <- rbinom(2000, 1, plogis(-2 + 0.8 * feature))

fit <- ob_numerical_orbe(feature, target)

# Bins, posterior-mean WoE and its credible interval
data.frame(
  bin = fit$bin, count = fit$count,
  woe = round(fit$woe, 3),
  lower = round(fit$woe_lower, 3),
  upper = round(fit$woe_upper, 3)
)
#>                     bin count    woe  lower  upper
#> 1      (-Inf;-1.185480]   230 -1.703 -2.550 -0.993
#> 2 (-1.185480;-0.191775]   590 -0.929 -1.285 -0.598
#> 3  (-0.191775;0.354352]   430 -0.064 -0.353  0.210
#> 4   (0.354352;1.181181]   510  0.378  0.152  0.597
#> 5   (1.181181;1.532424]   110  0.781  0.353  1.188
#> 6       (1.532424;+Inf]   130  1.330  0.979  1.674

# Score of the best partition for each number of bins
round(fit$log_score_by_bins, 1)
#>  [1] -790.7 -742.3 -727.5 -725.1 -724.1 -723.5 -723.7 -724.4 -725.3 -726.3
fit$monotonic_trend
#> [1] "ascending"

# Fewer bins: the evidence with a cost per bin
fit_ev <- ob_numerical_orbe(feature, target,
  criterion = "evidence", bin_penalty = 2
)
length(fit_ev$bin)
#> [1] 4

# A non-monotone relationship
target2 <- rbinom(2000, 1, plogis(-1 - feature^2))
fit2 <- ob_numerical_orbe(feature, target2, monotonic_trend = "peak")
round(fit2$woe, 3)
#> [1] -3.582 -0.908  0.064  0.456  0.889  0.296 -0.803 -3.582
```
