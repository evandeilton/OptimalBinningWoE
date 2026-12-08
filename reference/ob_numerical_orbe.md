# Optimal Binning for Numerical Variables using Order-Restricted Bayesian Evidence

Chooses the cutpoints and the number of bins by a Bayesian score of a
piecewise-constant event rate: the leave-one-out predictive score of the
Beta-Binomial model (default) or its evidence. A dynamic program
maximizes the score exactly for each number of bins, with the shape of
the Weight of Evidence (monotone, peak or valley) as a constraint of the
search. Reports posterior-mean WoE with credible intervals.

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
  se_rule = 0,
  partition_prior = "bins"
)
```

## Arguments

- feature:

  A numeric vector representing the continuous predictor variable.
  Missing values (`NA`/`NaN`) get a bin of their own (see "Missing
  values"); `-Inf` and `+Inf` fall in the first and last bin and never
  become a cutpoint.

- target:

  A binary vector (0/1 or logical) with the same length as `feature`.
  Missing values are an error.

- min_bins:

  Minimum number of bins (default: 2). When no partition into `min_bins`
  bins (or one bin per atom, if there are fewer atoms) satisfies the
  shape and `bin_cutoff`, the minimum bin size is lowered: the fit is
  redone with the most bins, up to `min_bins`, that the shape admits at
  any size, at the largest number of rows per bin that admits them. The
  shape takes precedence over `min_bins` above two bins (a rate that
  rises and falls over three values gives two bins under `"auto"`). When
  the shape admits no split at all (two values with equal posterior WoE,
  or a fixed direction against the data), two bins are returned without
  a shape, `monotonic_trend` is `"none"` and a warning is issued. A
  feature with at least two atoms therefore gets at least two bins when
  `min_bins >= 2`; the atoms are the distinct finite values, `-Inf`
  counted with the smallest finite value, grouped above `max_n_prebins`.
  With `min_bins = 1` nothing is relaxed; a single bin is returned when
  the score does not support any cut, which under the predictive score
  happens for a minority of features unrelated to the target.

- max_bins:

  Maximum number of bins (default: 10). The number of bins is selected
  by the score between `min_bins` and `max_bins`. When the event rate
  changes smoothly with the feature, the score of either criterion can
  keep rising with the sample size, up to `max_bins`; a positive
  `bin_penalty` gives fewer bins.

- bin_cutoff:

  Minimum fraction of the non-missing rows in a bin, in \\\[0, 1)\\
  (default: 0.05). It is a constraint of the optimization unless
  `min_bins` bins cannot meet it; then it is lowered as described under
  `min_bins`, and the bins may hold fewer rows.

- max_n_prebins:

  Maximum number of atoms, the candidate units the bins are built from
  (default: 200). A feature with at most this many distinct values is
  searched over every boundary between distinct values. Above it,
  adjacent distinct values are grouped into atoms of about equal
  frequency, which restricts the candidate cutpoints. A value holding
  most of the rows can absorb its neighbors, so groups are then split
  until there are at least `min_bins` atoms. Values above 1000 are
  treated as 1000, and the limit is lowered further when `max_bins` is
  large, to bound memory.

- monotonic_trend:

  Shape of the WoE across bins: `"auto"` (default; monotone, ascending
  or descending, whichever the data support), `"auto_unimodal"`
  (ascending, descending, peak or valley, whichever the data support),
  `"ascending"`, `"descending"`, `"peak"` (increasing then decreasing),
  `"valley"` (decreasing then increasing) or `"none"`. `"auto"` never
  returns a peak or a valley. A peak or a valley may have an empty side,
  so it includes the monotone shapes. Use `"auto_unimodal"` with
  `criterion = "evidence"`: the predictive score has no charge for the
  turn, so with four candidate shapes it tends to add one. The shape is
  kept when it allows fewer bins than `min_bins`, except that two bins
  without a shape are returned, with a warning, when it admits no split
  (see `min_bins`). A fit with a single bin, or with two bins for that
  reason, reports `"none"`. See Details.

- prior_strength:

  Strength of the Beta prior of the bin event rates, in pseudo-events of
  the minority class (default: 1): \\\min(a, b)\\ equals
  `prior_strength` \\= s\\, with mean \\\pi_0\\. On the WoE scale its
  prior standard deviation lies between \\\sqrt{\psi'(s)}\\ and
  \\\sqrt{2\psi'(s)}\\ for every \\\pi_0\\ (1.28 to 1.81 for the default
  \\s = 1\\), where \\\psi'\\ is the trigamma function. Larger values
  shrink the WoE of small bins more strongly toward zero.

- credible_level:

  Probability content of the WoE credible intervals, in \\(0, 1)\\
  (default: 0.95).

- bin_penalty:

  Additional cost of each bin beyond the first, in units of the log
  score, at most 1e6 (default: 0). Positive values give fewer bins.

- criterion:

  Score of a partition: `"predictive"` (default), the leave-one-out log
  predictive probability of the rows, or `"evidence"`, its log marginal
  likelihood plus the log prior of the partition (see
  `partition_prior`). The predictive score behaves like AIC: it favors
  out-of-sample accuracy, uses more bins, and does not settle on the
  bins of constant event rate as the sample grows. The evidence returns
  a single bin for a feature unrelated to the target with high
  probability (with `min_bins = 1`) and, under the conditions in
  Details, recovers the bins of constant event rate with probability
  tending to one; in small samples it keeps fewer bins.

- se_rule:

  Tolerance of the selection of the number of bins under
  `criterion = "predictive"`, in standard errors, in \\\[0, 10^6\]\\
  (default: 0, the best score). The partition with the fewest bins among
  those whose score is within `se_rule` standard errors of the best
  score is returned; `se_rule = 1` is the one-standard-error rule.
  Ignored by the evidence. See Details.

- partition_prior:

  Prior over the partitions, used with `criterion = "evidence"`:
  `"bins"` (default) gives a partition with \\k\\ bins a prior weight
  inversely proportional to the number of partitions of the atoms into
  at most \\k\\ bins, which makes the numbers of bins about equally
  likely a priori when they are small relative to the number of atoms,
  and charges for the many candidate cutpoints; `"uniform"` makes every
  partition equally likely, which favors more bins. See Details.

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

  Score of the selected partition, including the prior over partitions
  and the order term under the evidence.

- log_score_by_bins:

  Score of the best partition with \\1, 2, \ldots\\ bins under the
  selected shape; `NA` where no partition is feasible and, when
  `min_bins` lowers the minimum bin size, above the number of bins
  returned; the other entries are then the scores at the lowered size.

- criterion:

  The criterion used.

- monotonic_trend:

  Shape of the selected model; `"none"` for a single bin and for two
  bins returned without a shape (see `min_bins`).

- order_probability:

  Posterior probability that the bin event rates follow the selected
  shape. The bins and the shape are chosen from the same data, so it
  describes the fit and is not a test.

- converged:

  Always `TRUE`.

- iterations:

  Number of bin counts evaluated.

## Details

**Model.** Let bin \\i\\ hold \\n_i\\ rows and \\e_i\\ events, and let
\\\pi_0\\ be the overall event rate. The event rates of the bins are
independent \\\mathrm{Beta}(a, b)\\ with mean \\\pi_0\\ and \\\min(a, b)
= s\\, `prior_strength`; this is the uniform prior when \\\pi_0 = 0.5\\
and \\s = 1\\. The prior counts \\a + b = s / \min(\pi_0, 1 - \pi_0)\\
rows, but the WoE has prior variance \\\psi'(a) + \psi'(b)\\, between
\\\psi'(s)\\ and \\2\psi'(s)\\ whatever \\\pi_0\\, so its spread on the
WoE scale changes little with the prevalence. Write \\A_i = a + e_i\\
and \\B_i = b + n_i - e_i\\.

**Prior over partitions.** Let \\u\\ be the number of atoms and \\M_k =
\sum\_{j=1}^{k} \binom{u - 1}{j - 1}\\ the number of partitions of the
atoms into at most \\k\\ bins. With `partition_prior = "bins"` a
partition with \\k\\ bins has prior weight proportional to \\1 / M_k\\.
The weight decreases with \\k\\, the induced prior on the number of bins
is close to uniform when \\k\\ is small relative to \\u\\. When \\k\\ is
small relative to \\u\\, the \\k\\-th bin costs about \\\log((u - k +
1)/(k - 1))\\, which accounts for the number of candidate cutpoints,
similar to MODL (Boullé, 2006). With `"uniform"` every partition has the
same weight; a feature unrelated to the target is then often split, more
so when events are rare.

**Criterion.** A partition is scored by \\\sum_i f(n_i, e_i)\\ minus
`bin_penalty` for each bin beyond the first and, for the evidence, minus
\\\log M_k\\ under `partition_prior = "bins"`. With
`criterion = "predictive"`, \\f\\ is the leave-one-out log predictive
probability of the rows of the bin, each row predicted from the
posterior given the other rows of its bin: \$\$f(n_i, e_i) = e_i
\log\frac{A_i - 1}{A_i + B_i - 1} + (n_i - e_i) \log\frac{B_i - 1}{A_i +
B_i - 1} .\$\$ With `criterion = "evidence"`, \\f\\ is the log marginal
likelihood \$\$f(n_i, e_i) = \log \frac{B(A_i, B_i)}{B(a, b)} .\$\$ Both
scores fall when a bin is split into bins with equal observed event
rates: by about one unit for the predictive score, as in AIC, and for
the evidence by about \\\frac{1}{2}\log(m/s)\\ plus a constant, where
\\m\\ is the number of minority-class rows of the bin, as in BIC. The
evidence therefore returns fewer bins in large samples. Let the true
bins be the coarsest partition of the distinct values into runs of
constant event rate (rates 0.1, 0.3, 0.1 give three bins). With a fixed
set of distinct values, a number of true bins between `min_bins` and
`max_bins`, a shape that the true event rates satisfy strictly and a
`bin_cutoff` below the smallest true bin share, the evidence selects the
true bins with probability tending to one as \\N \to \infty\\; the
predictive score keeps a positive probability of extra bins. With a
continuous feature the event rate is rarely piecewise constant, and both
scores use more bins as the sample grows. The cutpoints are chosen among
many candidates; with the evidence the prior over partitions accounts
for them, and with the predictive score a positive `se_rule` limits the
extra bins. With the evidence `bin_penalty` multiplies the prior weight
of a partition by \\e^{-\mathrm{penalty}}\\ for each additional bin;
with the predictive score it is a cost per bin with no prior
interpretation.

**Optimization.** For each number of bins \\K\\, a dynamic program finds
the partition into contiguous bins that maximizes the additive score
\\\sum_i f(n_i, e_i)\\ subject to `bin_cutoff` and the shape. The prior
over partitions depends on a partition only through \\K\\, so it is
added to the best score of each size and the search stays exact. The
state of the dynamic program is the last bin of a partial partition, and
a bin may follow another only when its posterior WoE respects the shape,
so the reported WoE satisfies the shape strictly, except for the two
bins without a shape that `min_bins` can require (see Minimum number of
bins), whose WoE can tie or go against it. The search is exact over the
atoms and takes \\O(K u^2 \log u)\\ time for \\u\\ atoms.

**Order restriction.** With `criterion = "evidence"`, restricting \\K\\
exchangeable rates to an order multiplies the marginal likelihood by the
ratio of the posterior to the prior probability of that order (Klugkist
et al., 2005). The prior probability is \\1/K!\\ for a given monotone
direction and \\2^{K-1}/K!\\ for a peak or a valley. With `"auto"` (two
shapes) or `"auto_unimodal"` (four shapes) each shape has the same prior
probability, so for `"auto"` the prior probability of the order is
\\2/K!\\. The logarithm of the ratio is added to the score of the best
partition of each size, found by the dynamic program, before the number
of bins and the shape are selected; it does not enter the search within
a size. A peak includes the monotone orders and has the larger prior
probability, so it is selected over a monotone shape only when the data
support the turn. The predictive score is not a marginal likelihood, so
this term is not added to it; under `"auto_unimodal"` the predictive
score then prefers a peak or a valley whenever it fits slightly better,
so `"auto_unimodal"` is meant for the evidence. `order_probability` is
the posterior probability of the order of the selected bins, reported
for both criteria; it is computed after the selection, which separates
the rates, so it is high even for a feature unrelated to the target.

**Selection.** Let \\S_K\\ be the score of the best partition with \\K\\
bins and \\K^\*\\ the number of bins with the largest score between
`min_bins` and `max_bins`. The partition with \\K^\*\\ bins is returned
by the evidence and by the predictive score with the default
`se_rule = 0`. With `criterion = "predictive"` and a positive `se_rule`,
the partition returned is the one with the smallest \\K \ge\\ `min_bins`
such that \\S_K \ge S\_{K^\*} - \mathtt{se\\rule} \times \mathrm{se}\\,
where \\\mathrm{se} = \sqrt{N}\\ \mathrm{sd}(d)\\ and \\d_1, \ldots,
d_N\\ are the row-wise differences between the leave-one-out log
predictive probabilities of the two partitions (Breiman et al., 1984;
Vehtari et al., 2017). The bin penalty enters \\S_K\\ but not the
standard error, which ignores that both partitions are chosen from the
same data. For `"auto"` the best partition of each direction is a
candidate for each \\K\\, the one with the larger score first, and the
direction returned is that of the selected partition.

**Minimum number of bins.** `bin_cutoff` gives a minimum of \\m\\ rows
per bin, its product with \\N\\ rounded up. Let \\k_t\\ be the smaller
of `min_bins` and the number of atoms \\u\\. When the selection above
returns fewer than \\k_t\\ bins, let \\k^\*\\ be the largest number of
bins, at most \\k_t\\, that a candidate shape admits with one row per
bin. If \\k^\* \ge 2\\ adds bins, the fit is redone with exactly
\\k^\*\\ bins and the largest minimum \\m' \< m\\ that admits them,
found by bisection: lowering the minimum only adds candidate bins, so
feasibility is monotone in it. Fixing the number of bins keeps the bins
below `bin_cutoff` to those `min_bins` needs. If \\k^\* = 1\\ and
`min_bins` is at least 2, no shape admits a split (tied posterior WoE,
or an `"ascending"` or `"descending"` trend against the data); the fit
is then redone with two bins, no shape and the largest minimum, at most
\\m\\, that admits them, and a warning is issued. Through
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md),
bins below `bin_cutoff` are flagged in the summary
(`n_bins_below_cutoff`, `constraints_met`).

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

[`ob_categorical_orbe`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_orbe.md)
for categorical features,
[`ob_numerical_ir`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_ir.md)
for isotonic regression binning and
[`ob_numerical_mdlp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mdlp.md)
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

# A feature unrelated to the target gives a single bin under the evidence
noise <- runif(2000)
fit0 <- ob_numerical_orbe(noise, target, min_bins = 1, criterion = "evidence")
length(fit0$bin)
#> [1] 1

# The evidence and the one-standard-error rule keep fewer bins
length(ob_numerical_orbe(feature, target, criterion = "evidence")$bin)
#> [1] 3
length(ob_numerical_orbe(feature, target, se_rule = 1)$bin)
#> [1] 4

# A value with less than bin_cutoff of the rows still gets a bin of its own
flag <- rep(c(0, 1), c(1950, 50))
ob_numerical_orbe(flag, target, bin_cutoff = 0.05)$count
#> [1] 1950   50

# A non-monotone relationship: the evidence chooses among the four shapes
target2 <- rbinom(2000, 1, plogis(-1 - feature^2))
fit2 <- ob_numerical_orbe(feature, target2,
  monotonic_trend = "auto_unimodal", criterion = "evidence"
)
fit2$monotonic_trend
#> [1] "peak"
round(fit2$woe, 3)
#> [1] -1.701  0.341 -1.315
```
