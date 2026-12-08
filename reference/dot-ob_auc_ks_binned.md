# Internal: Area Under the ROC Curve for a Binned Score

AUC, Gini and KS of a score that is constant within each bin, for the
event class: a larger score indicates a higher event rate. Bins are
sorted by decreasing score and bins sharing a score are merged, so a tie
between an event and a non-event counts one half. The AUC equals the
trapezoidal area under the binned ROC curve and the normalized
Mann-Whitney U statistic of the score on the observations.

\$\$AUC = \frac{1}{N_1 N_0} \sum\_{i} n\_{1,i} \left( \sum\_{j : s_j \<
s_i} n\_{0,j} + \tfrac{1}{2} n\_{0,i} \right), \qquad Gini = 2\\AUC -
1\$\$

## Usage

``` r
.ob_auc_ks_binned(pos, neg, score)
```

## Arguments

- pos:

  Integer/numeric vector of event counts per bin.

- neg:

  Integer/numeric vector of non-event counts per bin.

- score:

  Numeric vector giving the score attached to each bin.

## Value

A list with `auc`, `gini`, `ks` (proportions) and `ks_index`, the bin
(in input order) closing the group at which the cumulative
distributions, accumulated by decreasing score, are farthest apart.

## Details

Empty bins carry no observation and are ignored. Infinite scores rank
first or last. When a non-empty bin has a missing score (a WoE left
undefined by `woe_smoothing = 0`), or the target has a single class,
every metric is `NA`.
