# Count-Min Sketch Pre-binning with Greedy Merging for Categorical Variables (sketch)

This function bins categorical variables in two stages: a Count-Min
Sketch, a table of approximate category frequencies built in one pass
over the in-memory data, decides which categories are heavy hitters (the
others are pooled), and the resulting bins are merged greedily by
Information Value loss. The search is not exact. Exact per-category
counts are kept for every level, so the sketch does not reduce memory
use, and the data are not processed as a stream.

## Usage

``` r
ob_categorical_sketch(
  feature,
  target,
  min_bins = 3L,
  max_bins = 5L,
  bin_cutoff = 0.05,
  max_n_prebins = 20L,
  bin_separator = "%;%",
  convergence_threshold = 1e-06,
  max_iterations = 1000L,
  sketch_width = 2000L,
  sketch_depth = 5L
)
```

## Arguments

- feature:

  A character vector or factor representing the categorical predictor
  variable. Missing values (`NA` and the level `"NA"`) get a bin of
  their own (see "Missing values").

- target:

  An integer vector containing binary outcome values (0 or 1). Must be
  the same length as `feature`. Cannot contain missing values.

- min_bins:

  Integer. Minimum number of bins to create. Must be at least 2. Default
  is 3.

- max_bins:

  Integer. Maximum number of bins to create. Must be greater than or
  equal to `min_bins`. Default is 5.

- bin_cutoff:

  Numeric. Minimum relative frequency threshold for categories to be
  considered "heavy hitters". Categories below this proportion will be
  grouped together. Value must be between 0 and 1. Default is 0.05 (5%).

- max_n_prebins:

  Integer. Maximum number of initial bins created during pre-binning
  phase. Controls early-stage complexity. Default is 20.

- bin_separator:

  Character string used to separate category names when multiple
  categories are merged into a single bin. Default is "%;%".

- convergence_threshold:

  Numeric. Threshold for determining algorithm convergence based on
  changes in total Information Value. Default is 1e-6.

- max_iterations:

  Integer. Maximum number of merges of the optimization phase. Default
  is 1000.

- sketch_width:

  Integer. Width of the Count-Min Sketch (number of counters per hash
  function). Larger values reduce estimation error but increase memory
  usage. Must be \>= 100. Default is 2000.

- sketch_depth:

  Integer. Depth of the Count-Min Sketch (number of hash functions).
  Larger values reduce collision probability but increase computational
  overhead. Must be \>= 3. Default is 5.

## Value

A list containing the results of the optimal binning procedure:

- `id`:

  Numeric vector of bin identifiers (1 to n_bins)

- `bin`:

  Character vector of bin labels, which are combinations of original
  categories separated by `bin_separator`

- `woe`:

  Numeric vector of Weight of Evidence values for each bin

- `iv`:

  Numeric vector of Information Values for each bin

- `count`:

  Integer vector of total observations in each bin

- `count_pos`:

  Integer vector of positive outcomes in each bin

- `count_neg`:

  Integer vector of negative outcomes in each bin

- `event_rate`:

  Numeric vector of the observed event rate in each bin

- `total_iv`:

  Numeric scalar. Total Information Value across all bins

- `converged`:

  Logical. Whether the algorithm converged

- `iterations`:

  Integer. Number of iterations performed

## Details

The Sketch-based algorithm follows these steps:

1.  **Frequency Estimation**: Uses a Count-Min Sketch to estimate the
    frequency of each category.

2.  **Heavy Hitter Detection**: Identifies frequently occurring
    categories (above a threshold defined by `bin_cutoff`) using sketch
    estimates.

3.  **Pre-binning**: Creates initial bins from detected heavy
    categories, grouping rare categories separately. The sketch only
    decides which categories are heavy hitters; the bin counts, WoE and
    IV are computed from the exact category counts, so `count` always
    sums to the number of observations.

4.  **Rare bins**: a bin holding less than `bin_cutoff` of the
    observations joins the bin with the closest shrunk event rate
    \\(n\_{pos} + m r_0)/(n + m)\\ (posterior mean under a beta prior
    centered on the overall rate \\r_0\\, \\m = 20\\; Gelman et al.,
    2013, ch. 5). Only the share of observations counts, so large
    low-risk categories and pure categories are not merged for holding
    few events.

5.  **Optimization**: bins are sorted by WoE and, while there are more
    than `max_bins`, the adjacent pair with the smallest IV loss is
    merged. For this decision each bin's IV is computed under the same
    empirical-Bayes prior (\\m = 20\\ pseudo-observations per bin), so a
    small bin with an extreme observed rate does not look more
    informative than its evidence supports; the reported WoE and IV keep
    the Laplace smoothing below.

6.  **Monotonicity Enforcement**: Ensures the final binning has
    monotonic Weight of Evidence (WoE).

Only the heavy-hitter decision is approximate (a Count-Min estimate
never falls below the true count, so it can only promote extra
categories); the bin statistics are exact.

Mathematical concepts:

The Count-Min Sketch uses multiple hash functions to map items to
counters: \$\$CMS\[i\]\[h_i(x)\] += 1 \quad \forall i \in
\\1,\ldots,d\\\$\$ where \\d\\ is the sketch depth and \\w\\ is the
sketch width.

Frequency estimates are obtained by taking the minimum across all
counters: \$\$\hat{f}(x) = \min\_{i} CMS\[i\]\[h_i(x)\]\$\$

Statistical divergence between bins (used when `max_iterations` runs out
before `max_bins` is met) is the Jensen-Shannon divergence:
\$\$JSD(P\|\|Q) = \frac{1}{2} \left\[ KL(P\|\|M) + KL(Q\|\|M)
\right\]\$\$ where \\M = \frac{1}{2}(P+Q)\\ and \\KL\\ is the
Kullback-Leibler divergence.

Laplace smoothing is applied to WoE and IV calculations:
\$\$p\_{smoothed} = \frac{count + \alpha}{total + 2\alpha}\$\$

**Ties:** categories with equal event rates or WoE values are ordered by
ascending count, then by category name (byte-wise), and equal counts by
name, so the fitted bins do not depend on the row order of the data or
on the platform.

## Note

- Target variable must contain both 0 and 1 values.

- The sketch hash functions use fixed seeds, so results are the same
  across runs, row orders and platforms.

- Accuracy of frequency estimates depends on `sketch_width` and
  `sketch_depth`. Increase these parameters for higher precision at the
  cost of memory/computation.

- The sketch pools rare levels of high-cardinality features; all data
  are held in memory, and data streams are not supported.

- For small to medium datasets, deterministic algorithms like SBLP or
  MOB may provide more accurate results.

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

Cormode, G., & Muthukrishnan, S. (2005). An improved data stream
summary: the count-min sketch and its applications. Journal of
Algorithms, 55(1), 58-75.

Lin, J., Keogh, E., Wei, L., & Lonardi, S. (2007). Experiencing SAX: a
novel symbolic representation of time series. Data Mining and Knowledge
Discovery, 15(2), 107-144.

Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., &
Rubin, D. B. (2013). *Bayesian Data Analysis* (3rd ed.), ch. 5. Chapman
& Hall/CRC.

## Examples

``` r
# Generate sample data
set.seed(123)
n <- 10000
feature <- sample(letters, n, replace = TRUE, prob = c(rep(0.04, 13), rep(0.02, 13)))
# Create a relationship where early letters have higher probability
target_probs <- ifelse(as.numeric(factor(feature)) <= 10, 0.7, 0.3)
target <- rbinom(n, 1, prob = target_probs)

# Perform sketch-based optimal binning
result <- ob_categorical_sketch(feature, target)
print(result[c("bin", "woe", "iv", "count")])
#> $bin
#> [1] "k%;%o%;%t%;%u"                            
#> [2] "n%;%p%;%q%;%r%;%s%;%w%;%x%;%v%;%z%;%y%;%m"
#> [3] "l"                                        
#> [4] "h%;%b%;%a%;%j"                            
#> [5] "f%;%g%;%e%;%d%;%c%;%i"                    
#> 
#> $woe
#> [1] -1.0309974 -0.8551615 -0.7056248  0.7754985  0.8878692
#> 
#> $iv
#> [1] 0.13066232 0.20699678 0.02651321 0.11885882 0.22471622
#> 
#> $count
#> [1] 1336 3001  554 2074 3035
#> 

# With custom sketch parameters for higher accuracy
result_high_acc <- ob_categorical_sketch(
  feature = feature,
  target = target,
  min_bins = 3,
  max_bins = 7,
  sketch_width = 4000,
  sketch_depth = 7
)

# Handling missing values
feature_with_na <- feature
feature_with_na[sample(length(feature_with_na), 200)] <- NA
result_na <- ob_categorical_sketch(feature_with_na, target)
```
