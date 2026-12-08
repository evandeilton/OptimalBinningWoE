# Gains Table Statistics for Credit Risk Scorecard Evaluation

Computes a comprehensive gains table (also known as a lift table or
decile analysis) for evaluating the discriminatory power of credit
scoring models and optimal binning transformations. The gains table is a
fundamental tool in credit risk management for model validation, cutoff
selection, and regulatory reporting (Basel II/III, IFRS 9).

This function accepts three types of input:

1.  An `"obwoe"` object from
    [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
    (uses stored binning)

2.  A `data.frame` from
    [`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
    (uses bin/WoE columns)

3.  Any `data.frame` with a grouping variable (e.g., score deciles)

For an `"obwoe"` object the counts, WoE, IV and total IV are the fitted
values (see
[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md),
section "Weight of evidence and information value"), so
`metrics$total_iv` equals `summary(obj)` and
[`obwoe_select`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_select.md).
Objects whose results lack `is_na_bin` report their stored `woe`, `iv`
and total IV. Only binary targets are supported: a feature fitted on a
multinomial target is an error.

For a `data.frame`, the table's WoE and IV (and the total IV) are
computed from the event and non-event counts of the groups in `obj` by
the same formula, with smoothing `woe_smoothing` (\\a\\) and \\J\\ the
number of groups: \\p_j = (n\_{j,1} + a) / (N_1 + a J)\\, \\q_j =
(n\_{j,0} + a) / (N_0 + a J)\\, \\WoE_j = \ln(p_j / q_j)\\, \\IV_j =
(p_j - q_j) WoE_j\\. Grouping the training rows by the `<feature>_bin`
column of
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
therefore reproduces the fitted WoE, IV and total IV when the model was
fitted with the same smoothing; on other data they are that sample's own
WoE and IV, not the fitted ones.

## Usage

``` r
obwoe_gains(
  obj,
  target = NULL,
  feature = NULL,
  use_column = c("auto", "bin", "woe", "direct"),
  sort_by = c("id", "woe", "event_rate", "bin"),
  n_groups = NULL,
  woe_smoothing = 0.5
)
```

## Arguments

- obj:

  Input object: an `"obwoe"` object, a `data.frame` from
  [`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md),
  or any `data.frame` containing a grouping variable and target values.

- target:

  Integer vector of binary target values (0/1) or the name of the target
  column in `obj`. Required for `data.frame` inputs. For `"obwoe"`
  objects, the target is extracted automatically.

- feature:

  Character string specifying the feature/variable to analyze. For
  `"obwoe"` objects: defaults to the feature with highest IV. For
  `data.frame` objects: can be any column name representing groups
  (e.g., `"age_bin"`, `"age_woe"`, `"score_decile"`).

- use_column:

  Character string specifying which column type to use when `obj` is a
  `data.frame` from
  [`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md):

  `"bin"`

  :   Use the `<feature>_bin` column (default)

  `"woe"`

  :   Use the `<feature>_woe` column (groups by WoE values)

  `"auto"`

  :   Automatically detect: use `_bin` if available

  `"direct"`

  :   Use the `feature` column name directly (for any variable)

- sort_by:

  Character string specifying sort order for bins:

  `"id"`

  :   The bin order of the fit (default), with the missing-value bin
      last. For a `data.frame`, the groups' natural order: factor
      levels, ascending value for a numeric column, alphabetical order
      otherwise.

  `"woe"`

  :   Descending WoE (highest risk first)

  `"event_rate"`

  :   Descending event rate

  `"bin"`

  :   The bins' natural (level) order if `obj` is a factor column,
      alphabetical order of the bin labels otherwise

  The order sets the rows of `table` and its cumulative columns; it does
  not affect `metrics`.

- n_groups:

  Integer. For continuous variables (e.g., scores), the number of groups
  (deciles) to create. Default is `NULL` (use existing groups). Set to
  10 for standard decile analysis.

- woe_smoothing:

  Non-negative number. Smoothing constant of the WoE and IV computed for
  a `data.frame`; default `0.5`, the default of
  [`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md).
  `0` gives the unsmoothed values, with `NA` WoE and IV (and `NA` total
  IV and metrics) for a group without events or non-events. Ignored for
  an `"obwoe"` object, whose fitted values are used.

## Value

An S3 object of class `"obwoe_gains"` containing:

- `table`:

  Data frame with 18 statistics per bin (see Details)

- `metrics`:

  Named list of global performance metrics:

  `ks`

  :   Kolmogorov-Smirnov statistic of the score (percent)

  `gini`

  :   Gini coefficient, \\100 (2 AUC - 1)\\ (percent)

  `auc`

  :   AUC of the score, where a larger score indicates a higher event
      rate (proportion); the score is the WoE for an `"obwoe"` object
      (see Details for a `data.frame`)

  `total_iv`

  :   Total Information Value

  `ks_bin`

  :   Bin where the maximum KS occurs, bins sorted by decreasing score

  `auc`, `gini`, `ks` and `ks_bin` are `NA` when the score of a
  non-empty bin is undefined (a WoE with `woe_smoothing = 0` and a bin
  lacking events or non-events) or the target has one class.

- `feature`:

  Feature/variable name analyzed

- `n_bins`:

  Number of bins/groups

- `n_obs`:

  Total observations

- `event_rate`:

  Overall event rate

## Details

### Gains Table Construction

The gains table is constructed by:

1.  Sorting observations by risk score or WoE (highest risk first)

2.  Grouping into bins (pre-defined or created via quantiles)

3.  Computing bin-level and cumulative statistics

The table enables assessment of model rank-ordering ability: a
well-calibrated model should show monotonically increasing event rates
as risk score increases.

### Bin-Level Statistics (18 metrics)

|  |  |  |
|----|----|----|
| **Column** | **Formula** | **Description** |
| `bin` | \- | Bin label or interval |
| `count` | \\n_i\\ | Total observations in bin |
| `count_pct` | \\n_i / N\\ | Proportion of total population |
| `pos_count` | \\n\_{i,1}\\ | Event count (Bad, target=1) |
| `neg_count` | \\n\_{i,0}\\ | Non-event count (Good, target=0) |
| `is_na_bin` | \- | `TRUE` for the missing-value bin |
| `is_special_bin` | \- | `TRUE` for a special-value bin |
| `pos_rate` | \\n\_{i,1} / n_i\\ | Event rate (Bad rate) in bin |
| `neg_rate` | \\n\_{i,0} / n_i\\ | Non-event rate (Good rate) |
| `pos_pct` | \\n\_{i,1} / N_1\\ | Distribution of events |
| `neg_pct` | \\n\_{i,0} / N_0\\ | Distribution of non-events |
| `odds` | \\n\_{i,1} / n\_{i,0}\\ | Odds of event |
| `log_odds` | \\\ln(\text{odds})\\ | Log-odds (logit) |
| `woe` | \\\ln(p_i / q_i)\\ | Weight of Evidence (fitted value) |
| `iv` | \\(p_i - q_i) \cdot WoE_i\\ | Information Value contribution (fitted value) |
| `cum_pos_pct` | \\\sum\_{j \le i} p_j\\ | Cumulative events captured |
| `cum_neg_pct` | \\\sum\_{j \le i} q_j\\ | Cumulative non-events |
| `ks` | \\\|F_1(i) - F_0(i)\|\\ | KS statistic at bin |
| `lift` | \\\text{pos\\rate} / \bar{p}\\ | Lift over random |
| `capture_rate` | \\cum\\pos\\pct\\ | Cumulative capture rate |

### Global Performance Metrics

The metrics describe a score that is constant within each bin, with a
larger score indicating a higher event rate. They are computed from the
bins sorted by decreasing score, the missing-value bin included; bins
with equal score are merged, so a tie between an event and a non-event
counts one half. The score is:

- for an `"obwoe"` object, the fitted WoE;

- for a `<feature>_bin` column, the deployed WoE of the bin, read from
  the `<feature>_woe` column of the same
  [`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
  output (an error if it is not constant within a bin). Without that
  column, the WoE computed from the counts of `obj`, which uses the
  sample's own labels: on data not used for fitting it ranks the bins by
  their observed event rate and overstates the AUC of the deployed
  score;

- for a numeric column (a score, or a `<feature>_woe` column), the value
  of the group;

- for quantile groups (`n_groups`) and ordered factors, the group order
  (`G01 < G02 < ...`, the order of the score);

- for character columns and unordered factors, which have no order of
  their own, the WoE of the group computed from its counts. This ranks
  the groups by their observed event rate, the most favorable order, so
  the AUC is an upper bound for any score on those groups.

A score where larger values mean a lower event rate, such as a credit
score where higher is safer, has an AUC below 0.5 and a negative Gini;
its discrimination is \\1 - AUC\\.

**Kolmogorov-Smirnov (KS) Statistic**: Maximum absolute difference
between cumulative distributions of events and non-events, accumulated
by decreasing score. The `ks` column of `table` follows the display
order instead.

\$\$KS = \max_i \|F_1(i) - F_0(i)\|\$\$

|              |                                     |
|--------------|-------------------------------------|
| **KS Range** | **Interpretation**                  |
| \< 20%       | Poor discrimination                 |
| 20-40%       | Acceptable                          |
| 40-60%       | Good                                |
| 60-75%       | Very good                           |
| \> 75%       | Excellent (verify for data leakage) |

**Area Under ROC Curve (AUC)**: AUC of the score, where a larger score
indicates a higher event rate: the probability that a randomly chosen
event has a larger score than a randomly chosen non-event, ties counted
one half. For an `"obwoe"` object it is the AUC of the WoE score. It
equals the trapezoidal area under the ROC curve of the bins sorted by
decreasing score and the Mann-Whitney statistic of the binned score on
the observations.

\$\$AUC = \frac{1}{N_1 N_0} \sum\_{i} n\_{i,1} \left( \sum\_{j : s_j \<
s_i} n\_{j,0} + \tfrac{1}{2} n\_{i,0} \right)\$\$

**Gini Coefficient**: \$\$Gini = 2 \times AUC - 1,\$\$ reported in
percent; negative when the score ranks events below non-events.

**Total Information Value (IV)**: For an `"obwoe"` object, the fitted
total IV (the sum of the `iv` column). For a `data.frame`, the sum of
the `iv` column computed from the grouped counts. See
[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
for interpretation guidelines.

### Use Cases

**Model Validation**: Verify rank-ordering (monotonic event rates) and
acceptable KS/Gini.

**Cutoff Selection**: Identify the bin where the model provides optimal
separation for business rules (e.g., auto-approve above score X).

**Population Stability**: Compare gains tables over time to detect model
drift.

**Regulatory Reporting**: Generate metrics required by Basel II/III and
IFRS 9 frameworks.

## References

Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
Intelligent Credit Scoring. *John Wiley & Sons*.
[doi:10.1002/9781119201731](https://doi.org/10.1002/9781119201731)

Thomas, L. C., Edelman, D. B., & Crook, J. N. (2002). Credit Scoring and
Its Applications. *SIAM Monographs on Mathematical Modeling and
Computation*.
[doi:10.1137/1.9780898718317](https://doi.org/10.1137/1.9780898718317)

Anderson, R. (2007). The Credit Scoring Toolkit: Theory and Practice for
Retail Credit Risk Management. *Oxford University Press*.

Hand, D. J., & Henley, W. E. (1997). Statistical Classification Methods
in Consumer Credit Scoring: A Review. *Journal of the Royal Statistical
Society: Series A*, 160(3), 523-541.
[doi:10.1111/j.1467-985X.1997.00078.x](https://doi.org/10.1111/j.1467-985X.1997.00078.x)

## See also

[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
for optimal binning,
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
for scoring new data,
[`plot.obwoe_gains`](https://evandeilton.github.io/OptimalBinningWoE/reference/plot.obwoe_gains.md)
for visualization (cumulative gains, KS, lift).

## Examples

``` r
# \donttest{
# =============================================================================
# Example 1: From obwoe Object (Standard Usage)
# =============================================================================
set.seed(42)
n <- 1000
df <- data.frame(
  age = rnorm(n, 40, 15),
  income = exp(rnorm(n, 10, 0.8)),
  score = rnorm(n, 600, 100),
  target = rbinom(n, 1, 0.15)
)

model <- obwoe(df, target = "target")
gains <- obwoe_gains(model, feature = "age")
print(gains)
#> Gains Table: age 
#> ================================================== 
#> 
#> Observations: 1000  |  Bins: 4
#> Total IV: 0.0203
#> 
#> Performance Metrics:
#>   KS Statistic: 5.47%
#>   Gini Coefficient: 6.76%
#>   AUC: 0.5338
#> 
#>                                  bin count pos_rate     woe     iv cum_pos_pct
#>              (-Inf;37.6996316400753]   450   14.00% -0.1308 0.0073       40.4%
#>  (37.6996316400753;59.2371379468396]   450   16.22%  0.0416 0.0008       87.2%
#>  (59.2371379468396;62.9992073824344]    50   20.00%  0.3280 0.0061       93.6%
#>              (62.9992073824344;+Inf]    50   20.00%  0.3280 0.0061      100.0%
#>    ks lift
#>  5.5% 0.90
#>  3.3% 1.04
#>  1.7% 1.28
#>  0.0% 1.28

# Access metrics
cat("KS:", gains$metrics$ks, "%\n")
#> KS: 5.468465 %
cat("Gini:", gains$metrics$gini, "%\n")
#> Gini: 6.759631 %

# =============================================================================
# Example 2: From obwoe_apply Output - Using Bin Column
# =============================================================================
scored <- obwoe_apply(df, model)

# Default: uses age_bin column
gains_bin <- obwoe_gains(scored,
  target = df$target, feature = "age",
  use_column = "bin"
)

# =============================================================================
# Example 3: From obwoe_apply Output - Using WoE Column
# =============================================================================
# Group by WoE values (continuous analysis)
gains_woe <- obwoe_gains(scored,
  target = df$target, feature = "age",
  use_column = "woe", n_groups = 5
)

# =============================================================================
# Example 4: Any Variable - Score Decile Analysis
# =============================================================================
# Create score deciles manually
df$score_decile <- cut(df$score,
  breaks = quantile(df$score, probs = seq(0, 1, 0.1)),
  include.lowest = TRUE, labels = 1:10
)

# Analyze score deciles directly
gains_score <- obwoe_gains(df,
  target = "target", feature = "score_decile",
  use_column = "direct"
)
print(gains_score)
#> Gains Table: score_decile 
#> ================================================== 
#> 
#> Observations: 1000  |  Bins: 10
#> Total IV: 0.0489
#> 
#> Performance Metrics:
#>   KS Statistic: 9.57%
#>   Gini Coefficient: 12.76%
#>   AUC: 0.5638
#> 
#>  bin count pos_rate     woe     iv cum_pos_pct   ks lift
#>    1   100   15.00% -0.0450 0.0002        9.6% 0.5% 0.96
#>    2   100   15.00% -0.0450 0.0002       19.2% 0.9% 0.96
#>    3   100   14.00% -0.1233 0.0015       28.2% 2.1% 0.90
#>    4   100   19.00%  0.2325 0.0058       40.4% 0.5% 1.22
#>    5   100   13.00% -0.2063 0.0040       48.7% 1.5% 0.83
#>    6   100   21.00%  0.3550 0.0142       62.2% 2.6% 1.35
#>    7   100   19.00%  0.2325 0.0058       74.4% 5.2% 1.22
#>    8   100   11.00% -0.3892 0.0132       81.4% 1.7% 0.71
#>    9   100   13.00% -0.2063 0.0040       89.7% 0.3% 0.83
#>   10   100   16.00%  0.0293 0.0001      100.0% 0.0% 1.03

# =============================================================================
# Example 5: Automatic Decile Creation
# =============================================================================
# Use n_groups to automatically create quantile groups
gains_auto <- obwoe_gains(df,
  target = "target", feature = "score",
  use_column = "direct", n_groups = 10
)
# }
```
