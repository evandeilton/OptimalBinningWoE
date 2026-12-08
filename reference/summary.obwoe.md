# Summary Method for obwoe Objects

Generates comprehensive summary statistics for optimal binning results,
including predictive power classification based on established IV
thresholds (Siddiqi, 2006), aggregate metrics, and feature-level
diagnostics.

## Usage

``` r
# S3 method for class 'obwoe'
summary(object, sort_by = "iv", decreasing = TRUE, ...)
```

## Arguments

- object:

  An object of class `"obwoe"`.

- sort_by:

  Character string specifying the column to sort by. Options: `"iv"`
  (default), `"n_bins"`, `"feature"`.

- decreasing:

  Logical. Sort in decreasing order? Default is `TRUE` for IV, `FALSE`
  for feature names.

- ...:

  Ignored.

## Value

An S3 object of class `"summary.obwoe"` containing:

- `feature_summary`:

  Data frame with per-feature statistics including IV classification
  (Unpredictive/Weak/Medium/Strong/Suspicious; Undefined for a missing
  IV of a successful feature, Error for a failed feature)

- `aggregate`:

  Named list of aggregate statistics:

  `n_features`

  :   Total features processed

  `n_successful`

  :   Features without errors

  `n_errors`

  :   Features with errors

  `n_undefined_iv`

  :   Successful features whose IV is undefined (`woe_smoothing = 0`
      with a bin lacking events or non-events)

  `total_iv_sum`

  :   Sum of the defined feature IVs

  `mean_iv`

  :   Mean of the defined feature IVs

  `median_iv`

  :   Median of the defined feature IVs

  `mean_bins`

  :   Mean number of bins

  `iv_range`

  :   Min and max IV values

- `iv_distribution`:

  Table of IV classification counts

- `target`:

  Target column name

- `target_type`:

  Target type (binary/multinomial)

## Details

### IV Classification Thresholds

Features are classified with the usual rule-of-thumb IV bands. The
cut-offs 0.02, 0.10 and 0.30 are usually credited to Siddiqi (2006); the
top band is a common extension:

|                    |              |
|--------------------|--------------|
| **Classification** | **IV Range** |
| Unpredictive       | \< 0.02      |
| Weak               | 0.02 - 0.10  |
| Medium             | 0.10 - 0.30  |
| Strong             | 0.30 - 0.50  |
| Suspicious         | \>= 0.50     |

Features with an IV of 0.50 or more should be examined for data leakage
or overfitting.

## References

Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
Intelligent Credit Scoring. *John Wiley & Sons*.
[doi:10.1002/9781119201731](https://doi.org/10.1002/9781119201731)

## See also

[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
for the main binning function,
[`print.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/print.obwoe.md),
[`plot.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/plot.obwoe.md).

## Examples

``` r
# \donttest{
set.seed(42)
df <- data.frame(
  x1 = rnorm(500), x2 = rnorm(500), x3 = rnorm(500),
  target = rbinom(500, 1, 0.2)
)
result <- obwoe(df, target = "target")
summary(result)
#> Summary: Optimal Binning Weight of Evidence
#> ============================================
#> 
#> Target: target ( binary )
#> 
#> Aggregate Statistics:
#>   Features: 3 total, 3 successful, 0 errors
#>   Total IV: 0.0908
#>   Mean IV: 0.0303 (SD: 0.0394)
#>   Median IV: 0.0134
#>   IV Range: [0.0021, 0.0753]
#>   Mean Bins: 5.0
#> 
#> IV Classification (Siddiqi, 2006):
#>   Unpredictive: 2 features
#>   Weak        : 1 features
#> 
#> Feature Details:
#>  feature      type n_bins    total_iv     iv_class
#>       x3 numerical      5 0.075345201         Weak
#>       x1 numerical      5 0.013377673 Unpredictive
#>       x2 numerical      5 0.002066363 Unpredictive
# }
```
