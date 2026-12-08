# Score New Data With a Fitted Scorecard

Applies a fitted scorecard to new data. Reads only the binning, the
coefficients and the scaling — never the raw fitted model — so a
scorecard saved with [`saveRDS()`](https://rdrr.io/r/base/readRDS.html)
keeps scoring after the engine's package is gone.

## Usage

``` r
# S3 method for class 'obwoe_scorecard'
predict(
  object,
  new_data,
  type = c("score", "card", "link", "prob", "woe"),
  ...
)
```

## Arguments

- object:

  An `"obwoe_scorecard"` object.

- new_data:

  A `data.frame` carrying the model's variables.

- type:

  One of `"score"` (default), `"card"` (the sum of the integer points,
  i.e. what the deployed table gives), `"link"` (log-odds of the event),
  `"prob"` or `"woe"`.

- ...:

  Ignored.

## Value

A numeric vector, or a `data.frame` when `type = "woe"`.

## See also

[`obwoe_scorecard`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_scorecard.md)

## Examples

``` r
# \donttest{
german <- read.csv(
  gzfile(system.file("extdata", "germancredit.csv.gz",
    package = "OptimalBinningWoE"
  )),
  stringsAsFactors = FALSE
)
german$default <- 1L - german$credit_risk
german$credit_risk <- NULL

sc <- obwoe_scorecard(german, target = "default", seed = 1)
#> Warning: 6 feature(s) do not meet the binning constraints (see summary columns min_bin_pct, n_bins_below_cutoff, monotonic, constraints_met; control.obwoe(enforce_constraints = TRUE) merges bins below bin_cutoff): credit_history, savings, other_debtors, other_installment_plans, job, foreign_worker.
#> Warning: 210 events for 15 variables (14.0 per variable): below the 20-events-per-variable rule of thumb, so the coefficients are unstable.
summary(predict(sc, german))
#>    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
#>   397.9   493.8   519.2   519.7   546.4   632.4 
# }
```
