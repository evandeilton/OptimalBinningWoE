# Internal: Siddiqi Information Value Strength Classification

Vectorized classification of Information Value into the strength bands
popularized by Siddiqi (2006). Shared by
[`summary.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/summary.obwoe.md)
and
[`obwoe_select`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_select.md)
so both report identical labels.

## Usage

``` r
.ob_iv_class(iv, error = is.na(iv))
```

## Arguments

- iv:

  Numeric vector of total Information Values.

- error:

  Logical vector: did the binning of the feature fail? A missing or
  infinite IV is `"Error"` for a failed feature and `"Undefined"`
  otherwise (`woe_smoothing = 0` with a bin lacking events or
  non-events).

## Value

A factor with levels `"Unpredictive"`, `"Weak"`, `"Medium"`, `"Strong"`,
`"Suspicious"`, `"Undefined"`, `"Error"`.
