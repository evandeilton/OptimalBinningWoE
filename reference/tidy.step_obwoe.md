# Tidy Method for step_obwoe

Returns a tibble with information about the binning transformation. For
trained steps, returns one row per bin per feature, including bin
labels, WoE values, and IV contributions. For untrained steps, returns a
placeholder tibble.

## Usage

``` r
# S3 method for class 'step_obwoe'
tidy(x, ...)
```

## Arguments

- x:

  A step_obwoe object.

- ...:

  Not used.

## Value

A tibble with columns:

- terms:

  Character. Feature name.

- bin:

  Character. Bin label or interval.

- woe:

  Numeric. Weight of Evidence value for the bin.

- iv:

  Numeric. Information Value contribution of the bin, as fitted by
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md);
  its sum over a feature's bins is the feature's total IV. For a
  multinomial outcome `woe` and `iv` are matrix columns with one column
  per class.

- is_na_bin:

  Logical. `TRUE` for the missing-value bin.

- is_special_bin:

  Logical. `TRUE` for a special-value bin (see `special_values` in
  [`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md)).

- event_level:

  Character. Label of the outcome value treated as the event (`"1"` for
  a numeric 0/1 outcome); `NA` for a multinomial outcome, for an
  untrained step and for steps prepped without this record.

- id:

  Character. Step identifier.
