# Binning Algorithm Parameter

A qualitative tuning parameter for selecting the optimal binning
algorithm in
[`step_obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md).

## Usage

``` r
obwoe_algorithm(values = NULL, outcome_type = c("binary", "multinomial"))
```

## Arguments

- values:

  A character vector of algorithm names to include in the parameter
  space. If `NULL` (default), the set is chosen by `outcome_type`.

- outcome_type:

  Outcome the step is tuned for, used only when `values` is `NULL`:
  `"binary"` (default) gives `"auto"` and every algorithm id except
  `"jedi_mwoe"`, which requires three or more classes, and `"oslp"` (see
  Details); `"multinomial"` gives `"auto"` and the ids that support a
  multinomial target (`"jedi_mwoe"`).
  [`step_obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md)
  supports binary outcomes only, so the multinomial set is for tuning
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
  fits outside a recipe, for example in a resampling loop written by the
  user.

## Value

A `dials` qualitative parameter object.

## Details

The algorithms are organized into three groups:

**Universal** (support both numerical and categorical features):
`"auto"`, `"jedi"`, `"jedi_mwoe"`, `"cm"`, `"dp"`, `"dmiv"`, `"fetb"`,
`"mob"`, `"orbe"`, `"sketch"`, `"udt"`

**Numerical only**: `"bb"`, `"ewb"`, `"fast_mdlp"`, `"ir"`, `"kmb"`,
`"ldb"`, `"lpdb"`, `"mblp"`, `"mdlp"`, `"mrblp"`, `"oslp"`, `"ubsd"`

**Categorical only**: `"gmb"`, `"ivb"`, `"mba"`, `"milp"`, `"sab"`,
`"sblp"`, `"swb"`

The default binary set leaves out `"oslp"`: it is a greedy merging
heuristic close to `"mrblp"` whose pre-binning at quantiles of the
distinct values can give bins of very unequal size (see
[`ob_numerical_oslp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_oslp.md)).
It stays valid when passed in `values`.

When tuning with mixed feature types, consider restricting `values` to
universal algorithms only.

## See also

[`step_obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md),
[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)

## Examples

``` r
# Default set for a binary outcome
obwoe_algorithm()
#> Binning Algorithm (qualitative)
#> 28 possible values include:
#> 'auto', 'jedi', 'cm', 'dp', 'dmiv', 'fetb', 'mob', 'orbe', 'sketch', 'udt',
#> 'gmb', 'ivb', 'mba', 'milp', 'sab', 'sblp', 'swb', 'bb', …, 'mrblp', and 'ubsd'

# Multinomial outcome
obwoe_algorithm(outcome_type = "multinomial")
#> Binning Algorithm (qualitative)
#> 2 possible values include:
#> 'auto' and 'jedi_mwoe'

# Restrict to universal algorithms for mixed data
obwoe_algorithm(values = c("jedi", "mob", "dp", "cm"))
#> Binning Algorithm (qualitative)
#> 4 possible values include:
#> 'jedi', 'mob', 'dp', and 'cm'

# Numerical-only algorithms
obwoe_algorithm(values = c("mdlp", "fast_mdlp", "ewb", "ir"))
#> Binning Algorithm (qualitative)
#> 4 possible values include:
#> 'mdlp', 'fast_mdlp', 'ewb', and 'ir'
```
