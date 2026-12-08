# Apply Weight of Evidence Transformations to New Data

Applies the binning and Weight of Evidence (WoE) transformations learned
by
[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
to new data. This is the scoring function for deploying WoE-based models
in production. For each feature, the function assigns observations to
bins and maps them to their corresponding WoE values.

## Usage

``` r
obwoe_apply(
  data,
  obj,
  suffix_bin = "_bin",
  suffix_woe = "_woe",
  keep_original = TRUE,
  na_woe = 0,
  unseen_woe = 0
)
```

## Arguments

- data:

  A `data.frame` containing the features to transform. Must include all
  features present in the `obj` results. The target column is optional;
  if present, it will be included in the output.

- obj:

  An object of class `"obwoe"` returned by
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md).

- suffix_bin:

  Character string suffix for bin columns. Default is `"_bin"`.

- suffix_woe:

  Character string suffix for WoE columns. Default is `"_woe"`.

- keep_original:

  Logical. If `TRUE` (default), include the original feature columns in
  the output. If `FALSE`, only bin and WoE columns are returned.

- na_woe:

  Numeric value given to a missing value (`NA`, and the level `"NA"` of
  a categorical feature) of a feature that has no missing-value bin.
  Default is 0. A warning reports the features and the number of rows
  scored this way. Features fitted with missing values have a bin
  labeled `"NA"`, and missing values get its WoE.

- unseen_woe:

  Numeric value given to a category that is in no fitted bin (a level
  not seen at fit time) when the feature has no bin holding the pooled
  rare levels. Default is 0. When that bin exists (see `min_level_count`
  in
  [`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md)),
  unseen and pooled levels get its WoE. For a fitted object without the
  `is_na_bin` column, unseen categories get `na_woe`.

## Value

A `data.frame` containing:

- `target`:

  The target column (if present in `data`)

- `<feature>`:

  Original feature values (if `keep_original = TRUE`)

- `<feature>_bin`:

  Assigned bin label for each observation

- `<feature>_woe`:

  Weight of Evidence value for the assigned bin

## Details

### Bin Assignment Logic

**Numerical Features**: Observations are assigned to bins based on
cutpoints stored in the `obwoe` object, with intervals \\(a_i,
a\_{i+1}\]\\ where \\a_0 = -\infty\\ and \\a_k = +\infty\\. A value
equal to the code of a special-value bin (see `special_values` in
[`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md))
is assigned to that bin instead.

**Categorical Features**: Categories are matched directly to bin labels.
A category in no bin (a level pooled at fit time or one never seen) is
assigned to the bin that holds the pooled label `"(other)"` when there
is one, and gets `unseen_woe` with bin `NA` otherwise.

**Missing values**: `NA` (and `NaN`; for categorical features also the
level `"NA"`) is assigned to the missing-value bin, labeled `"NA"`, when
the feature had missing values at fit time, and gets `na_woe` with bin
`NA` otherwise.
[`step_obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md)
follows the same rules, and so does
[`obwoe_sql`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md)
for `NULL`: in a database a floating-point `NaN` is not `NULL`, so it
reaches the missing-value bin only where the database stores it as
`NULL` (as SQLite does). Convert `NaN` to `NULL` before scoring
elsewhere.

For a fitted object without the `is_na_bin` column, a missing value goes
to a trailing numerical bin labeled `"NA"`, or to the first categorical
bin holding `"NA"`, `"Missing"` or `""`, and gets `na_woe` when there is
none.

### Production Deployment

For production scoring, it is recommended to:

1.  Train the binning model using
    [`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
    on the training set

2.  Save the fitted object with
    [`saveRDS()`](https://rdrr.io/r/base/readRDS.html)

3.  Load and apply using `obwoe_apply()` on new data

The WoE-transformed features can be used directly as inputs to logistic
regression or other linear models, enabling interpretable credit
scorecards.

## References

Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
Intelligent Credit Scoring. *John Wiley & Sons*.
[doi:10.1002/9781119201731](https://doi.org/10.1002/9781119201731)

## See also

[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
for fitting the binning model,
[`summary.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/summary.obwoe.md)
for model diagnostics.

## Examples

``` r
# \donttest{
# =============================================================================
# Example 1: Basic Usage - Train and Apply
# =============================================================================
set.seed(42)
n <- 1000

# Training data
train_df <- data.frame(
  age = rnorm(n, 40, 15),
  income = exp(rnorm(n, 10, 0.8)),
  education = sample(c("HS", "BA", "MA", "PhD"), n, replace = TRUE),
  target = rbinom(n, 1, 0.15)
)

# Fit binning model
model <- obwoe(train_df, target = "target")

# New data for scoring (could be validation/test set)
new_df <- data.frame(
  age = c(25, 45, 65),
  income = c(20000, 50000, 80000),
  education = c("HS", "MA", "PhD")
)

# Apply transformations
scored <- obwoe_apply(new_df, model)
print(scored)
#>   age                             age_bin     age_woe income
#> 1  25             (-Inf;39.8024844557176] -0.08274456  20000
#> 2  45 (41.3474932986862;52.3611094552282]  0.02974065  50000
#> 3  65             (52.3611094552282;+Inf]  0.13848583  80000
#>                            income_bin  income_woe education education_bin
#> 1 (8069.32981626715;61783.8440342189] -0.04351864        HS            HS
#> 2 (8069.32981626715;61783.8440342189] -0.04351864        MA            MA
#> 3             (61783.8440342189;+Inf] -0.02975203       PhD           PhD
#>   education_woe
#> 1   -0.42333626
#> 2   -0.09119267
#> 3    0.19848663

# Use WoE features for downstream modeling
woe_cols <- grep("_woe$", names(scored), value = TRUE)
print(woe_cols)
#> [1] "age_woe"       "income_woe"    "education_woe"

# =============================================================================
# Example 2: Without Original Features
# =============================================================================

scored_compact <- obwoe_apply(new_df, model, keep_original = FALSE)
print(scored_compact)
#>                               age_bin     age_woe
#> 1             (-Inf;39.8024844557176] -0.08274456
#> 2 (41.3474932986862;52.3611094552282]  0.02974065
#> 3             (52.3611094552282;+Inf]  0.13848583
#>                            income_bin  income_woe education_bin education_woe
#> 1 (8069.32981626715;61783.8440342189] -0.04351864            HS   -0.42333626
#> 2 (8069.32981626715;61783.8440342189] -0.04351864            MA   -0.09119267
#> 3             (61783.8440342189;+Inf] -0.02975203           PhD    0.19848663
# }
```
