# Internal Constructor for step_obwoe

Creates a new step_obwoe object. This is an internal function and should
not be called directly by users.

## Usage

``` r
step_obwoe_new(
  terms,
  role,
  trained,
  outcome,
  algorithm,
  min_bins,
  max_bins,
  bin_cutoff,
  output,
  suffix_woe,
  suffix_bin,
  na_woe,
  control,
  binning_results,
  skip,
  id,
  event_level = "second",
  event_label = NULL,
  monotonic_trend = "engine",
  algorithm_args = list(),
  unseen_woe = 0
)
```

## Arguments

- terms:

  A list of quosures specifying the variables to transform.

- role:

  For variables created by this step, what role should they have?

  Default is `"predictor"`.

- trained:

  A logical indicating whether the step has been trained (fitted). This
  should not be set manually.

- outcome:

  A character string specifying the name of the binary response
  variable. This argument is **required** as all binning algorithms are
  supervised. The outcome must exist in the training data provided to
  [`prep()`](https://recipes.tidymodels.org/reference/prep.html). It is
  coded as in
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md):
  numeric `0`/`1` (event `1`), or a factor, character or logical vector
  with two values (event chosen by `event_level`). Character values are
  ordered as `sort(unique(outcome))`; logical values as `FALSE`, `TRUE`.
  Other numeric codings (such as `1`/`2`) are an error at
  [`prep()`](https://recipes.tidymodels.org/reference/prep.html), and so
  is an outcome with three or more classes:
  [`bake()`](https://recipes.tidymodels.org/reference/bake.html) writes
  one WoE column per variable, while a multinomial outcome has one WoE
  per class (use
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
  and
  [`obwoe_sql`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md)
  with `class_index` for those). The event level is not announced during
  [`prep()`](https://recipes.tidymodels.org/reference/prep.html);
  [`tidy()`](https://generics.r-lib.org/reference/tidy.html) reports it
  in the column `event_level`.

- algorithm:

  Character string specifying the binning algorithm to use. Use `"auto"`
  (default) for automatic selection based on target type: `"jedi"` for
  binary targets, `"jedi_mwoe"` for multinomial.

  Available algorithms are organized by supported feature types:

  **Universal (numerical and categorical):** `"auto"`, `"jedi"`,
  `"jedi_mwoe"`, `"cm"`, `"dp"`, `"dmiv"`, `"fetb"`, `"mob"`, `"orbe"`,
  `"sketch"`, `"udt"`

  **Numerical only:** `"bb"`, `"ewb"`, `"fast_mdlp"`, `"ir"`, `"kmb"`,
  `"ldb"`, `"lpdb"`, `"mblp"`, `"mdlp"`, `"mrblp"`, `"oslp"`, `"ubsd"`

  **Categorical only:** `"gmb"`, `"ivb"`, `"mba"`, `"milp"`, `"sab"`,
  `"sblp"`, `"swb"`

  This parameter is tunable with `tune()`.

- min_bins:

  Integer specifying the minimum number of bins to create. Must be at
  least 2. Default is 2. This parameter is tunable with `tune()`.

- max_bins:

  Integer specifying the maximum number of bins to create. Must be
  greater than or equal to `min_bins`. Default is 7, as in
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md).
  This parameter is tunable with `tune()`.

- bin_cutoff:

  Numeric value between 0 and 1 (exclusive) specifying the minimum
  proportion of the non-missing observations that each bin should
  contain. Engines aim for it in their own ways;
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
  reports bins below it and merges them when
  `control = list(enforce_constraints = TRUE)`. This serves as a
  regularization mechanism to prevent overfitting and ensure statistical
  stability of WoE estimates. Default is 0.05 (5%). This parameter is
  tunable with `tune()`.

- output:

  Character string specifying the transformation output format:

  `"woe"`

  :   Replaces the original variable with WoE values (default). This is
      the standard choice for logistic regression scorecards.

  `"bin"`

  :   Replaces the original variable with bin labels (character). Useful
      for tree-based models or exploratory analysis.

  `"both"`

  :   Keeps the original column and adds two new columns with suffixes
      `_woe` and `_bin`. Useful for model comparison or for tracing each
      score back to its bin.

- suffix_woe:

  Character string suffix appended to create WoE column names when
  `output = "both"`. Default is `"_woe"`.

- suffix_bin:

  Character string suffix appended to create bin column names when
  `output = "both"`. Default is `"_bin"`.

- na_woe:

  Numeric value given during
  [`bake()`](https://recipes.tidymodels.org/reference/bake.html) to a
  missing value of a variable that had no missing values in training,
  and so has no missing-value bin. Default is 0, which represents
  neutral evidence (neither good nor bad).
  [`bake()`](https://recipes.tidymodels.org/reference/bake.html) warns
  when it uses it.

- control:

  A named list of additional control parameters passed to
  [`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md).
  These provide fine-grained control over algorithm behavior such as
  convergence thresholds and maximum pre-bins. Parameters specified
  directly in
  [`step_obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md)
  (e.g., `bin_cutoff`) take precedence over values in this list. A
  `special_values` list names selected numerical variables; naming
  another variable is an error at
  [`prep()`](https://recipes.tidymodels.org/reference/prep.html).

- binning_results:

  Internal storage for fitted binning models after
  [`prep()`](https://recipes.tidymodels.org/reference/prep.html). Do not
  set manually.

- skip:

  Logical. Should this step be skipped when
  [`bake()`](https://recipes.tidymodels.org/reference/bake.html) is
  called on new data? Default is `FALSE`. Setting to `TRUE` is rarely
  needed for WoE transformations but may be useful in specialized
  workflows.

- id:

  A unique character string to identify this step. If not provided, a
  random identifier is generated.

- event_level:

  Which of the two ordered values of a factor, character or logical
  binary outcome is the event: `"second"` (default) or `"first"`.
  Ignored for numeric `0`/`1` and multinomial outcomes. See
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md).

- event_label:

  Label of the event resolved at
  [`prep()`](https://recipes.tidymodels.org/reference/prep.html), or
  `NULL` before it.

- monotonic_trend:

  Character string passed to
  [`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md)`(monotonic_trend = )`:
  `"engine"` (default), `"auto"`, `"ascending"`, `"descending"`,
  `"none"`, `"peak"` or `"valley"`. A value set in `control` is used
  when this argument is `"engine"`; two different values other than
  `"engine"` are an error.
  [`prep()`](https://recipes.tidymodels.org/reference/prep.html) stops
  when the algorithm cannot honor the value for a selected variable. See
  the "Monotonic trend" section of
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md).
  Not tunable.

- algorithm_args:

  Named list of arguments of the engine function, forwarded by
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)`(algorithm_args = )`;
  see there for the rules. Not tunable.

- unseen_woe:

  Numeric value given during
  [`bake()`](https://recipes.tidymodels.org/reference/bake.html) to a
  category in no fitted bin when the variable has no bin holding the
  pooled rare levels. Default is 0.

## Value

A step_obwoe object.
