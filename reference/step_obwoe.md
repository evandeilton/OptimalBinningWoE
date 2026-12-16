# Optimal Binning and WoE Transformation Step

`step_obwoe()` creates a *specification* of a recipe step that
discretizes predictor variables using one of 29 state-of-the-art optimal
binning algorithms and transforms them into Weight of Evidence (WoE)
values. This step fully integrates the **OptimalBinningWoE** package
into the `tidymodels` framework, supporting supervised discretization
for binary classification targets with extensive hyperparameter tuning
capabilities.

## Usage

``` r
step_obwoe(
  recipe,
  ...,
  role = "predictor",
  trained = FALSE,
  outcome = NULL,
  event_level = c("second", "first"),
  algorithm = "auto",
  min_bins = 2L,
  max_bins = 7L,
  bin_cutoff = 0.05,
  output = c("woe", "bin", "both"),
  suffix_woe = "_woe",
  suffix_bin = "_bin",
  na_woe = 0,
  unseen_woe = 0,
  control = list(),
  monotonic_trend = "engine",
  algorithm_args = list(),
  binning_results = NULL,
  skip = FALSE,
  id = recipes::rand_id("obwoe")
)
```

## Arguments

- recipe:

  A recipe object. The step will be added to the sequence of operations
  for this recipe.

- ...:

  One or more selector functions to choose variables for this step. See
  [`selections`](https://recipes.tidymodels.org/reference/selections.html)
  for available selectors. Common choices include
  [`all_predictors()`](https://recipes.tidymodels.org/reference/has_role.html),
  [`all_numeric_predictors()`](https://recipes.tidymodels.org/reference/has_role.html),
  or
  [`all_nominal_predictors()`](https://recipes.tidymodels.org/reference/has_role.html).
  Ensure the selected variables are compatible with the chosen
  `algorithm` (e.g., do not apply `"mdlp"` to categorical data).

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

- event_level:

  Which of the two ordered values of a factor, character or logical
  binary outcome is the event: `"second"` (default) or `"first"`.
  Ignored for numeric `0`/`1` and multinomial outcomes. See
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md).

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

- unseen_woe:

  Numeric value given during
  [`bake()`](https://recipes.tidymodels.org/reference/bake.html) to a
  category in no fitted bin when the variable has no bin holding the
  pooled rare levels. Default is 0.

- control:

  A named list of additional control parameters passed to
  [`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md).
  These provide fine-grained control over algorithm behavior such as
  convergence thresholds and maximum pre-bins. Parameters specified
  directly in `step_obwoe()` (e.g., `bin_cutoff`) take precedence over
  values in this list. A `special_values` list names selected numerical
  variables; naming another variable is an error at
  [`prep()`](https://recipes.tidymodels.org/reference/prep.html).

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

## Value

An updated `recipe` object with the new step appended.

## Details

### Weight of Evidence Transformation

Weight of Evidence (WoE) is a supervised encoding technique that
transforms categorical and continuous variables into a scale that
measures the predictive strength of each value or bin relative to the
target variable. For a bin \\i\\, the WoE is defined as:

\$\$WoE_i = \ln\left(\frac{\text{Distribution of
Events}\_i}{\text{Distribution of Non-Events}\_i}\right)\$\$

Positive WoE values indicate the bin has a higher proportion of events
(e.g., defaults) than the overall population, while negative values
indicate lower risk.

### Algorithm Selection Strategy

The `algorithm` parameter provides access to 29 binning algorithms:

- Use `algorithm = "auto"` (default) for automatic selection: `"jedi"`
  for binary targets, `"jedi_mwoe"` for multinomial.

- Use `algorithm = "mob"` (Monotonic Optimal Binning) when monotonic WoE
  trends are required for regulatory compliance (Basel/IFRS 9).

- Use `algorithm = "mdlp"` for entropy-based discretization of numerical
  variables (requires
  [`all_numeric_predictors()`](https://recipes.tidymodels.org/reference/has_role.html)).

- For an exact search over contiguous groups of ordered pre-bins, use an
  engine whose `exact_numerical` or `exact_categorical` column of
  [`obwoe_algorithms()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_algorithms.md)
  is `TRUE`: `"orbe"` or `"sketch"` for numerical variables; `"orbe"`,
  `"dp"`, `"ivb"`, `"sab"` or `"sblp"` for categorical variables.

A variable whose binning fails, for example an incompatible algorithm
(`"mdlp"` on a factor) or a variable with only missing values, is left
untransformed;
[`prep()`](https://recipes.tidymodels.org/reference/prep.html) names
every such variable and the reason in one warning,
`"Binning failed for <k> feature(s): ..."` (condition class
`"obwoe_binning_failed"`). Variables whose bins miss the binning
constraints are named in one warning as well (see "Binning constraints"
in
[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)).

### Handling New Data

During [`bake()`](https://recipes.tidymodels.org/reference/bake.html),
observations are mapped to bins learned during
[`prep()`](https://recipes.tidymodels.org/reference/prep.html):

- **Numerical variables**: Values are assigned to bins based on the
  learned cutpoints using interval notation. A value equal to the code
  of a special-value bin goes to that bin instead.

- **Categorical variables**: Categories are matched to their
  corresponding bins. Levels pooled at
  [`prep()`](https://recipes.tidymodels.org/reference/prep.html) (see
  `min_level_count` in
  [`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md))
  and categories not seen during training go to the bin holding the
  pooled label `"(other)"`, or receive `unseen_woe` when there is none.

- **Missing values**: `NA` (and the level `"NA"` of a categorical
  variable) goes to the missing-value bin, labeled `"NA"`, when the
  training data had missing values, and receives `na_woe` otherwise.

These are the rules of
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md).
Steps prepped without the `is_na_bin` column in their results give
`na_woe` to missing values and unseen categories.

### Tuning with tune

This step is fully compatible with the `tune` package. The following
parameters support `tune()`:

- `algorithm`: See
  [`obwoe_algorithm`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_algorithm.md).

- `min_bins`: See
  [`obwoe_min_bins`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_min_bins.md).

- `max_bins`: See
  [`obwoe_max_bins`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_max_bins.md).

- `bin_cutoff`: See
  [`obwoe_bin_cutoff`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_bin_cutoff.md).

### Case Weights

This step does not support case weights. All observations are treated
with equal weight during binning optimization.

## References

Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
Intelligent Credit Scoring. *John Wiley & Sons*.
[doi:10.1002/9781119201731](https://doi.org/10.1002/9781119201731)

Thomas, L. C., Edelman, D. B., & Crook, J. N. (2002). Credit Scoring and
Its Applications. *SIAM Monographs on Mathematical Modeling and
Computation*.
[doi:10.1137/1.9780898718317](https://doi.org/10.1137/1.9780898718317)

Navas-Palencia, G. (2020). Optimal binning: mathematical programming
formulation. *arXiv preprint* arXiv:2001.08025.
[doi:10.48550/arXiv.2001.08025](https://doi.org/10.48550/arXiv.2001.08025)

## See also

[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
for the underlying binning engine,
[`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md)
for advanced control parameters,
[`obwoe_algorithm`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_algorithm.md),
[`obwoe_min_bins`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_min_bins.md),
[`obwoe_max_bins`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_max_bins.md),
[`obwoe_bin_cutoff`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_bin_cutoff.md)
for tuning parameter definitions,
[`recipe`](https://recipes.tidymodels.org/reference/recipe.html),
[`prep`](https://recipes.tidymodels.org/reference/prep.html),
[`bake`](https://recipes.tidymodels.org/reference/bake.html) for the
tidymodels recipe framework.

## Examples

``` r
# \donttest{
library(recipes)
#> Loading required package: dplyr
#> 
#> Attaching package: ‘dplyr’
#> The following objects are masked from ‘package:stats’:
#> 
#>     filter, lag
#> The following objects are masked from ‘package:base’:
#> 
#>     intersect, setdiff, setequal, union
#> 
#> Attaching package: ‘recipes’
#> The following object is masked from ‘package:stats’:
#> 
#>     step

# Simulated credit data
set.seed(123)
credit_data <- data.frame(
  age = rnorm(500, 45, 12),
  income = exp(rnorm(500, 10, 0.6)),
  employment = sample(c("Employed", "Self-Employed", "Unemployed"),
    500,
    replace = TRUE, prob = c(0.7, 0.2, 0.1)
  ),
  education = factor(c("HighSchool", "Bachelor", "Master", "PhD")[
    sample(1:4, 500, replace = TRUE, prob = c(0.3, 0.4, 0.2, 0.1))
  ]),
  default = factor(rbinom(500, 1, 0.15),
    levels = c(0, 1),
    labels = c("No", "Yes")
  )
)

# Example 1: Basic usage with automatic algorithm selection
rec_basic <- recipe(default ~ ., data = credit_data) %>%
  step_obwoe(all_predictors(), outcome = "default")

rec_prepped <- prep(rec_basic)
baked_data <- bake(rec_prepped, new_data = NULL)
head(baked_data)
#> # A tibble: 6 × 5
#>      age  income employment education default
#>    <dbl>   <dbl>      <dbl>     <dbl> <fct>  
#> 1 0.0142 -0.128     0.00416   -0.0827 No     
#> 2 0.0142 -0.128     0.00416   -0.0938 Yes    
#> 3 0.467   0.218     0.00416   -0.0827 No     
#> 4 0.0142  0.218     0.00416   -0.0521 No     
#> 5 0.0142 -0.292     0.00416   -0.0938 No     
#> 6 0.467   0.0224    0.00416   -0.0938 No     

# View binning details
tidy(rec_prepped, number = 1)
#> # A tibble: 20 × 8
#>    terms      bin         woe      iv is_na_bin is_special_bin event_level id   
#>    <chr>      <chr>     <dbl>   <dbl> <lgl>     <lgl>          <chr>       <chr>
#>  1 age        (-Inf… -1.02    3.68e-2 FALSE     FALSE          Yes         obwo…
#>  2 age        (26.1… -1.02    3.68e-2 FALSE     FALSE          Yes         obwo…
#>  3 age        (30.1… -1.02    3.68e-2 FALSE     FALSE          Yes         obwo…
#>  4 age        (32.8… -1.02    3.68e-2 FALSE     FALSE          Yes         obwo…
#>  5 age        (36.3…  0.0142  1.10e-4 FALSE     FALSE          Yes         obwo…
#>  6 age        (53.2…  0.459   1.26e-2 FALSE     FALSE          Yes         obwo…
#>  7 age        (55.1…  0.467   5.10e-2 FALSE     FALSE          Yes         obwo…
#>  8 income     (-Inf… -0.292   1.15e-2 FALSE     FALSE          Yes         obwo…
#>  9 income     (1127… -0.128   4.69e-3 FALSE     FALSE          Yes         obwo…
#> 10 income     (2078…  0.0224  5.11e-5 FALSE     FALSE          Yes         obwo…
#> 11 income     (2400… -0.00572 6.51e-6 FALSE     FALSE          Yes         obwo…
#> 12 income     (3237…  0.218   1.02e-2 FALSE     FALSE          Yes         obwo…
#> 13 income     (5946…  0.465   1.30e-2 FALSE     FALSE          Yes         obwo…
#> 14 employment Self-… -0.0650  7.62e-4 FALSE     FALSE          Yes         obwo…
#> 15 employment Emplo…  0.00416 1.22e-5 FALSE     FALSE          Yes         obwo…
#> 16 employment Unemp…  0.0769  6.77e-4 FALSE     FALSE          Yes         obwo…
#> 17 education  HighS… -0.0938  2.50e-3 FALSE     FALSE          Yes         obwo…
#> 18 education  Master -0.0827  1.44e-3 FALSE     FALSE          Yes         obwo…
#> 19 education  Bache… -0.0521  1.02e-3 FALSE     FALSE          Yes         obwo…
#> 20 education  PhD     0.508   3.24e-2 FALSE     FALSE          Yes         obwo…

# Example 2: Numerical-only algorithm on numeric predictors
rec_mdlp <- recipe(default ~ age + income, data = credit_data) %>%
  step_obwoe(all_numeric_predictors(),
    outcome = "default",
    algorithm = "mdlp",
    min_bins = 3,
    max_bins = 6
  )

# Example 3: Output both bins and WoE
rec_both <- recipe(default ~ age, data = credit_data) %>%
  step_obwoe(age,
    outcome = "default",
    output = "both"
  )

baked_both <- bake(prep(rec_both), new_data = NULL)
names(baked_both)
#> [1] "age"     "age_woe" "age_bin" "default"
# Contains: default, age, age_woe, age_bin

# Example 4: Custom control parameters
rec_custom <- recipe(default ~ ., data = credit_data) %>%
  step_obwoe(all_predictors(),
    outcome = "default",
    algorithm = "mob",
    bin_cutoff = 0.03,
    control = list(
      max_n_prebins = 30,
      convergence_threshold = 1e-8
    )
  )

# Example 5: Tuning specification (for use with tune package)
# rec_tune <- recipe(default ~ ., data = credit_data) %>%
#   step_obwoe(all_predictors(),
#              outcome = "default",
#              algorithm = tune(),
#              min_bins = tune(),
#              max_bins = tune())
# }
```
