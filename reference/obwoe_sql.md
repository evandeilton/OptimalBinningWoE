# Generate SQL for a Fitted Optimal Binning

Translates a fitted binning into executable SQL so the Weight of
Evidence transformation can be applied directly inside a database, with
no round trip through R. Every optimized bin becomes one `WHEN` branch
of a `CASE` expression, reproducing the interval and category
assignments of
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
exactly. The package tests run the generated SQL in SQLite and DuckDB,
and through a `CASE` interpreter written in R, and compare the result
with
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md);
the other dialects are checked on the emitted text. For a scorecard from
[`obwoe_scorecard`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_scorecard.md)
it returns the scoring SQL instead: the integer points of every model
variable and their sum, the score.

## Usage

``` r
obwoe_sql(
  obj,
  table = "your_table",
  features = NULL,
  output = c("woe", "bin", "index", "both"),
  style = c("select", "case", "cte", "view"),
  dialect = c("ansi", "postgres", "mysql", "mariadb", "sqlserver", "oracle", "spark",
    "hive", "databricks", "bigquery", "snowflake", "redshift", "duckdb", "sqlite"),
  view_name = "woe_transform",
  keep_columns = NULL,
  suffix_woe = "_woe",
  suffix_bin = "_bin",
  na_value = 0,
  unseen_value = 0,
  null_to_na_bin = TRUE,
  na_categories = c("NA", "Missing", ""),
  explicit_bounds = TRUE,
  digits = NULL,
  quote_identifiers = c("auto", "always", "never"),
  indent = 4L,
  comment = TRUE,
  class_index = NULL,
  bin_separator = "%;%",
  trim_categories = FALSE,
  file = NULL
)
```

## Arguments

- obj:

  An object of class `"obwoe"` from
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md),
  a prepped
  [`step_obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md)
  step, a prepped recipes recipe containing one, or an
  `"obwoe_scorecard"` from
  [`obwoe_scorecard`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_scorecard.md)
  (see "Scorecards" in Details).

- table:

  Character string naming the source table. May be qualified
  (`"schema.table"`); each part is quoted independently. Required for
  every `style` except `"case"`.

- features:

  Character vector restricting which variables are exported. `NULL`
  (default) exports every successfully binned variable. This is the
  natural place to feed the output of
  [`obwoe_select`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_select.md),
  e.g. `features = sel$feature[sel$selected]`.

- output:

  Character string choosing what the `CASE` returns:

  `"woe"`

  :   The Weight of Evidence value (default).

  `"bin"`

  :   The bin label as a string literal.

  `"index"`

  :   The 1-based bin id.

  `"both"`

  :   Two expressions per feature: bin label and WoE.

- style:

  Character string choosing how the expressions are assembled:

  `"select"`

  :   A complete `SELECT ... FROM table` (default).

  `"case"`

  :   A named character vector of bare `CASE` expressions, one per
      generated column, with no aliases.

  `"cte"`

  :   The `SELECT` wrapped in a `WITH ... AS (...)` common table
      expression.

  `"view"`

  :   A statement that creates or replaces a view built on the `SELECT`:
      `CREATE OR REPLACE VIEW`; `CREATE OR ALTER VIEW` on SQL Server
      (2016 SP1 and later); `DROP VIEW IF EXISTS` followed by
      `CREATE VIEW` on SQLite and Hive, which have no `OR REPLACE` form.
      The SQLite and Hive text therefore holds two statements.

- dialect:

  Character string naming the target SQL dialect. One of `"ansi"`
  (default), `"postgres"`, `"mysql"`, `"mariadb"`, `"sqlserver"`,
  `"oracle"`, `"spark"`, `"hive"`, `"databricks"`, `"bigquery"`,
  `"snowflake"`, `"redshift"`, `"duckdb"`, `"sqlite"`.

- view_name:

  Character string naming the view or CTE. Defaults to
  `"woe_transform"`, or `"scorecard_points"` for a scorecard.

- keep_columns:

  Character vector of extra columns to carry through unchanged
  (identifiers, the target, partition keys). Default `NULL`.

- suffix_woe, suffix_bin:

  Character strings appended to the feature name to build the output
  column aliases. Defaults `"_woe"` and `"_bin"`.

- na_value:

  Numeric value returned for `NULL` inputs of a feature without a
  missing-value bin. Default `0`, matching the `na_woe` default of
  [`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md).
  For a fitted object without the `is_na_bin` column it is also returned
  for categories unseen during training.

- unseen_value:

  Numeric value returned for a category in no fitted bin when the
  feature has no bin holding the pooled rare levels (see
  `min_level_count` in
  [`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md));
  when that bin exists, such categories get its value. Default `0`,
  matching the `unseen_woe` default of
  [`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md).

- null_to_na_bin:

  Logical. When `TRUE` (default), `NULL` inputs of a feature with a
  missing-value bin are routed to that bin's value instead of
  `na_value`, as
  [`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
  does. For a fitted object without the `is_na_bin` column, the
  missing-value bin of a categorical feature is the first bin holding
  one of `na_categories`.

- na_categories:

  Character vector of tokens the binner uses to represent missing
  categories. Default `c("NA", "Missing", "")`, matching
  [`ob_apply_woe_cat`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_apply_woe_cat.md).

- explicit_bounds:

  Logical. When `TRUE` (default) each numerical branch states both of
  its bounds, e.g. `WHEN x > 7 AND x <= 10 THEN ...`, so every branch is
  correct in isolation and survives reordering or copy-and-paste. When
  `FALSE` the branches cascade with upper bounds only, which is shorter
  and equally exact given the top-down evaluation order of `CASE`.

- digits:

  Integer or `NULL` (default). `NULL` writes cut points and WoE values
  at full precision, as a decimal string that parses back to the
  identical double. Supplying a value rounds the literals to that many
  decimal places for readability, at the cost of exactness on bin
  boundaries.

- quote_identifiers:

  Character string: `"auto"` (default) quotes only identifiers that need
  it, `"always"` quotes everything, `"never"` emits bare names.

- indent:

  Whole number between 0 and 1000 giving the number of spaces prefixed
  to each `WHEN` line. Default `4`.

- comment:

  Logical. Prepend a provenance header with the package version, the
  algorithm and the per-variable Information Value? Default `TRUE`.

- class_index:

  Integer or `NULL` (default). For multinomial models the WoE is a
  matrix; this selects which class column to export.

- bin_separator:

  Character string separating merged categories inside a bin label.
  Default `"%;%"`, matching
  [`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md).
  When the argument is not supplied and `obj` records the separator it
  was fitted with (an `"obwoe"` object, or a step or recipe whose
  [`step_obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md)
  control sets one), that separator is used instead.

- trim_categories:

  Logical. When `FALSE` (default) category names are matched byte for
  byte, including any leading or trailing whitespace they carry, which
  is what
  [`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
  does in R. Set it to `TRUE` only when the database column holds the
  unpadded form of a category that reached R padded — a `CHAR(n)` column
  read through a driver that strips the padding, for instance. Trimming
  otherwise makes a genuinely padded category unmatchable.

- file:

  Optional path. When supplied, the generated SQL is also written there
  with [`writeLines`](https://rdrr.io/r/base/writeLines.html).

## Value

An object of class `"obwoe_sql"`, which is a character vector with a
`print` method that echoes the statement verbatim. For `style = "case"`
the vector is named by output column and holds one `CASE` expression per
element; for every other style it is a single string containing the
complete statement. Use
[`as.character()`](https://rdrr.io/r/base/character.html) to strip the
class, or [`cat()`](https://rdrr.io/r/base/cat.html) to display it.

## Details

### Scorecards

For an `"obwoe_scorecard"` the statement selects one column
`<variable>_points` per model variable, holding the integer points of
the row's bin from `obj$points`, and their sum in the column `score`,
computed in an outer `SELECT` over a subquery aliased `t`. The score
equals `predict(obj, type = "card")` row by row; it differs from the
unrounded `predict(obj, type = "score")` by at most half a point per
variable. Bins, cut points, special codes and the missing-value and
`"(other)"` bins follow the rules described below for the WoE transform;
a value in no fitted bin scores the variable's
`attr(obj$points, "points_na")`, the points of the scorecard's `na_woe`,
as [`predict()`](https://rdrr.io/r/stats/predict.html) does. The text is
the one
[`obwoe_report`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_report.md)
writes to its `11_SQL_Points` sheet.

`table`, `style`, `dialect`, `view_name`, `keep_columns`,
`explicit_bounds`, `quote_identifiers`, `indent`, `comment`,
`trim_categories` and `file` apply as for a binning; `style = "case"`
returns the per-variable points expressions, whose sum is the score. The
other arguments (`features`, `output`, `suffix_woe`, `suffix_bin`,
`na_value`, `unseen_value`, `null_to_na_bin`, `na_categories`, `digits`,
`class_index`, `bin_separator`) do not apply and are an error when
supplied: the score uses every model variable, the points are integers,
and the fallbacks and separator are read from the scorecard.

### Interval semantics

Numerical bins are half-open on the right, the convention used
throughout the package. For cut points \\c_1 \< c_2 \< \cdots \< c_k\\
the \\k+1\\ bins are

\$\$(-\infty, c_1\],\\ (c_1, c_2\],\\ \ldots,\\ (c\_{k-1}, c_k\],\\
(c_k, +\infty)\$\$

which the generated SQL renders as `x <= c1`, `x > c1 AND x <= c2`, and
so on. This mirrors
`cut(x, breaks = c(-Inf, cutpoints, Inf), right = TRUE)`, the exact call
made by
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md),
so an observation sitting on a cut point lands in the *lower* bin in R
and in SQL alike.

Cut points are read from the fitted `cutpoints` vector, never parsed
back from bin labels: label formatting varies between algorithms whereas
`cutpoints` is the authoritative numeric boundary. Duplicated cut points
are removed exactly as
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
removes them, and a variable whose de-duplicated cut points do not match
its bin count is skipped with a warning rather than exported with a
wrong mapping.

### Numeric literals

With `digits = NULL` each cut point is written with the seventeen
significant digits that identify an IEEE 754 double uniquely, trailing
zeros removed, so a value that is exact in binary still reads short.
Rounding a boundary such as `4049.5` to fewer digits would silently move
observations between bins, so exactness is the default; scientific
notation is avoided because dialects differ on how they type such
literals. The exception is DuckDB, which reads a plain decimal literal
as DECIMAL and converts it to DOUBLE without correct rounding, enough to
move a value equal to a cut point into the next bin: for
`dialect = "duckdb"` every cut point and WoE literal carries the suffix
`e0` (`0.225e0`), which DuckDB reads as the identical DOUBLE.

### NULL handling

In SQL, `NULL <= 5` evaluates to `NULL`, not to `FALSE`, so a missing
value matches no comparison branch and would silently fall through to
`ELSE`. Every generated expression therefore opens with an explicit
`WHEN <col> IS NULL` branch. A feature fitted with missing values has a
bin labeled `"NA"`; with `null_to_na_bin = TRUE` the `IS NULL` branch
returns that bin's value, so database `NULL`s are scored the way missing
values were scored during fitting. Only `NULL` is missing in the
generated SQL. A floating-point `NaN` is missing for
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md),
but in most databases it is a value rather than `NULL`, so the
comparison branches assign it to an interval bin or to `ELSE`; it
reaches the missing-value bin only where the database stores it as
`NULL` (SQLite does). Convert `NaN` to `NULL` before scoring. For a
categorical feature the string `'NA'` shares the `IS NULL` value; the
column is cast to the dialect's string type for that comparison
(`VARCHAR`; `CHAR` on MySQL and MariaDB; `STRING` on Spark, Hive,
Databricks and BigQuery; `NVARCHAR(MAX)` on SQL Server; `VARCHAR2(4000)`
on Oracle, inside `RTRIM()` so that a blank-padded `CHAR(n)` value
matches; `VARCHAR(MAX)` on Redshift; `TEXT` on SQLite), so a numeric
column holding category codes does not convert `'NA'` to a number.
BigQuery does not compare an `INT64` column with a string literal at
all, so there every category comparison casts the column to `STRING`.
The `ELSE` branch of a categorical feature catches categories in no bin
and returns the value of the bin holding the pooled rare levels, or
`unseen_value` when there is none.

### Special values

A numerical feature fitted with `control.obwoe(special_values = )` has
one bin per special code present in the training data. Each becomes a
`WHEN <col> = <value>` branch placed after the `IS NULL` branch and
before the interval branches, so a row equal to a code is scored with
its bin even when the code lies inside an interval or equals a cut
point, as
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
scores it. The code is written as a numeric literal that reads back as
the identical double (with the suffix `e0` for DuckDB, see "Numeric
literals"), whatever `digits`.

### Escaping

Bin labels are the original category strings joined by `bin_separator`,
so splitting a label recovers the categories byte for byte. They are
matched exactly, whitespace included, unless `trim_categories = TRUE`.

Category labels are emitted as quoted literals with embedded single
quotes doubled per ANSI SQL. On MySQL, MariaDB and the Hive family —
where a backslash also escapes inside string literals under default
settings — backslashes are doubled too. Identifiers are quoted with the
dialect's own delimiters, and by default only when the name is not a
plain `[A-Za-z_][A-Za-z0-9_]*` token or collides with a reserved word;
this keeps generated code readable on case-folding engines such as
Oracle and Snowflake, where blanket quoting would force case
sensitivity.

## References

Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
Intelligent Credit Scoring. *John Wiley & Sons*.
[doi:10.1002/9781119201731](https://doi.org/10.1002/9781119201731)

International Organization for Standardization (2016). *ISO/IEC
9075-2:2016 Information technology — Database languages — SQL — Part 2:
Foundation (SQL/Foundation)*.

## See also

[`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
for fitting the binning,
[`obwoe_select`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_select.md)
for choosing which variables to export,
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
for the equivalent transformation in R.

## Examples

``` r
# \donttest{
set.seed(42)
n <- 1000
df <- data.frame(
  age = rnorm(n, 40, 12),
  region = sample(c("North", "South", "O'Hare"), n, replace = TRUE)
)
df$target <- rbinom(n, 1, plogis(-1 + 0.04 * (df$age - 40)))

model <- obwoe(df, target = "target", max_bins = 5)

# Complete SELECT statement
sql <- obwoe_sql(model, table = "credit.applications", keep_columns = "target")
sql
#> -- ---------------------------------------------------------------
#> -- Weight of Evidence transformation
#> -- Generated by OptimalBinningWoE 1.16.0
#> -- Algorithm(s): jedi
#> -- Dialect: ansi
#> -- Interval convention: (lower, upper]  -- upper bound inclusive
#> -- Variables: 2
#> --
#> -- Variable                 Type          Bins        IV
#> --   age                    numerical        5   0.17924
#> --   region                 categorical      3   0.00240
#> -- ---------------------------------------------------------------
#> SELECT
#> target,
#> CASE
#>     WHEN age IS NULL THEN 0
#>     WHEN age <= 24.523799880116762 THEN -0.9292034107739402
#>     WHEN age > 24.523799880116762 AND age <= 46.162462946905364 THEN -0.13588945630508073
#>     WHEN age > 46.162462946905364 AND age <= 47.96651920799407 THEN 0.11919341060658553
#>     WHEN age > 47.96651920799407 AND age <= 52.124236389425484 THEN 0.20054973011287033
#>     WHEN age > 52.124236389425484 THEN 0.7507327817770403
#>     ELSE 0
#> END AS age_woe,
#> CASE
#>     WHEN region IS NULL THEN 0
#>     WHEN CAST(region AS VARCHAR) = 'NA' THEN 0
#>     WHEN region = 'South' THEN -0.07183478028864125
#>     WHEN region = 'North' THEN 0.025595119878968144
#>     WHEN region = 'O''Hare' THEN 0.039993910562930605
#>     ELSE 0
#> END AS region_woe
#> FROM credit.applications;

# Only the variables that survived automatic screening
sel <- obwoe_select(model)
obwoe_sql(model,
  table = "credit.applications",
  features = sel$feature[sel$selected]
)
#> -- ---------------------------------------------------------------
#> -- Weight of Evidence transformation
#> -- Generated by OptimalBinningWoE 1.16.0
#> -- Algorithm(s): jedi
#> -- Dialect: ansi
#> -- Interval convention: (lower, upper]  -- upper bound inclusive
#> -- Variables: 1
#> --
#> -- Variable                 Type          Bins        IV
#> --   age                    numerical        5   0.17924
#> -- ---------------------------------------------------------------
#> SELECT
#> CASE
#>     WHEN age IS NULL THEN 0
#>     WHEN age <= 24.523799880116762 THEN -0.9292034107739402
#>     WHEN age > 24.523799880116762 AND age <= 46.162462946905364 THEN -0.13588945630508073
#>     WHEN age > 46.162462946905364 AND age <= 47.96651920799407 THEN 0.11919341060658553
#>     WHEN age > 47.96651920799407 AND age <= 52.124236389425484 THEN 0.20054973011287033
#>     WHEN age > 52.124236389425484 THEN 0.7507327817770403
#>     ELSE 0
#> END AS age_woe
#> FROM credit.applications;

# Bin labels and WoE side by side, as a Spark view
obwoe_sql(model,
  table = "credit.applications", output = "both",
  style = "view", dialect = "spark", view_name = "v_woe"
)
#> -- ---------------------------------------------------------------
#> -- Weight of Evidence transformation
#> -- Generated by OptimalBinningWoE 1.16.0
#> -- Algorithm(s): jedi
#> -- Dialect: spark
#> -- Interval convention: (lower, upper]  -- upper bound inclusive
#> -- Variables: 2
#> --
#> -- Variable                 Type          Bins        IV
#> --   age                    numerical        5   0.17924
#> --   region                 categorical      3   0.00240
#> -- ---------------------------------------------------------------
#> CREATE OR REPLACE VIEW v_woe AS
#> SELECT
#> CASE
#>     WHEN age IS NULL THEN NULL
#>     WHEN age <= 24.523799880116762 THEN '(-Inf;24.5237998801168]'
#>     WHEN age > 24.523799880116762 AND age <= 46.162462946905364 THEN '(24.5237998801168;46.1624629469054]'
#>     WHEN age > 46.162462946905364 AND age <= 47.96651920799407 THEN '(46.1624629469054;47.9665192079941]'
#>     WHEN age > 47.96651920799407 AND age <= 52.124236389425484 THEN '(47.9665192079941;52.1242363894255]'
#>     WHEN age > 52.124236389425484 THEN '(52.1242363894255;+Inf]'
#>     ELSE NULL
#> END AS age_bin,
#> CASE
#>     WHEN age IS NULL THEN 0
#>     WHEN age <= 24.523799880116762 THEN -0.9292034107739402
#>     WHEN age > 24.523799880116762 AND age <= 46.162462946905364 THEN -0.13588945630508073
#>     WHEN age > 46.162462946905364 AND age <= 47.96651920799407 THEN 0.11919341060658553
#>     WHEN age > 47.96651920799407 AND age <= 52.124236389425484 THEN 0.20054973011287033
#>     WHEN age > 52.124236389425484 THEN 0.7507327817770403
#>     ELSE 0
#> END AS age_woe,
#> CASE
#>     WHEN region IS NULL THEN NULL
#>     WHEN CAST(region AS STRING) = 'NA' THEN NULL
#>     WHEN region = 'South' THEN 'South'
#>     WHEN region = 'North' THEN 'North'
#>     WHEN region = 'O''Hare' THEN 'O''Hare'
#>     ELSE NULL
#> END AS region_bin,
#> CASE
#>     WHEN region IS NULL THEN 0
#>     WHEN CAST(region AS STRING) = 'NA' THEN 0
#>     WHEN region = 'South' THEN -0.07183478028864125
#>     WHEN region = 'North' THEN 0.025595119878968144
#>     WHEN region = 'O''Hare' THEN 0.039993910562930605
#>     ELSE 0
#> END AS region_woe
#> FROM credit.applications;

# Bare CASE expressions for embedding in an existing query
obwoe_sql(model, style = "case")
#> -- ---------------------------------------------------------------
#> -- Weight of Evidence transformation
#> -- Generated by OptimalBinningWoE 1.16.0
#> -- Algorithm(s): jedi
#> -- Dialect: ansi
#> -- Interval convention: (lower, upper]  -- upper bound inclusive
#> -- Variables: 2
#> --
#> -- Variable                 Type          Bins        IV
#> --   age                    numerical        5   0.17924
#> --   region                 categorical      3   0.00240
#> -- ---------------------------------------------------------------
#> -- age_woe
#> CASE
#>     WHEN age IS NULL THEN 0
#>     WHEN age <= 24.523799880116762 THEN -0.9292034107739402
#>     WHEN age > 24.523799880116762 AND age <= 46.162462946905364 THEN -0.13588945630508073
#>     WHEN age > 46.162462946905364 AND age <= 47.96651920799407 THEN 0.11919341060658553
#>     WHEN age > 47.96651920799407 AND age <= 52.124236389425484 THEN 0.20054973011287033
#>     WHEN age > 52.124236389425484 THEN 0.7507327817770403
#>     ELSE 0
#> END
#> 
#> -- region_woe
#> CASE
#>     WHEN region IS NULL THEN 0
#>     WHEN CAST(region AS VARCHAR) = 'NA' THEN 0
#>     WHEN region = 'South' THEN -0.07183478028864125
#>     WHEN region = 'North' THEN 0.025595119878968144
#>     WHEN region = 'O''Hare' THEN 0.039993910562930605
#>     ELSE 0
#> END
#> 

# Scoring SQL of a scorecard: points per variable and the total score
sc <- obwoe_scorecard(df,
  target = "target", seed = 1,
  screening = list(iv_min = 0, require_monotonic = "none")
)
obwoe_sql(sc, table = "credit.applications", keep_columns = "target")
#> -- ---------------------------------------------------------------
#> -- Scorecard points
#> -- Generated by OptimalBinningWoE 1.16.0
#> -- Engine: glm   Variables: 2
#> -- PDO 20, 600 points at 50:1 good:bad
#> -- The score is the sum of the integer points below.
#> -- ---------------------------------------------------------------
#> SELECT
#> target,
#> age_points,
#> region_points,
#> age_points + region_points AS score
#> FROM (
#> SELECT
#> target,
#> CASE
#>     WHEN age IS NULL THEN 256
#>     WHEN age <= 20.63707033023463 THEN 275
#>     WHEN age > 20.63707033023463 AND age <= 25.04581526058542 THEN 265
#>     WHEN age > 25.04581526058542 AND age <= 46.55338189995438 THEN 261
#>     WHEN age > 46.55338189995438 AND age <= 51.85183952367609 THEN 252
#>     WHEN age > 51.85183952367609 AND age <= 55.452102947015064 THEN 246
#>     WHEN age > 55.452102947015064 AND age <= 58.568466708222104 THEN 236
#>     WHEN age > 58.568466708222104 THEN 223
#>     ELSE 256
#> END AS age_points,
#> CASE
#>     WHEN region IS NULL THEN 256
#>     WHEN CAST(region AS VARCHAR) = 'NA' THEN 256
#>     WHEN region = 'South' THEN 258
#>     WHEN region = 'O''Hare' THEN 256
#>     WHEN region = 'North' THEN 254
#>     ELSE 256
#> END AS region_points
#> FROM credit.applications
#> ) AS t;
# }
```
