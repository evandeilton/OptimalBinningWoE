# Internal: Deployment SQL That Returns Points

Reuses the
[`obwoe_sql`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md)
machinery (the same interval convention, escaping and explicit `IS NULL`
branch) but emits the integer points of each bin instead of its Weight
of Evidence, and sums them into the score. The total equals
`predict(x, type = "card")`.

## Usage

``` r
.ob_points_sql(
  x,
  table,
  dialect,
  keep_columns = NULL,
  quote = "auto",
  indent = "    ",
  explicit_bounds = TRUE,
  trim_categories = FALSE,
  comment = TRUE,
  style = "select",
  view_name = "scorecard_points"
)
```

## Arguments

- x:

  An `"obwoe_scorecard"` object.

- table:

  Source table name.

- dialect:

  SQL dialect.

- keep_columns:

  Columns carried through unchanged.

- quote:

  Identifier quoting mode: `"auto"`, `"always"` or `"never"`.

- indent:

  String prefixed to each `WHEN` line.

- explicit_bounds, trim_categories:

  As in
  [`obwoe_sql`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md).

- comment:

  Prepend the header comment?

- style:

  `"select"`, `"cte"`, `"view"`, or `"case"` for the named per-variable
  points expressions.

- view_name:

  Name of the view or CTE.

## Value

A character scalar holding the statement, or for `style = "case"` a
named character vector with a `"header"` attribute.
