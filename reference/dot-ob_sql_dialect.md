# Internal: SQL Dialect Registry

Per-dialect syntax facts needed to emit portable, exact SQL: the
identifier quoting characters, whether backslashes act as escapes inside
string literals, and the statement that (re)creates a view.

## Usage

``` r
.ob_sql_dialect(dialect)
```

## Arguments

- dialect:

  Character string naming the dialect.

## Value

A list with `open`, `close`, `escape_backslash`, `create_view`,
`drop_view` (the view is dropped with `DROP VIEW IF EXISTS` before
`CREATE VIEW`, for dialects without `CREATE OR REPLACE VIEW`),
`string_type` (the type a column is cast to for a comparison with a
string literal), `double_exponent` (numeric literals carry an exponent
so they are read as DOUBLE), `cast_levels` (categorical levels are
compared as text) and `trim_na` (the `'NA'` test ignores trailing
blanks).
