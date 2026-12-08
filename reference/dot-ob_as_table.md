# Internal: Coerce a Table to a tibble

Returns the table as a tibble, whether it was built as a `data.frame`
or, on the data.table fast path, as a `data.table`, so the class of the
result never depends on the installed packages.

## Usage

``` r
.ob_as_table(x)
```

## Arguments

- x:

  A `data.frame` or `data.table`.

## Value

A tibble.
