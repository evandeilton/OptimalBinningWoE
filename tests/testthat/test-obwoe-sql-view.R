# View statements per dialect and argument checks of obwoe_sql().

# Run every statement of a generated SQL text.
exec_statements <- function(con, sql) {
  parts <- strsplit(as.character(sql), ";\n", fixed = TRUE)[[1]]
  parts <- sub(";$", "", parts)
  for (p in parts[nzchar(trimws(parts))]) DBI::dbExecute(con, p)
  invisible(NULL)
}

view_fixture <- function() {
  df <- german_credit()
  m <- quiet_constraints(obwoe(df, "target", c("duration", "purpose", "amount")))
  sc <- suppressMessages(suppressWarnings(obwoe_scorecard(df,
    target = "target", seed = 11,
    screening = list(top_n = 4)
  )))
  list(df = df, m = m, sc = sc)
}

test_that("each dialect gets a view statement it accepts", {
  skip_if_no_german()
  m <- obwoe(german_credit(), "target", "duration")
  expected <- c(
    ansi = "CREATE OR REPLACE VIEW v AS", postgres = "CREATE OR REPLACE VIEW v AS",
    mysql = "CREATE OR REPLACE VIEW v AS", mariadb = "CREATE OR REPLACE VIEW v AS",
    sqlserver = "CREATE OR ALTER VIEW v AS", oracle = "CREATE OR REPLACE VIEW v AS",
    spark = "CREATE OR REPLACE VIEW v AS", hive = "DROP VIEW IF EXISTS v;",
    databricks = "CREATE OR REPLACE VIEW v AS", bigquery = "CREATE OR REPLACE VIEW v AS",
    snowflake = "CREATE OR REPLACE VIEW v AS", redshift = "CREATE OR REPLACE VIEW v AS",
    duckdb = "CREATE OR REPLACE VIEW v AS", sqlite = "DROP VIEW IF EXISTS v;"
  )
  expect_setequal(names(expected), eval(formals(obwoe_sql)$dialect))
  for (dl in names(expected)) {
    vw <- strsplit(as.character(obwoe_sql(m,
      table = "t", style = "view",
      view_name = "v", dialect = dl, comment = FALSE
    )), "\n", fixed = TRUE)[[1]]
    expect_identical(vw[1], expected[[dl]], info = dl)
    if (dl %in% c("sqlite", "hive")) {
      expect_identical(vw[2], "CREATE VIEW v AS", info = dl)
    }
  }
})

test_that("view SQL runs twice in SQLite for a binning and a scorecard", {
  skip_if_no_german()
  skip_if_not_installed("RSQLite")
  skip_if_not_installed("DBI")
  fx <- view_fixture()
  con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
  on.exit(DBI::dbDisconnect(con), add = TRUE)
  DBI::dbWriteTable(con, "app", fx$df)

  ref <- obwoe_apply(fx$df, fx$m, keep_original = FALSE)
  card <- as.numeric(predict(fx$sc, fx$df, type = "card"))
  for (i in 1:2) {
    exec_statements(con, obwoe_sql(fx$m,
      table = "app", style = "view", view_name = "v_woe", dialect = "sqlite"
    ))
    got <- DBI::dbGetQuery(con, "SELECT * FROM v_woe")
    for (f in c("duration", "purpose", "amount")) {
      expect_equal(got[[paste0(f, "_woe")]], ref[[paste0(f, "_woe")]],
        tolerance = 1e-12
      )
    }
    exec_statements(con, obwoe_sql(fx$sc,
      table = "app", style = "view", view_name = "v_points", dialect = "sqlite"
    ))
    expect_identical(
      as.numeric(DBI::dbGetQuery(con, "SELECT score FROM v_points")$score), card
    )
  }
})

test_that("view SQL runs twice in DuckDB for a binning and a scorecard", {
  skip_if_no_german()
  skip_if_not_installed("duckdb")
  skip_if_not_installed("DBI")
  fx <- view_fixture()
  con <- duck_connect()
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbWriteTable(con, "app", fx$df)

  ref <- obwoe_apply(fx$df, fx$m, keep_original = FALSE)
  card <- as.numeric(predict(fx$sc, fx$df, type = "card"))
  for (i in 1:2) {
    exec_statements(con, obwoe_sql(fx$m,
      table = "app", style = "view", view_name = "v_woe", dialect = "duckdb"
    ))
    got <- DBI::dbGetQuery(con, "SELECT * FROM v_woe")
    for (f in c("duration", "purpose", "amount")) {
      expect_identical(got[[paste0(f, "_woe")]], ref[[paste0(f, "_woe")]])
    }
    exec_statements(con, obwoe_sql(fx$sc,
      table = "app", style = "view", view_name = "v_points", dialect = "duckdb"
    ))
    expect_identical(
      as.numeric(DBI::dbGetQuery(con, "SELECT score FROM v_points")$score), card
    )
  }
})

test_that("indent must be a whole number between 0 and 1000", {
  skip_if_no_german()
  fx <- view_fixture()
  for (obj in list(fx$m, fx$sc)) {
    for (bad in list(NA, NA_real_, -1, 1.5, "  ", c(1, 2), Inf, 1001)) {
      expect_error(obwoe_sql(obj, table = "t", indent = bad),
        "'indent' must be a single whole number between 0 and 1000"
      )
    }
    txt <- as.character(obwoe_sql(obj, table = "t", indent = 0, comment = FALSE))
    expect_match(txt, "\nWHEN duration IS NULL", fixed = TRUE)
    expect_false(grepl("NAWHEN", txt, fixed = TRUE))
    txt2 <- as.character(obwoe_sql(obj, table = "t", indent = 2L, comment = FALSE))
    expect_match(txt2, "\n  WHEN duration IS NULL", fixed = TRUE)
  }
})
