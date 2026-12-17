# Arquivo pesado: roda no CI e localmente (NOT_CRAN=true), mas não no CRAN,
# para manter o check do CRAN abaixo de 10 minutos no Windows.
skip_on_cran()

# obwoe_sql() on an obwoe_scorecard: the points SQL of the card.

sc_german <- function() {
  df <- german_credit()
  sc <- suppressMessages(suppressWarnings(obwoe_scorecard(df,
    target = "target", seed = 11,
    screening = list(top_n = 6)
  )))
  list(df = df, sc = sc)
}

# credit_data scorecard with a missing-value bin, special codes of Income and
# a pooled "(other)" bin in Home.
sc_credit <- function() {
  data(credit_data, package = "modeldata", envir = environment())
  cd <- credit_data
  cd$bad <- as.integer(cd$Status == "bad")
  cd$Status <- NULL
  sc <- suppressWarnings(obwoe_scorecard(cd, "bad",
    seed = 1,
    binning = list(
      algorithm = "jedi",
      control = control.obwoe(special_values = list(Income = c(100, 150)))
    ),
    screening = list(require_monotonic = "none"),
    control = list(corr_cutoff = 1, drop_negative = FALSE)
  ))
  list(df = cd, sc = sc)
}

# Rows that reach every fallback: special codes, NA in a feature with and
# without a missing-value bin, an unseen category and a pooled category.
credit_new_rows <- function(cd) {
  nd <- cd[c(
    which(cd$Income %in% 100)[1:2], which(cd$Income %in% 150)[1:2],
    which(is.na(cd$Income))[1:2], which(is.na(cd$Home))[1:2], 1:200
  ), ]
  for (v in names(nd)) if (is.factor(nd[[v]])) nd[[v]] <- as.character(nd[[v]])
  nd$Home[9:10] <- "houseboat" # unseen at fit time
  nd$Home[11] <- "ignore" # pooled into "(other)"
  nd$Seniority[12:13] <- NA # no missing-value bin: points_na fallback
  rownames(nd) <- NULL
  nd
}

# Per-variable points of each row as predict(type = "card") sums them.
card_by_feature <- function(sc, nd) {
  bins <- OptimalBinningWoE:::.ob_apply_features(
    nd, sc$binning, sc$final, sc$control$na_woe
  )
  vapply(sc$final, function(f) {
    OptimalBinningWoE:::.ob_card_score(bins, sc$points, f)
  }, numeric(nrow(nd)))
}

check_db_scores <- function(got, sc, nd) {
  card <- unname(predict(sc, nd, type = "card"))
  expect_identical(as.numeric(got$score), as.numeric(card))
  by_f <- card_by_feature(sc, nd)
  for (f in sc$final) {
    expect_identical(as.numeric(got[[paste0(f, "_points")]]),
      unname(by_f[, f]),
      info = f
    )
  }
  # The card differs from the unrounded model score by at most k/2.
  score <- unname(predict(sc, nd, type = "score"))
  expect_lte(max(abs(as.numeric(got$score) - score)), length(sc$final) / 2)
}


test_that("scorecard SQL equals the card score in SQLite (German credit)", {
  skip_if_no_german()
  skip_if_not_installed("RSQLite")
  skip_if_not_installed("DBI")
  g <- sc_german()
  con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
  on.exit(DBI::dbDisconnect(con), add = TRUE)
  DBI::dbWriteTable(con, "app", g$df)

  sql <- obwoe_sql(g$sc, table = "app", dialect = "sqlite")
  expect_s3_class(sql, "obwoe_sql")
  got <- DBI::dbGetQuery(con, as.character(sql))
  check_db_scores(got, g$sc, g$df)
  expect_identical(names(got), c(paste0(g$sc$final, "_points"), "score"))

  # CTE style and kept columns give the same scores.
  cte <- obwoe_sql(g$sc,
    table = "app", dialect = "sqlite", style = "cte",
    keep_columns = "target"
  )
  got2 <- DBI::dbGetQuery(con, as.character(cte))
  expect_identical(got2$score, got$score)
  expect_identical(got2$target, g$df$target)
})

test_that("scorecard SQL equals the card score in SQLite (credit_data)", {
  skip_if_not_installed("modeldata")
  skip_if_not_installed("RSQLite")
  skip_if_not_installed("DBI")
  cr <- sc_credit()
  sc <- cr$sc
  expect_true(all(c("Income", "Home", "Seniority") %in% sc$final))
  expect_identical(
    sum(sc$binning$results$Income$is_special_bin), 2L
  )
  expect_true("(other)" %in% sc$binning$results$Home$bin)
  nd <- credit_new_rows(cr$df)

  con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
  on.exit(DBI::dbDisconnect(con), add = TRUE)
  DBI::dbWriteTable(con, "app", nd)
  got <- DBI::dbGetQuery(
    con, as.character(obwoe_sql(sc, table = "app", dialect = "sqlite"))
  )
  check_db_scores(got, sc, nd)

  # The fallbacks are the stored points: unseen and pooled categories score
  # the "(other)" bin, NA without a missing-value bin scores points_na.
  pts <- sc$points
  home_other <- pts$points[pts$variable == "Home" & pts$bin == "(other)"]
  expect_identical(as.numeric(got$Home_points[9:11]), rep(home_other, 3))
  expect_identical(
    as.numeric(got$Seniority_points[12:13]),
    rep(unname(attr(pts, "points_na")[["Seniority"]]), 2)
  )
  inc <- pts[pts$variable == "Income", ]
  expect_identical(
    as.numeric(got$Income_points[1:6]),
    inc$points[match(
      c(rep("special:100", 2), rep("special:150", 2), rep("NA", 2)), inc$bin
    )]
  )
})

test_that("scorecard SQL equals the card score in DuckDB", {
  skip_if_not_installed("duckdb")
  skip_if_not_installed("DBI")
  skip_if_no_german()
  skip_if_not_installed("modeldata")
  g <- sc_german()
  cr <- sc_credit()
  nd <- credit_new_rows(cr$df)

  con <- duck_connect()
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbWriteTable(con, "german", g$df)
  DBI::dbWriteTable(con, "credit", nd)

  got <- DBI::dbGetQuery(
    con, as.character(obwoe_sql(g$sc, table = "german", dialect = "duckdb"))
  )
  check_db_scores(got, g$sc, g$df)

  got <- DBI::dbGetQuery(
    con, as.character(obwoe_sql(cr$sc, table = "credit", dialect = "duckdb"))
  )
  check_db_scores(got, cr$sc, nd)

  # A view built from the statement returns the same scores.
  DBI::dbExecute(con, sub(";$", "", as.character(obwoe_sql(cr$sc,
    table = "credit", dialect = "duckdb", style = "view",
    view_name = "v_points", comment = FALSE
  ))))
  got_v <- DBI::dbGetQuery(con, "SELECT score FROM v_points")
  expect_identical(got_v$score, got$score)
})

test_that("scorecard SQL text is what obwoe_report() writes", {
  skip_if_no_german()
  skip_if_not_installed("openxlsx")
  g <- sc_german()
  for (dl in c("ansi", "oracle", "sqlserver")) {
    f <- tempfile(fileext = ".xlsx")
    obwoe_report(g$sc,
      file = f, table = "credit.app", dialect = dl,
      keep_columns = c("id", "target")
    )
    sheet <- openxlsx::read.xlsx(f, sheet = "11_SQL_Points",
      skipEmptyRows = FALSE
    )
    unlink(f)
    sql <- obwoe_sql(g$sc,
      table = "credit.app", dialect = dl,
      keep_columns = c("id", "target")
    )
    expect_identical(
      paste(sheet$sql, collapse = "\n"), as.character(sql),
      info = dl
    )
  }
})

test_that("scorecard SQL is generated for every dialect and style", {
  skip_if_no_german()
  g <- sc_german()
  dialects <- eval(formals(obwoe_sql)$dialect)
  k <- length(g$sc$final)
  for (dl in dialects) {
    for (st in c("select", "cte", "view")) {
      sql <- obwoe_sql(g$sc, table = "s.app", dialect = dl, style = st)
      txt <- as.character(sql)
      expect_length(txt, 1L)
      expect_identical(
        lengths(regmatches(txt, gregexpr("\nEND AS ", txt, fixed = TRUE))), k
      )
      expect_true(endsWith(txt, ";"))
      expect_false(grepl("(<=|>|THEN|ELSE) NA\\b", txt))
    }
    # Oracle takes no AS before a table alias.
    sel <- as.character(obwoe_sql(g$sc, table = "app", dialect = dl))
    expect_identical(grepl("\n) AS t;", sel, fixed = TRUE), dl != "oracle")
    expect_identical(grepl("\n) t;", sel, fixed = TRUE), dl == "oracle")
  }
})

test_that("scorecard CASE style sums to the card and print echoes the SQL", {
  skip_if_no_german()
  g <- sc_german()
  sc <- g$sc
  cs <- obwoe_sql(sc, style = "case", comment = FALSE)
  expect_identical(names(cs), paste0(sc$final, "_points"))
  from_sql <- vapply(sc$final, function(f) {
    sql_eval_case_num(cs[[paste0(f, "_points")]], g$df[[f]], f)
  }, numeric(nrow(g$df)))
  expect_identical(unname(rowSums(from_sql)), unname(predict(sc, g$df, type = "card")))

  sql <- obwoe_sql(sc, table = "app")
  expect_identical(
    capture.output(print(sql)), strsplit(as.character(sql), "\n")[[1]]
  )
  # Header lines only with comment = TRUE.
  expect_true(startsWith(as.character(sql), "-- ----"))
  expect_true(startsWith(
    as.character(obwoe_sql(sc, table = "app", comment = FALSE)), "SELECT\n"
  ))
  # file = writes the same text.
  f <- tempfile(fileext = ".sql")
  obwoe_sql(sc, table = "app", file = f)
  expect_identical(readLines(f), strsplit(as.character(sql), "\n")[[1]])
  unlink(f)
})

test_that("scorecard SQL honors quoting, indent and bounds arguments", {
  skip_if_no_german()
  g <- sc_german()
  sc <- g$sc
  q <- as.character(obwoe_sql(sc, table = "app", quote_identifiers = "always"))
  expect_match(q, "FROM \"app\"", fixed = TRUE)
  expect_match(q, "AS \"score\"", fixed = TRUE)
  ind <- as.character(obwoe_sql(sc, table = "app", indent = 2L))
  expect_match(ind, "\n  WHEN duration IS NULL", fixed = TRUE)
  cas <- as.character(obwoe_sql(sc, table = "app", explicit_bounds = FALSE))
  expect_false(grepl("duration > ", cas, fixed = TRUE))
  # Cascading bounds score the same rows.
  skip_if_not_installed("RSQLite")
  skip_if_not_installed("DBI")
  con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
  on.exit(DBI::dbDisconnect(con), add = TRUE)
  DBI::dbWriteTable(con, "app", g$df)
  expect_identical(
    as.numeric(DBI::dbGetQuery(con, cas)$score),
    as.numeric(predict(sc, g$df, type = "card"))
  )
})

test_that("arguments that do not apply to a scorecard are errors", {
  skip_if_no_german()
  sc <- sc_german()$sc
  for (arg in list(
    list(features = sc$final[1]), list(output = "bin"), list(na_value = 1),
    list(unseen_value = 1), list(suffix_woe = "_w"), list(digits = 2),
    list(class_index = 1L), list(bin_separator = "|"),
    list(null_to_na_bin = FALSE), list(na_categories = "NA"),
    list(suffix_bin = "_b")
  )) {
    expect_error(
      do.call(obwoe_sql, c(list(sc), arg)),
      sprintf("not used for an 'obwoe_scorecard': %s\\.", names(arg))
    )
  }
  no_pts <- sc
  no_pts$points <- NULL
  expect_error(obwoe_sql(no_pts), "no points table")
  expect_error(obwoe_sql(sc, table = c("a", "b")), "'table' must be")
})
