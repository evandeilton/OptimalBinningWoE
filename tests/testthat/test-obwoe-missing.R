# Arquivo pesado: roda no CI e localmente (NOT_CRAN=true), mas não no CRAN,
# para manter o check do CRAN abaixo de 10 minutos no Windows.
skip_on_cran()

# Missing values form their own bin, labeled "NA", placed last and flagged by
# is_na_bin; the engines bin the other rows. Scoring functions route missing
# values to that bin.

# credit_data with a 0/1 event column; Income has 381 missing values, Home 6.
miss_cd <- function() {
  data(credit_data, package = "modeldata", envir = environment())
  cd <- credit_data
  cd$bad <- as.integer(cd$Status == "bad")
  cd$Status <- NULL
  cd
}

# WoE of the reporting convention for one bin: a = 0.5, J bins, totals B, G.
miss_closed_woe <- function(b, g, B, G, J, a = 0.5) {
  log(((b + a) / (B + a * J)) / ((g + a) / (G + a * J)))
}

# Algorithms of one feature type for a binary target.
miss_algorithms <- function(type) {
  al <- obwoe_algorithms()
  al$algorithm[al[[type]] & !al$multinomial]
}

# Fit one feature; engine diagnostics (monotonicity notes) are not under test.
miss_fit <- function(df, feature, algorithm, ...) {
  set.seed(1)
  suppressWarnings(obwoe(df[, c(feature, "bad")], "bad", feature,
    algorithm = algorithm, ...
  ))
}

test_that("numerical Income: every engine gets a last NA bin with the closed-form WoE", {
  skip_if_not_installed("modeldata")
  cd <- miss_cd()
  B <- sum(cd$bad == 1L)
  G <- sum(cd$bad == 0L)
  expect_identical(c(B, G), c(1254L, 3200L))
  for (a in miss_algorithms("numerical")) {
    r <- miss_fit(cd, "Income", a)$results$Income
    J <- length(r$bin)
    expect_null(r$error, label = a)
    expect_equal(sum(r$count), 4454, info = a)
    expect_identical(r$is_na_bin, c(rep(FALSE, J - 1L), TRUE), info = a)
    expect_identical(r$bin[J], "NA", info = a)
    expect_equal(r$count[J], 381, info = a)
    # The cut points describe the J - 1 intervals only.
    expect_length(unique(r$cutpoints), J - 2L)
    expect_equal(r$count_pos[J], 217, info = a)
    expect_equal(r$count_neg[J], 164, info = a)
    expect_equal(r$woe[J], miss_closed_woe(217, 164, B, G, J),
      tolerance = 1e-12, info = a
    )
    p <- 217.5 / (B + 0.5 * J)
    q <- 164.5 / (G + 0.5 * J)
    expect_equal(r$iv[J], (p - q) * log(p / q), tolerance = 1e-12, info = a)
    expect_equal(r$total_iv, sum(r$iv), tolerance = 1e-12, info = a)
  }
  fit <- miss_fit(cd, "Income", "jedi")
  r <- fit$results$Income
  expect_equal(r$woe[length(r$bin)], 1.2144, tolerance = 1e-4)
  expect_identical(r$cutpoints, c(68, 86, 103, 138, 156))
  expect_equal(fit$summary$total_iv, 0.3920, tolerance = 1e-4)
})

test_that("cut points with missing values equal those on the non-missing rows", {
  skip_if_not_installed("modeldata")
  cd <- miss_cd()
  obs <- cd[!is.na(cd$Income), ]
  for (a in miss_algorithms("numerical")) {
    with_na <- miss_fit(cd, "Income", a)$results$Income
    without <- miss_fit(obs, "Income", a)$results$Income
    expect_identical(with_na$cutpoints, without$cutpoints, info = a)
    expect_false(any(without$is_na_bin), info = a)
    # udt bins non-missing rows only: no NA bin of its own besides the last.
    expect_equal(sum(with_na$bin == "NA"), 1L, info = a)
  }
})

test_that("categorical Home: every engine gets a last NA bin with 6 rows", {
  skip_if_not_installed("modeldata")
  cd <- miss_cd()
  B <- sum(cd$bad == 1L)
  G <- sum(cd$bad == 0L)
  b_na <- sum(cd$bad[is.na(cd$Home)])
  g_na <- 6L - b_na
  for (a in miss_algorithms("categorical")) {
    r <- miss_fit(cd, "Home", a)$results$Home
    J <- length(r$bin)
    expect_null(r$error, label = a)
    expect_equal(sum(r$count), 4454, info = a)
    expect_identical(r$is_na_bin, c(rep(FALSE, J - 1L), TRUE), info = a)
    expect_identical(r$bin[J], "NA", info = a)
    expect_equal(r$count[J], 6, info = a)
    # No other bin holds a missing value.
    parts <- strsplit(r$bin[-J], "%;%", fixed = TRUE)
    expect_false(any(vapply(parts, function(p) "NA" %in% p, TRUE)), info = a)
    expect_equal(r$woe[J], miss_closed_woe(b_na, g_na, B, G, J),
      tolerance = 1e-12, info = a
    )
  }
})

test_that("the level \"NA\" is a missing value, with a warning", {
  set.seed(8)
  n <- 1200
  v <- sample(c("a", "b", "c", "NA"), n, TRUE, prob = c(0.4, 0.3, 0.2, 0.1))
  v[sample(n, 30)] <- NA
  y <- rbinom(n, 1, ifelse(v %in% "NA" | is.na(v), 0.6, 0.25))
  df <- data.frame(v = v, bad = y, stringsAsFactors = FALSE)
  n_miss <- sum(is.na(v) | v == "NA")
  expect_warning(
    fit <- obwoe(df, "bad", "v", algorithm = "cm"),
    "Feature 'v': the level \"NA\" is treated as a missing value.",
    fixed = TRUE
  )
  expect_warning(obwoe(df, "bad", "v", algorithm = "cm"), class = "obwoe_literal_na")
  r <- fit$results$v
  J <- length(r$bin)
  expect_identical(r$bin[J], "NA")
  expect_true(r$is_na_bin[J])
  expect_equal(r$count[J], n_miss)
  expect_equal(r$count_pos[J], sum(y[is.na(v) | v == "NA"]))
  expect_equal(fit$summary$n_na, n_miss)
  expect_equal(fit$summary$na_pct, n_miss / n)

  # Scoring routes NA and the level "NA" alike to the NA bin.
  out <- obwoe_apply(data.frame(v = c("NA", NA, "a"), stringsAsFactors = FALSE), fit)
  expect_identical(out$v_bin[1:2], c("NA", "NA"))
  expect_identical(out$v_woe[1:2], rep(r$woe[J], 2))
  sql <- obwoe_sql(fit, style = "case", comment = FALSE, quote_identifiers = "never")
  expect_equal(sql_eval_case_num(sql[["v_woe"]], c("NA", NA), "v"), rep(r$woe[J], 2))
})

test_that("the level 'NA' is compared as text in every SQL dialect", {
  set.seed(14)
  d <- data.frame(v = sample(c("a", "b", "c"), 600, TRUE), bad = rbinom(600, 1, 0.3))
  d$v[1:12] <- NA
  m <- obwoe(d, "bad", "v", algorithm = "jedi")
  types <- c(
    ansi = "VARCHAR", postgres = "VARCHAR", mysql = "CHAR", mariadb = "CHAR",
    sqlserver = "NVARCHAR(MAX)", oracle = "VARCHAR2(4000)", spark = "STRING",
    hive = "STRING", databricks = "STRING", bigquery = "STRING",
    snowflake = "VARCHAR", redshift = "VARCHAR(MAX)", duckdb = "VARCHAR",
    sqlite = "TEXT"
  )
  expect_setequal(names(types), eval(formals(obwoe_sql)$dialect))
  for (dl in names(types)) {
    na_woe <- OptimalBinningWoE:::.ob_sql_num(m$results$v$woe[m$results$v$is_na_bin],
      d = OptimalBinningWoE:::.ob_sql_dialect(dl)
    )
    # Oracle trims the blank padding of a CHAR(n) column.
    na_test <- sprintf("CAST(v AS %s)", types[[dl]])
    if (dl == "oracle") na_test <- sprintf("RTRIM(%s)", na_test)
    sql <- as.character(obwoe_sql(m, style = "case", comment = FALSE, dialect = dl))
    lines <- trimws(strsplit(sql, "\n", fixed = TRUE)[[1]])
    expect_identical(lines[2:3], c(
      sprintf("WHEN v IS NULL THEN %s", na_woe),
      sprintf("WHEN %s = 'NA' THEN %s", na_test, na_woe)
    ), info = dl)
  }
})

# Category codes stored as integers or as text in a database table.
miss_int_codes <- function() {
  set.seed(1)
  d <- data.frame(y = rbinom(1000, 1, 0.3), code = sample(0:3, 1000, TRUE))
  d$code[1:10] <- NA
  d
}

# Scores of the generated SQL run in a database equal obwoe_apply() exactly.
miss_check_db <- function(con, d, m, dialect, tol = 0) {
  ref <- obwoe_apply(data.frame(code = as.character(d$code)), m)
  for (type in c("integer", "text")) {
    tbl <- d
    if (type == "text") {
      tbl$code <- as.character(tbl$code)
      tbl$code[11:12] <- "NA"
      ref <- obwoe_apply(data.frame(code = tbl$code), m)
    }
    DBI::dbWriteTable(con, "d", tbl, overwrite = TRUE)
    got <- DBI::dbGetQuery(con, as.character(obwoe_sql(m,
      table = "d", dialect = dialect, output = "both"
    )))
    expect_lte(max(abs(got$code_woe - ref$code_woe)), tol)
    expect_identical(is.na(got$code_woe), is.na(ref$code_woe), info = type)
    expect_identical(got$code_bin, ref$code_bin, info = type)
  }
}

test_that("integer-coded categories score in SQLite as in R", {
  skip_if_not_installed("RSQLite")
  skip_if_not_installed("DBI")
  d <- miss_int_codes()
  df <- d
  df$code <- factor(df$code)
  m <- obwoe(df, "y", "code", algorithm = "jedi")
  expect_true(any(m$results$code$is_na_bin))
  con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
  on.exit(DBI::dbDisconnect(con), add = TRUE)
  miss_check_db(con, d, m, "sqlite")
})

test_that("integer-coded categories score in DuckDB as in R", {
  skip_if_not_installed("duckdb")
  skip_if_not_installed("DBI")
  d <- miss_int_codes()
  df <- d
  df$code <- factor(df$code)
  m <- obwoe(df, "y", "code", algorithm = "jedi")
  con <- duck_connect()
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  miss_check_db(con, d, m, "duckdb")
})

test_that("obwoe_apply() scores missing Income with the NA bin", {
  skip_if_not_installed("modeldata")
  cd <- miss_cd()
  m <- obwoe(cd, target = "bad", feature = "Income", algorithm = "jedi")
  r <- m$results$Income
  rows <- cd[is.na(cd$Income), ]
  out <- expect_silent(obwoe_apply(rows, m))
  expect_true(all(out$Income_bin == "NA"))
  expect_true(all(out$Income_woe == r$woe[length(r$bin)]))
  expect_equal(out$Income_woe[1], 1.2144, tolerance = 1e-4)
  # The SQL returns the same value for NULL.
  sql <- strsplit(as.character(obwoe_sql(m, dialect = "sqlite")), "\n")[[1]]
  expect_identical(
    grep("Income IS NULL THEN", sql, value = TRUE),
    sprintf("    WHEN Income IS NULL THEN %s", OptimalBinningWoE:::.ob_sql_num(r$woe[length(r$bin)]))
  )
})

test_that("SQL run in SQLite equals obwoe_apply() on every credit_data row", {
  skip_if_not_installed("modeldata")
  skip_if_not_installed("RSQLite")
  skip_if_not_installed("DBI")
  cd <- miss_cd()
  m <- suppressWarnings(obwoe(cd, target = "bad", algorithm = "jedi"))
  expect_true(all(m$summary$n_na[m$summary$feature %in% c("Income", "Home")] > 0))
  ref <- obwoe_apply(cd, m)
  con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
  on.exit(DBI::dbDisconnect(con), add = TRUE)
  tbl <- cd
  for (v in names(tbl)) if (is.factor(tbl[[v]])) tbl[[v]] <- as.character(tbl[[v]])
  DBI::dbWriteTable(con, "cd", tbl)
  got <- DBI::dbGetQuery(con, as.character(obwoe_sql(m,
    table = "cd", dialect = "sqlite", output = "both"
  )))
  for (f in m$summary$feature) {
    expect_identical(
      max(abs(got[[paste0(f, "_woe")]] - ref[[paste0(f, "_woe")]])), 0,
      info = f
    )
    expect_identical(got[[paste0(f, "_bin")]], ref[[paste0(f, "_bin")]], info = f)
  }
})

test_that("a feature without NA at fit time scores NA at na_woe, with a warning", {
  skip_if_not_installed("modeldata")
  cd <- miss_cd()
  obs <- cd[!is.na(cd$Income) & !is.na(cd$Home), ]
  m <- quiet_constraints(
    obwoe(obs, target = "bad", feature = c("Income", "Home"), algorithm = "jedi")
  )
  expect_false(any(m$results$Income$is_na_bin))
  expect_false(any(m$results$Home$is_na_bin))
  nd <- data.frame(
    Income = c(NA, NA, NA, 100, 120),
    Home = c("owner", "rent", "owner", NA, NA)
  )
  expect_warning(
    out <- obwoe_apply(nd, m, na_woe = -0.25),
    "NA values in features without a missing-value bin were scored at na_woe = -0.25: Income \\(3 rows\\), Home \\(2 rows\\)"
  )
  expect_identical(out$Income_woe[1:3], rep(-0.25, 3))
  expect_identical(out$Home_woe[4:5], rep(-0.25, 2))
  expect_true(all(is.na(out$Income_bin[1:3])))
  sql <- obwoe_sql(m, style = "case", comment = FALSE, na_value = -0.25)
  expect_equal(sql_eval_case_num(sql[["Income_woe"]], NA_real_, "Income"), -0.25)
  expect_equal(sql_eval_case_num(sql[["Home_woe"]], NA_character_, "Home"), -0.25)
})

test_that("step_obwoe bake equals obwoe_apply for missing values", {
  skip_if_not_installed("modeldata")
  skip_if_not_installed("recipes")
  cd <- miss_cd()
  d <- cd[, c("Income", "Home", "Assets", "bad")]
  m <- quiet_constraints(obwoe(d, target = "bad", algorithm = "jedi", max_bins = 7))
  rec <- quiet_constraints(recipes::prep(
    step_obwoe(recipes::recipe(bad ~ ., data = d), recipes::all_predictors(),
      outcome = "bad", algorithm = "jedi", max_bins = 7
    ),
    training = d
  ))
  nd <- d[is.na(d$Income) | is.na(d$Home) | is.na(d$Assets), ]
  nd <- rbind(nd, data.frame(Income = 50, Home = "NA", Assets = NA, bad = 0L))
  baked <- recipes::bake(rec, new_data = nd)
  ref <- obwoe_apply(nd, m)
  for (f in c("Income", "Home", "Assets")) {
    expect_identical(baked[[f]], ref[[paste0(f, "_woe")]], info = f)
  }
  na_home <- m$results$Home$woe[m$results$Home$is_na_bin]
  expect_identical(baked$Home[nrow(nd)], na_home)
})

test_that("a multinomial target gives the NA bin one-vs-rest WoE per class", {
  skip_if_not_installed("modeldata")
  cd <- miss_cd()
  set.seed(2)
  cd$y3 <- ifelse(cd$bad == 1L, 2L, sample(0:1, nrow(cd), TRUE))
  m <- obwoe(cd[, c("Income", "y3")], "y3", "Income")
  r <- m$results$Income
  J <- length(r$bin)
  expect_identical(m$algorithm, "jedi_mwoe")
  expect_identical(r$is_na_bin[J], TRUE)
  miss <- is.na(cd$Income)
  expect_equal(unname(r$class_counts[J, ]), tabulate(cd$y3[miss] + 1L, 3))
  for (k in 0:2) {
    b <- sum(cd$y3[miss] == k)
    expect_equal(r$woe[J, k + 1L],
      miss_closed_woe(b, sum(miss) - b, sum(cd$y3 == k), sum(cd$y3 != k), J),
      tolerance = 1e-12, info = k
    )
  }
  expect_equal(m$summary$total_iv, sum(r$iv), tolerance = 1e-12)
})

test_that("obwoe_scorecard gives the NA bin points and no unseen warning", {
  skip_if_not_installed("modeldata")
  cd <- miss_cd()
  sc <- suppressWarnings(obwoe_scorecard(cd, "bad", seed = 1,
    screening = list(require_monotonic = "none"),
    control = list(corr_cutoff = 1, drop_negative = FALSE)
  ))
  skip_if_not("Income" %in% sc$final)
  pts <- sc$points[sc$points$variable == "Income", ]
  expect_identical(pts$bin[nrow(pts)], "NA")
  expect_false(any(grepl("fell in no fitted bin", sc$warnings)))
  nd <- cd[is.na(cd$Income), ][1:5, ]
  bins <- obwoe_apply(nd, sc$binning, keep_original = FALSE)
  expect_true(all(bins$Income_bin == "NA"))
  expect_identical(
    predict(sc, nd, type = "card"),
    OptimalBinningWoE:::.ob_card_score(bins, sc$points, sc$final)
  )
})

test_that("gains, selection and plots carry the NA bin", {
  skip_if_not_installed("modeldata")
  cd <- miss_cd()
  m <- obwoe(cd, target = "bad", feature = c("Income", "Seniority"), algorithm = "jedi")
  r <- m$results$Income
  J <- length(r$bin)
  g <- obwoe_gains(m, feature = "Income")
  expect_identical(as.character(g$table$bin[J]), "NA")
  expect_equal(sum(g$table$count), 4454)
  sel <- as.data.frame(obwoe_select(m, detail = "full"))
  inc <- sel[sel$feature == "Income", ]
  expect_identical(inc$bin[J], "NA")
  expect_equal(inc$count[J], 381)
  # The NA bin is outside the bin order: the six intervals decrease.
  expect_true(all(inc$monotonic))
  expect_identical(inc$monotonic_direction[1], "decreasing")
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off(), add = TRUE)
  expect_no_error(plot(m, type = "woe", feature = "Income"))
  expect_no_error(plot(m, type = "bins", feature = "Income"))
})

test_that("objects fitted by 1.15.0 score as they did", {
  skip_on_cran()
  legacy <- readRDS(test_path("fixtures", "legacy-1.15.0.rds"))
  # A step prepped by 1.15.0 bakes the same values and reports na_woe use.
  expect_warning(
    baked <- recipes::bake(legacy$step, new_data = legacy$step_data),
    "scored at na_woe = -0.5: Income \\(6 rows\\), Home \\(4 rows\\)"
  )
  expect_identical(baked, legacy$bake)
  for (nm in names(legacy$fits)) {
    fit <- legacy$fits[[nm]]
    expect_null(fit$results[[1]]$is_na_bin)
    out <- suppressWarnings(obwoe_apply(legacy$data[[nm]], fit, na_woe = -0.5))
    expect_identical(out, legacy$apply[[nm]], info = nm)
    sql <- as.character(obwoe_sql(fit, style = "case", comment = FALSE, na_value = -0.5))
    expect_identical(sql, legacy$sql[[nm]], info = nm)
  }
})

test_that("a pure missing-value bin does not reject a feature in selection", {
  skip_if_not_installed("modeldata")
  cd <- miss_cd()
  expect_warning(
    m <- obwoe(cd, target = "bad", feature = c("Job", "Marital", "Income"), algorithm = "jedi"),
    "do not meet the binning constraints.*: Job, Marital\\."
  )
  # Job: 2 missing rows, both events; Marital: 1 missing row, a non-event.
  na_counts <- function(f) {
    r <- m$results[[f]]
    c(r$count[r$is_na_bin], r$count_pos[r$is_na_bin], r$count_neg[r$is_na_bin])
  }
  expect_equal(na_counts("Job"), c(2, 2, 0))
  expect_equal(na_counts("Marital"), c(1, 0, 1))
  sel <- as.data.frame(obwoe_select(m))
  rownames(sel) <- sel$feature
  expect_identical(sel[c("Job", "Marital", "Income"), "n_degenerate_bins"], c(0L, 0L, 0L))
  expect_true(all(sel[c("Job", "Marital"), "selected"]))
  expect_identical(sel[c("Job", "Marital"), "reason"], c("OK", "OK"))
  expect_equal(sel["Job", "total_iv"], 0.3349085, tolerance = 1e-6)
})

test_that("degenerate engine bins still reject a feature that has a missing-value bin", {
  set.seed(5)
  n <- 600
  g <- c(rep("always_bad", 40), sample(c("a", "b", "c"), n - 40, TRUE))
  y <- c(rep(1L, 40), rbinom(n - 40, 1, 0.3))
  # Three missing rows, all non-events: a pure missing-value bin.
  g[41:43] <- NA
  y[41:43] <- 0L
  m <- obwoe(data.frame(g = g, target = y), target = "target", max_bins = 4)
  r <- m$results$g
  expect_identical(r$bin[r$is_na_bin], "NA")
  expect_equal(r$count_neg[r$is_na_bin], 3)
  expect_equal(r$count_pos[r$bin == "always_bad"], 40)
  expect_equal(r$count_neg[r$bin == "always_bad"], 0)
  sel <- as.data.frame(obwoe_select(m, iv_max = Inf))
  # Only always_bad counts; the pure missing-value bin does not.
  expect_identical(sel$n_degenerate_bins, 1L)
  expect_false(sel$selected)
  expect_identical(sel$reason, "DEGENERATE_BIN")
  loose <- as.data.frame(obwoe_select(m, iv_max = Inf, allow_degenerate = TRUE))
  expect_true(loose$selected)
})

test_that("n_degenerate_bins leaves out the missing-value and special-value bins", {
  set.seed(1)
  x <- c(rnorm(500), rep(-999, 4), rep(NA, 3))
  y <- c(rbinom(500, 1, plogis(x[1:500])), rep(1L, 4), rep(0L, 3))
  m <- obwoe(data.frame(x = x, target = y), target = "target",
    algorithm = "jedi", control = control.obwoe(special_values = -999)
  )
  r <- m$results$x
  pure <- r$count_pos == 0 | r$count_neg == 0
  # The special-value bin holds 4 events, the NA bin 3 non-events.
  expect_identical(which(pure), which(r$is_special_bin | r$is_na_bin))
  expect_equal(r$count_pos[r$is_special_bin], 4)
  expect_equal(r$count_neg[r$is_na_bin], 3)
  sel <- as.data.frame(obwoe_select(m, iv_max = Inf))
  expect_identical(sel$n_degenerate_bins, 0L)
  expect_false(grepl("DEGENERATE_BIN", sel$reason))
  full <- as.data.frame(obwoe_select(m, iv_max = Inf, detail = "full"))
  expect_identical(
    sel$n_degenerate_bins,
    sum((full$pos == 0 | full$neg == 0) & !full$is_na_bin & !full$is_special_bin)
  )
})

test_that("the scorecard keeps Job and Marital and scores missing values at their bins", {
  skip_if_not_installed("modeldata")
  cd <- miss_cd()
  sc <- suppressWarnings(obwoe_scorecard(cd,
    target = "bad", seed = 1,
    binning = list(algorithm = "jedi")
  ))
  expect_true(all(c("Job", "Marital", "Income") %in% sc$final))
  scr <- as.data.frame(sc$screening)
  expect_identical(scr$stage[scr$feature == "Job"], "in_model")
  expect_identical(scr$stage[scr$feature == "Marital"], "in_model")
  pt <- as.data.frame(sc$points)
  na_pts <- function(v) pt$points[pt$variable == v & pt$bin == "NA"]
  expect_identical(c(na_pts("Job"), na_pts("Marital"), na_pts("Income")), c(7, 54, 16))
  # One complete row and the same row with Job, Marital and Income missing:
  # the cards differ by the points of the NA bins against the observed bins.
  ref <- cd[stats::complete.cases(cd), ][1, ]
  nar <- ref
  nar[c("Job", "Marital", "Income")] <- NA
  card <- predict(sc, rbind(ref, nar), type = "card")
  ap <- obwoe_apply(ref, sc$binning)
  obs_pts <- vapply(c("Job", "Marital", "Income"), function(v) {
    pt$points[pt$variable == v & pt$bin == as.character(ap[[paste0(v, "_bin")]])]
  }, numeric(1))
  expect_equal(card[2] - card[1], sum(c(7, 54, 16)) - sum(obs_pts))
})

test_that("selection measures bin size on the engine bins, as the obwoe() summary", {
  skip_if_not_installed("modeldata")
  cd <- miss_cd()
  m <- suppressWarnings(obwoe(cd, target = "bad", algorithm = "jedi"))
  sel <- as.data.frame(obwoe_select(m, min_bin_pct = 0.05))
  rownames(sel) <- sel$feature
  smry <- m$summary
  expect_identical(sel[smry$feature, "min_bin_pct"], smry$min_bin_pct)
  expect_identical(sel[smry$feature, "min_bin_count"], smry$min_bin_count)
  # Assets: 47 missing rows (1.06% of all rows) and a smallest engine bin of
  # 291 of the 4407 non-missing rows.
  r <- m$results$Assets
  expect_equal(r$count[r$is_na_bin], 47)
  expect_identical(sel["Assets", "min_bin_count"], 291L)
  expect_identical(sel["Assets", "min_bin_pct"], 291 / 4407)
  expect_true(sel["Assets", "selected"])
  expect_identical(sel["Assets", "reason"], "OK")
  # Home: a smallest engine bin of 20 of the 4448 non-missing rows.
  expect_identical(sel["Home", "min_bin_pct"], 20 / 4448)
  expect_false(sel["Home", "selected"])
  expect_identical(sel["Home", "reason"], "SMALL_BIN")
  expect_false(any(sel$selected & sel$min_bin_pct < 0.05))
  # The Excellent tier reads the same size: Assets has every bin of at
  # least 5% once its missing-value bin is set aside.
  dflt <- as.data.frame(obwoe_select(m))
  rownames(dflt) <- dflt$feature
  expect_lt(min(r$count) / sum(r$count), 0.05)
  expect_identical(as.character(dflt["Assets", "quality"]), "Excellent")
  exc <- dflt[as.character(dflt$quality) == "Excellent", ]
  expect_true(all(exc$min_bin_pct >= 0.05))
})

test_that("a small special-value bin does not trigger SMALL_BIN", {
  set.seed(1)
  x <- c(rnorm(500), rep(-999, 4), rep(NA, 3))
  y <- c(rbinom(500, 1, plogis(x[1:500])), rbinom(4, 1, 0.5), rbinom(3, 1, 0.5))
  m <- obwoe(data.frame(x = x, target = y), target = "target",
    algorithm = "jedi", control = control.obwoe(special_values = -999)
  )
  r <- m$results$x
  eng <- !r$is_special_bin & !r$is_na_bin
  sel <- as.data.frame(obwoe_select(m, iv_max = Inf, min_bin_pct = 0.02))
  expect_identical(sel$min_bin_pct, min(r$count[eng]) / 500)
  expect_identical(sel$min_bin_pct, m$summary$min_bin_pct)
  expect_gt(sel$min_bin_pct, 0.02)
  # The 4-row special-value bin is 0.79% of all rows.
  expect_equal(r$count[r$is_special_bin], 4)
  expect_lt(min(r$count) / sum(r$count), 0.02)
  expect_false(grepl("SMALL_BIN", sel$reason))
})

test_that("an undefined IV is reported as IV_UNDEFINED, not IV_BELOW_MIN", {
  skip_if_not_installed("modeldata")
  cd <- miss_cd()
  m0 <- suppressWarnings(obwoe(cd,
    target = "bad", feature = c("Job", "Income"), algorithm = "jedi",
    control = control.obwoe(woe_smoothing = 0)
  ))
  expect_true(is.na(m0$summary$total_iv[m0$summary$feature == "Job"]))
  s0 <- as.data.frame(obwoe_select(m0, iv_min = 0))
  rownames(s0) <- s0$feature
  expect_identical(s0[c("Job", "Income"), "reason"], c("IV_UNDEFINED", "OK"))
  expect_identical(s0["Job", "selected"], FALSE)
  expect_identical(as.character(s0["Job", "iv_class"]), "Undefined")
  expect_match(s0["Job", "reason_desc"], "Information Value is undefined")
  # With the default smoothing the IV of Job is finite and Job passes.
  m1 <- suppressWarnings(obwoe(cd,
    target = "bad", feature = "Job", algorithm = "jedi"
  ))
  s1 <- as.data.frame(obwoe_select(m1))
  expect_identical(s1$reason, "OK")
  expect_equal(s1$total_iv, 0.3349085, tolerance = 1e-6)
})
