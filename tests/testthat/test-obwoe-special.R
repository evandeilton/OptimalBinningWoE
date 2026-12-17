# Arquivo pesado: roda no CI e localmente (NOT_CRAN=true), mas não no CRAN,
# para manter o check do CRAN abaixo de 10 minutos no Windows.
skip_on_cran()

# Special values of a numerical feature are set aside before the engine runs
# and get one bin each, labeled "special:<value>", after the interval bins and
# before the missing-value bin. Scoring functions route them by exact
# equality before any interval.

# credit_data with a 0/1 event column. Income: 381 missing, 153 rows of 100,
# 114 of 150, no 0. Assets: 47 missing, many 0.
sp_cd <- function() {
  data(credit_data, package = "modeldata", envir = environment())
  cd <- credit_data
  cd$bad <- as.integer(cd$Status == "bad")
  cd$Status <- NULL
  cd
}

# Algorithms for numerical features with a binary target.
sp_algorithms <- function() {
  al <- obwoe_algorithms()
  al$algorithm[al$numerical & !al$multinomial]
}

# Fit quietly; engine diagnostics and constraint warnings are not under test.
sp_fit <- function(df, feature, algorithm = "jedi", special = NULL, ...) {
  set.seed(1)
  suppressWarnings(obwoe(df[, c(feature, "bad")], "bad", feature,
    algorithm = algorithm,
    control = control.obwoe(special_values = special, ...)
  ))
}

# Bin of every row, re-derived from the cut points and the special bins:
# intervals (lower, upper], then special codes, then the NA bin.
sp_bin_of <- function(x, r) {
  sp <- which(r$is_special_bin)
  J0 <- length(r$bin) - length(sp) - any(r$is_na_bin)
  out <- findInterval(x, r$cutpoints, left.open = TRUE) + 1L
  hit <- match(x, r$special_value[sp])
  out[!is.na(hit)] <- J0 + hit[!is.na(hit)]
  out[is.na(x)] <- which(r$is_na_bin)
  out
}

# WoE and IV of the reporting convention from per-bin counts.
sp_closed <- function(b, g, a = 0.5) {
  J <- length(b)
  p <- (b + a) / (sum(b) + a * J)
  q <- (g + a) / (sum(g) + a * J)
  list(woe = log(p / q), iv = (p - q) * log(p / q))
}

test_that("every numerical engine gets special bins with closed-form WoE", {
  skip_if_not_installed("modeldata")
  cd <- sp_cd()
  spv <- c(150, 0, 100)
  keep <- !is.na(cd$Income) & !cd$Income %in% spv
  for (a in sp_algorithms()) {
    fit <- sp_fit(cd, "Income", a, spv)
    r <- fit$results$Income
    J <- length(r$bin)
    expect_null(r$error, label = a)
    # Cut points are those of the engine on the rows neither missing nor special.
    ref <- sp_fit(cd[keep, ], "Income", a)$results$Income
    expect_identical(r$cutpoints, ref$cutpoints, info = a)
    expect_length(r$cutpoints, J - 4L)
    # 0 is absent from the data: two special bins, in increasing order.
    expect_identical(r$bin[(J - 2L):J], c("special:100", "special:150", "NA"), info = a)
    expect_identical(r$is_special_bin, c(rep(FALSE, J - 3L), TRUE, TRUE, FALSE))
    expect_identical(r$is_na_bin, c(rep(FALSE, J - 1L), TRUE))
    expect_identical(r$special_value, c(rep(NA_real_, J - 3L), 100, 150, NA))
    expect_identical(r$count[(J - 2L):J], c(153L, 114L, 381L), info = a)
    expect_equal(r$count_pos[J - 2L], sum(cd$bad[cd$Income %in% 100]), info = a)
    expect_equal(r$count_pos[J - 1L], sum(cd$bad[cd$Income %in% 150]), info = a)
    expect_equal(sum(r$count), nrow(cd), info = a)
    # Counts and the closed form of every bin, from bins re-derived here.
    bin <- sp_bin_of(cd$Income, r)
    b <- tabulate(bin[cd$bad == 1L], J)
    g <- tabulate(bin[cd$bad == 0L], J)
    expect_equal(r$count_pos, b, info = a)
    expect_equal(r$count_neg, g, info = a)
    cf <- sp_closed(b, g)
    expect_equal(r$woe, cf$woe, tolerance = 1e-12, info = a)
    expect_equal(r$iv, cf$iv, tolerance = 1e-12, info = a)
    expect_equal(r$total_iv, sum(cf$iv), tolerance = 1e-12, info = a)
    # Engine values are not defined for the bins the engine did not see.
    expect_true(all(is.na(r$woe_engine[(J - 2L):J])), info = a)
    expect_false(any(r$below_cutoff[(J - 2L):J]), info = a)
    s <- fit$summary
    expect_identical(s$n_special, 267L, info = a)
    expect_identical(s$n_na, 381L, info = a)
    expect_identical(s$n_bins, J, info = a)
  }
})

test_that("special bins are left out of the size and monotonicity checks", {
  skip_if_not_installed("modeldata")
  cd <- sp_cd()
  fit <- sp_fit(cd, "Income", "jedi", c(100, 959))
  r <- fit$results$Income
  s <- fit$summary
  reg <- !r$is_special_bin & !r$is_na_bin
  # The one-row special bin of 959 does not make the feature fail.
  expect_identical(r$count[r$bin == "special:959"], 1L)
  expect_identical(s$min_bin_count, min(r$count[reg]))
  expect_equal(s$min_bin_pct, min(r$count[reg]) / sum(r$count[reg]), tolerance = 1e-15)
  rate <- r$count_pos[reg] / r$count[reg]
  expect_true(all(diff(rate) < 0))
  expect_true(s$monotonic)
  expect_identical(s$n_monotonic_violations, 0L)
  expect_identical(s$n_equal_adjacent, 0L)
  expect_true(s$constraints_met)
  # The same bins with the special flags dropped count as bins of the order.
  chk <- OptimalBinningWoE:::.ob_constraint_check(
    r[c("count", "count_pos", "is_na_bin")], "numerical", control.obwoe(), 2L, 7L
  )
  # Both special bins hold less than 5% of those rows.
  expect_identical(chk$summary$n_bins_below_cutoff, 2L)
})

test_that("obwoe_apply() routes special values before the intervals", {
  skip_if_not_installed("modeldata")
  cd <- sp_cd()
  fit <- sp_fit(cd, "Income", "jedi", c(0, 100, 150))
  r <- fit$results$Income
  J <- length(r$bin)
  cp <- r$cutpoints
  nd <- data.frame(Income = c(NA, NaN, 100, 150, 0, cp, 99.5, 100.5, 1e6))
  out <- expect_silent(obwoe_apply(nd, fit))
  near <- findInterval(c(99.5, 100.5), cp, left.open = TRUE) + 1L
  idx <- c(J, J, J - 2L, J - 1L, 1L, seq_along(cp), near, J - 3L)
  expect_identical(out$Income_bin, r$bin[idx])
  expect_identical(out$Income_woe, r$woe[idx])
  # Training rows score with the WoE of the bin they were counted in.
  tr <- obwoe_apply(cd, fit)
  expect_identical(tr$Income_woe, r$woe[sp_bin_of(cd$Income, r)])
})

test_that("a special value equal to a cut point is scored by its own bin", {
  set.seed(3)
  x <- rep(0:100, 20)
  y <- rbinom(length(x), 1, plogis(-2 + x / 40))
  df <- data.frame(x = x, bad = y)
  fit <- sp_fit(df, "x", "ewb", 40, bin_cutoff = 0.02)
  r <- fit$results$x
  # The equal-width cuts of the other rows include 40 itself.
  ref <- sp_fit(df[x != 40, ], "x", "ewb", bin_cutoff = 0.02)$results$x
  expect_identical(r$cutpoints, ref$cutpoints)
  expect_true(40 %in% r$cutpoints)
  expect_identical(r$bin[length(r$bin)], "special:40")
  expect_identical(r$count[length(r$bin)], 20L)
  nd <- data.frame(x = c(r$cutpoints, 39, 40.5, NA))
  expect_warning(
    ap <- obwoe_apply(nd, fit, na_woe = -2),
    "scored at na_woe = -2: x \\(1 rows\\)"
  )
  i40 <- match(40, r$cutpoints)
  expect_identical(ap$x_bin[i40], "special:40")
  expect_identical(ap$x_woe[i40], r$woe[length(r$bin)])
  # The other cut points close their own interval.
  other <- setdiff(seq_along(r$cutpoints), i40)
  expect_identical(ap$x_bin[other], r$bin[other])
  # The CASE expression routes 40 the same way in every dialect.
  for (dl in c("ansi", "duckdb", "sqlite", "bigquery")) {
    sql <- obwoe_sql(fit, style = "case", comment = FALSE, dialect = dl, na_value = -2)
    expect_identical(sql_eval_case_num(sql[["x_woe"]], nd$x, "x"), ap$x_woe, info = dl)
  }
  sql <- obwoe_sql(fit, style = "case", comment = FALSE, quote_identifiers = "never")
  lines <- trimws(strsplit(sql[["x_woe"]], "\n", fixed = TRUE)[[1]])
  expect_identical(lines[2:3], c(
    sprintf("WHEN x IS NULL THEN %s", OptimalBinningWoE:::.ob_sql_num(0)),
    sprintf("WHEN x = 40 THEN %s", OptimalBinningWoE:::.ob_sql_num(r$woe[length(r$bin)]))
  ))
  expect_match(
    obwoe_sql(fit, style = "case", comment = FALSE, dialect = "duckdb")[["x_woe"]],
    "WHEN x = 40e0 THEN", fixed = TRUE
  )
})

# Training rows, every cut point, every special code and NULLs, scored by
# the generated SQL in a database and by obwoe_apply().
sp_db_rows <- function(cd, fit) {
  r <- fit$results
  inc <- c(r$Income$cutpoints, 100, 150, 0, NA)
  ast <- c(r$Assets$cutpoints, 0, 1, NA)
  n <- max(length(inc), length(ast))
  extra <- data.frame(
    Income = rep_len(inc, n), Assets = rep_len(ast, n),
    Home = "rent", Seniority = 0L, bad = 0L
  )
  out <- rbind(cd[, names(extra)], extra)
  out$Home <- as.character(out$Home)
  out
}

sp_check_db <- function(con, dialect) {
  cd <- sp_cd()
  fit <- quiet_constraints(obwoe(cd, "bad", c("Income", "Assets", "Home", "Seniority"),
    algorithm = "jedi",
    control = control.obwoe(special_values = list(Income = c(100, 150), Assets = 0))
  ))
  expect_true(any(fit$results$Assets$is_special_bin))
  # Seniority holds zeros but is not named: no special bin.
  expect_true(any(cd$Seniority == 0))
  expect_false(any(fit$results$Seniority$is_special_bin))
  d <- sp_db_rows(cd, fit)
  ref <- obwoe_apply(d, fit)
  DBI::dbWriteTable(con, "d", d, overwrite = TRUE)
  for (eb in c(TRUE, FALSE)) {
    got <- DBI::dbGetQuery(con, as.character(obwoe_sql(fit,
      table = "d", dialect = dialect, output = "both", explicit_bounds = eb
    )))
    for (f in c("Income", "Assets", "Home", "Seniority")) {
      w <- paste0(f, "_woe")
      expect_identical(max(abs(got[[w]] - ref[[w]])), 0, info = paste(dialect, f))
      expect_identical(got[[paste0(f, "_bin")]], ref[[paste0(f, "_bin")]],
        info = paste(dialect, f)
      )
    }
  }
  expect_true(all(ref$Income_bin[d$Income %in% 100] == "special:100"))
  expect_true(all(ref$Assets_bin[d$Assets %in% 0] == "special:0"))
}

test_that("SQL run in SQLite equals obwoe_apply() with special values", {
  skip_if_not_installed("modeldata")
  skip_if_not_installed("RSQLite")
  skip_if_not_installed("DBI")
  con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
  on.exit(DBI::dbDisconnect(con), add = TRUE)
  sp_check_db(con, "sqlite")
})

test_that("SQL run in DuckDB equals obwoe_apply() with special values", {
  skip_if_not_installed("modeldata")
  skip_if_not_installed("duckdb")
  skip_if_not_installed("DBI")
  con <- duck_connect()
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  sp_check_db(con, "duckdb")
})

test_that("step_obwoe() bakes special values as obwoe_apply() scores them", {
  skip_if_not_installed("modeldata")
  skip_if_not_installed("recipes")
  cd <- sp_cd()
  d <- cd[, c("Income", "Assets", "Home", "bad")]
  ctrl <- control.obwoe(special_values = list(Income = c(100, 150), Assets = 0))
  m <- quiet_constraints(obwoe(d, "bad", algorithm = "jedi", control = ctrl))
  rec <- quiet_constraints(recipes::prep(
    step_obwoe(recipes::recipe(bad ~ ., data = d), recipes::all_predictors(),
      outcome = "bad", algorithm = "jedi", max_bins = 7, control = ctrl
    ),
    training = d
  ))
  nd <- rbind(d, data.frame(Income = c(100, 150, 0, NA), Assets = c(0, 0, NA, 1),
    Home = "rent", bad = 0L))
  baked <- recipes::bake(rec, new_data = nd)
  ref <- obwoe_apply(nd, m)
  for (f in c("Income", "Assets", "Home")) {
    expect_identical(baked[[f]], ref[[paste0(f, "_woe")]], info = f)
  }
  td <- recipes::tidy(rec, number = 1)
  inc <- td[td$terms == "Income", ]
  expect_identical(inc$is_special_bin, m$results$Income$is_special_bin)
  expect_identical(inc$bin[inc$is_special_bin], c("special:100", "special:150"))
  expect_false(any(td$is_special_bin[td$terms == "Home"]))
  # The step's SQL carries the special branches too.
  sql <- obwoe_sql(rec, style = "case", comment = FALSE, quote_identifiers = "never")
  expect_identical(
    sql_eval_case_num(sql[["Income_woe"]], nd$Income, "Income"), ref$Income_woe
  )
  # Naming a variable that is not selected is an error at prep().
  bad_ctrl <- control.obwoe(special_values = list(Debt = 0))
  expect_error(
    recipes::prep(step_obwoe(recipes::recipe(bad ~ ., data = d),
      recipes::all_predictors(),
      outcome = "bad", control = bad_ctrl
    ), training = d),
    "not binned in this call: Debt"
  )
})

test_that("scorecard points and points SQL carry the special bins", {
  skip_if_not_installed("modeldata")
  skip_if_not_installed("RSQLite")
  skip_if_not_installed("DBI")
  cd <- sp_cd()
  sc <- suppressWarnings(obwoe_scorecard(cd, "bad", seed = 1,
    binning = list(
      algorithm = "jedi",
      control = control.obwoe(special_values = list(Income = c(100, 150)))
    ),
    screening = list(require_monotonic = "none"),
    control = list(corr_cutoff = 1, drop_negative = FALSE)
  ))
  skip_if_not("Income" %in% sc$final)
  pts <- sc$points[sc$points$variable == "Income", ]
  J <- nrow(pts)
  expect_identical(pts$bin[(J - 2L):J], c("special:100", "special:150", "NA"))
  expect_true(all(is.na(pts$bin_lower[(J - 2L):J])))
  expect_identical(pts$bin_upper[J - 3L], Inf)
  nd <- cd[c(
    which(cd$Income %in% 100)[1:2], which(cd$Income %in% 150)[1:2],
    which(is.na(cd$Income))[1:2], 1:20
  ), ]
  bins <- obwoe_apply(nd, sc$binning, keep_original = FALSE)
  expect_identical(bins$Income_bin[1:2], rep("special:100", 2))
  card <- predict(sc, nd, type = "card")
  expect_identical(card, OptimalBinningWoE:::.ob_card_score(bins, sc$points, sc$final))
  # Points SQL executed in SQLite gives the card score of every row.
  tbl <- nd
  for (v in names(tbl)) if (is.factor(tbl[[v]])) tbl[[v]] <- as.character(tbl[[v]])
  con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
  on.exit(DBI::dbDisconnect(con), add = TRUE)
  DBI::dbWriteTable(con, "app", tbl)
  sql <- OptimalBinningWoE:::.ob_points_sql(sc, table = "app", dialect = "sqlite")
  expect_match(sql, "WHEN Income = 100 THEN", fixed = TRUE)
  got <- DBI::dbGetQuery(con, sql)
  expect_identical(as.numeric(got$score), as.numeric(card))
  expect_identical(
    as.numeric(got$Income_points[1:2]),
    rep(as.numeric(pts$points[J - 2L]), 2)
  )
})

test_that("gains, selection, summary and plots carry the special bins", {
  skip_if_not_installed("modeldata")
  cd <- sp_cd()
  m <- quiet_constraints(obwoe(cd, "bad", c("Income", "Seniority"),
    algorithm = "jedi", control = control.obwoe(special_values = list(Income = c(100, 150)))
  ))
  r <- m$results$Income
  J <- length(r$bin)
  g <- obwoe_gains(m, feature = "Income")
  expect_identical(g$table$is_special_bin, r$is_special_bin)
  expect_equal(sum(g$table$count), nrow(cd))
  expect_equal(g$metrics$total_iv, r$total_iv, tolerance = 1e-15)
  # From a scored data frame the special bins are recognized by their labels.
  ap <- obwoe_apply(cd, m)
  g2 <- obwoe_gains(ap, target = cd$bad, feature = "Income", sort_by = "bin")
  expect_identical(
    sort(as.character(g2$table$bin[g2$table$is_special_bin])),
    c("special:100", "special:150")
  )
  sel <- as.data.frame(obwoe_select(m, detail = "full"))
  inc <- sel[sel$feature == "Income", ]
  expect_identical(inc$is_special_bin, r$is_special_bin)
  expect_true(all(is.na(inc$bin_lower[(J - 2L):J])))
  expect_identical(inc$bin_upper[J - 3L], Inf)
  # Monotonicity reads the interval bins only.
  rate <- r$count_pos / r$count
  reg <- !r$is_special_bin & !r$is_na_bin
  expect_true(all(diff(rate[reg]) < 0))
  expect_true(all(inc$monotonic))
  expect_identical(inc$monotonic_direction[1], "decreasing")
  s <- summary(m)$feature_summary
  expect_identical(s$n_special[s$feature == "Income"], 267L)
  expect_identical(s$n_special[s$feature == "Seniority"], 0L)
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off(), add = TRUE)
  expect_no_error(plot(m, type = "woe", feature = "Income"))
  expect_no_error(plot(m, type = "bins", feature = "Income"))
})

test_that("enforce_constraints never merges a special bin", {
  # Engine bins of 250, 30, 320 and 400 rows with rates 0.1, 0.4, 0.5, 0.6
  # (cut points fixed by a mocked engine), 10 rows of -1 and 5 of 9999
  # (special) and 200 missing rows. Only the 30-row bin (3%) is merged.
  ev <- c(25L, 12L, 160L, 240L)
  size <- c(250L, 30L, 320L, 400L)
  y <- unlist(Map(function(e, m) rep(c(1L, 0L), c(e, m - e)), ev, size))
  d <- rbind(
    data.frame(x = seq_along(y), y = y),
    data.frame(x = -1, y = rep(c(1L, 0L), c(8L, 2L))),
    data.frame(x = 9999, y = rep(c(1L, 0L), c(1L, 4L))),
    data.frame(x = NA_real_, y = rep(c(1L, 0L), c(60L, 140L)))
  )
  seen <- NULL
  fixed_fit <- function(ctrl) {
    testthat::with_mocked_bindings(
      obwoe(d, "y", "x", algorithm = "dp", control = ctrl),
      .dispatch_algorithm = function(...) {
        seen <<- list(...)$feat_vec
        list(
          bin = OptimalBinningWoE:::.ob_interval_labels(c(250, 280, 600)),
          cutpoints = c(250, 280, 600), converged = TRUE, iterations = 0L
        )
      }
    )
  }
  ctrl <- list(special_values = c(-1, 9999))
  base <- quiet_constraints(fixed_fit(do.call(control.obwoe, ctrl)))
  # The engine sees neither missing nor special rows.
  expect_identical(seen, as.numeric(seq_along(y)))
  rb <- base$results$x
  expect_identical(rb$below_cutoff, c(FALSE, TRUE, FALSE, FALSE, FALSE, FALSE, FALSE))
  fit <- NULL
  expect_no_warning(fit <- fixed_fit(do.call(control.obwoe,
    c(ctrl, enforce_constraints = TRUE)
  )))
  r <- fit$results$x
  expect_identical(r$n_post_merges, 1L)
  expect_identical(r$cutpoints, c(250, 600))
  expect_identical(r$bin, c(
    OptimalBinningWoE:::.ob_interval_labels(c(250, 600)),
    "special:-1", "special:9999", "NA"
  ))
  expect_identical(r$count, c(250L, 350L, 400L, 10L, 5L, 200L))
  expect_identical(r$count_pos, c(25L, 172L, 240L, 8L, 1L, 60L))
  expect_identical(r$is_special_bin, c(FALSE, FALSE, FALSE, TRUE, TRUE, FALSE))
  expect_true(fit$summary$constraints_met)
  expect_identical(fit$summary$n_special, 15L)
  cf <- sp_closed(r$count_pos, r$count_neg)
  expect_equal(r$woe, cf$woe, tolerance = 1e-14)
  ap <- obwoe_apply(data.frame(x = c(-1, 9999, 280, NA)), fit)
  expect_identical(ap$x_bin, r$bin[c(4L, 5L, 2L, 6L)])
})

test_that("a declared value absent from the data changes nothing", {
  skip_if_not_installed("modeldata")
  cd <- sp_cd()
  expect_false(any(cd$Income %in% c(0, -1)))
  a <- sp_fit(cd, "Income", "jedi", c(-1, 0))
  b <- sp_fit(cd, "Income", "jedi")
  expect_identical(a$results$Income, b$results$Income)
  expect_identical(a$summary$n_special, 0L)
  expect_false(any(b$results$Income$is_special_bin))
  expect_true(all(is.na(b$results$Income$special_value)))
  # At scoring time the absent code falls in its interval.
  out <- obwoe_apply(data.frame(Income = 0), a)
  expect_identical(out$Income_bin, "(-Inf;68]")
})

test_that("a numeric vector applies to numerical features only", {
  skip_if_not_installed("modeldata")
  cd <- sp_cd()
  d <- cd[, c("Assets", "Debt", "Home", "bad")]
  a <- quiet_constraints(obwoe(d, "bad", algorithm = "jedi",
    control = control.obwoe(special_values = 0)
  ))
  b <- quiet_constraints(obwoe(d, "bad", algorithm = "jedi"))
  expect_identical(a$results$Home$bin, b$results$Home$bin)
  expect_identical(a$results$Home$woe, b$results$Home$woe)
  expect_false(any(a$results$Home$is_special_bin))
  for (f in c("Assets", "Debt")) {
    r <- a$results[[f]]
    expect_identical(r$bin[r$is_special_bin], "special:0", info = f)
    expect_identical(r$count[r$is_special_bin], sum(d[[f]] %in% 0), info = f)
  }
  expect_identical(a$summary$n_special, c(sum(d$Assets %in% 0), sum(d$Debt %in% 0), 0L))
})

test_that("special_values is validated", {
  expect_null(control.obwoe()$special_values)
  expect_identical(control.obwoe(special_values = c(3L, -1L))$special_values, c(-1, 3))
  expect_identical(
    control.obwoe(special_values = list(a = 2, b = c(9, 1)))$special_values,
    list(a = 2, b = c(1, 9))
  )
  expect_error(control.obwoe(special_values = c(1, Inf)), "finite numbers")
  expect_error(control.obwoe(special_values = c(1, NA)), "finite numbers")
  expect_error(control.obwoe(special_values = NaN), "finite numbers")
  expect_error(control.obwoe(special_values = c(1, 1)), "must not repeat")
  expect_error(control.obwoe(special_values = c(0, -0)), "must not repeat")
  expect_error(control.obwoe(special_values = "0"), "must be numeric")
  expect_error(control.obwoe(special_values = factor(1)), "must be numeric")
  expect_error(control.obwoe(special_values = list(1)), "name every element")
  expect_error(
    control.obwoe(special_values = c(Assets = 0)),
    "A named 'special_values' vector is ambiguous: use list(<feature> = <codes>) for per-feature codes, or an unnamed vector for every numerical feature.",
    fixed = TRUE
  )
  expect_error(control.obwoe(special_values = list(a = 1, a = 2)), "each feature once")
  expect_error(control.obwoe(special_values = list(a = -Inf)), "\\[\\['a'\\]\\] must be finite")

  df <- data.frame(x = c(1:50, 1:50), z = rep(c("u", "v"), 50), bad = rep(0:1, 50))
  expect_error(
    obwoe(df, "bad", "x", control = control.obwoe(special_values = list(w = 1))),
    "not binned in this call: w"
  )
  expect_error(
    obwoe(df, "bad", c("x", "z"), control = control.obwoe(special_values = list(z = 1))),
    "numerical features only; categorical: z"
  )
})

test_that("a feature whose values are all special or missing fails alone", {
  df <- data.frame(x = rep(c(-1, NA), 50), u = rep(1:10, 10), bad = rep(0:1, 50))
  expect_warning(
    fit <- obwoe(df, "bad", c("x", "u"), algorithm = "ewb",
      control = control.obwoe(special_values = list(x = -1))
    ),
    "all values missing or special"
  )
  expect_true(fit$summary$error[fit$summary$feature == "x"])
  expect_identical(fit$summary$n_special[fit$summary$feature == "x"], 50L)
  expect_false(fit$summary$error[fit$summary$feature == "u"])
})

test_that("a multinomial target gives special bins one-vs-rest WoE", {
  skip_if_not_installed("modeldata")
  cd <- sp_cd()
  set.seed(2)
  cd$y3 <- ifelse(cd$bad == 1L, 2L, sample(0:1, nrow(cd), TRUE))
  m <- suppressWarnings(obwoe(cd[, c("Income", "y3")], "y3", "Income",
    control = control.obwoe(special_values = 100)
  ))
  r <- m$results$Income
  J <- length(r$bin)
  k <- which(r$is_special_bin)
  expect_identical(r$bin[k], "special:100")
  expect_identical(k, J - 1L)
  hit <- cd$Income %in% 100
  expect_equal(unname(r$class_counts[k, ]), tabulate(cd$y3[hit] + 1L, 3))
  for (cl in 0:2) {
    b <- r$class_counts[, cl + 1L]
    cf <- sp_closed(b, r$count - b)
    expect_equal(r$woe[, cl + 1L], cf$woe, tolerance = 1e-12, info = cl)
  }
})

test_that("controls and results without the special fields keep working", {
  skip_if_not_installed("modeldata")
  cd <- sp_cd()
  ctrl <- unclass(control.obwoe())
  ctrl$special_values <- NULL
  expect_false("special_values" %in% names(ctrl))
  a <- sp_fit(cd, "Income", "jedi")
  b <- suppressWarnings(obwoe(cd[, c("Income", "bad")], "bad", "Income",
    algorithm = "jedi", control = ctrl
  ))
  expect_identical(a$results$Income, b$results$Income)
  # A result stored without is_special_bin and special_value scores as before.
  old <- a
  old$results$Income$is_special_bin <- NULL
  old$results$Income$special_value <- NULL
  nd <- data.frame(Income = c(NA, 100, 68, 1e4))
  expect_identical(obwoe_apply(nd, old), obwoe_apply(nd, a))
  expect_identical(
    obwoe_sql(old, style = "case", comment = FALSE),
    obwoe_sql(a, style = "case", comment = FALSE)
  )
  expect_identical(
    obwoe_gains(old, "Income")$table$is_special_bin,
    rep(FALSE, length(a$results$Income$bin))
  )
})

test_that("special labels identify the code exactly", {
  near40 <- 40 + 2^-47
  tenth <- 0.1 + 0.2
  expect_false(near40 == 40)
  expect_false(tenth == 0.3)
  lab <- OptimalBinningWoE:::.ob_special_labels(c(40, near40, tenth, 0.3, -1, 1e6))
  expect_identical(lab[c(1L, 4L, 5L, 6L)], c("special:40", "special:0.3", "special:-1", "special:1000000"))
  expect_false(lab[2] == "special:40")
  expect_false(lab[3] == "special:0.3")
  expect_identical(anyDuplicated(lab), 0L)
  vals <- as.numeric(sub("^special:", "", lab))
  expect_identical(vals, c(40, near40, tenth, 0.3, -1, 1e6))

  # In a fit: the two codes are told apart and score by exact equality.
  set.seed(4)
  x <- c(rep(c(40, near40, tenth), each = 30), runif(600, 0, 100))
  df <- data.frame(x = x, bad = rbinom(length(x), 1, 0.3))
  fit <- sp_fit(df, "x", "ewb", c(tenth, 40, near40))
  r <- fit$results$x
  sp <- r$is_special_bin
  expect_identical(r$special_value[sp], sort(c(tenth, 40, near40)))
  expect_identical(as.numeric(sub("^special:", "", r$bin[sp])), r$special_value[sp])
  expect_identical(r$count[sp], c(30L, 30L, 30L))
  ap <- obwoe_apply(data.frame(x = c(40, near40, tenth, 0.3)), fit)
  expect_identical(ap$x_bin[1:3], r$bin[sp][c(2L, 3L, 1L)])
  expect_false(ap$x_bin[4] %in% r$bin[sp])
  sql <- obwoe_sql(fit, style = "case", comment = FALSE, quote_identifiers = "never")
  expect_identical(
    sql_eval_case_num(sql[["x_woe"]], c(40, near40, tenth, 0.3), "x"), ap$x_woe
  )
})
