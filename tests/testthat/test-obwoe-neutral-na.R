# A missing-value bin with fewer rows than min_level_count keeps its counts,
# but is scored at WoE 0, adds no IV and is flagged by neutral_na_bin.

nn_cd <- function() {
  data(credit_data, package = "modeldata", envir = environment())
  credit_data
}

# Fit with the event-level message and the constraint warning muffled.
nn_fit <- function(...) {
  suppressMessages(quiet_constraints(obwoe(...)))
}

# WoE and IV of the reporting convention (a = 0.5) over all bins.
nn_closed <- function(b, g, a = 0.5) {
  J <- length(b)
  p <- (b + a) / (sum(b) + a * J)
  q <- (g + a) / (sum(g) + a * J)
  list(woe = log(p / q), iv = (p - q) * log(p / q))
}

# Numerical feature with `k` missing rows whose target is `y_na`.
nn_num_data <- function(k, y_na = NULL, n = 1000, seed = 11) {
  set.seed(seed)
  x <- rnorm(n)
  y <- rbinom(n, 1, plogis(x))
  x[seq_len(k)] <- NA
  if (!is.null(y_na)) y[seq_len(k)] <- y_na
  data.frame(x = x, y = y)
}

test_that("credit_data Job and Marital: small missing-value bins score at WoE 0", {
  skip_if_not_installed("modeldata")
  cd <- nn_cd()
  m <- nn_fit(cd, "Status", c("Job", "Marital", "Income"), algorithm = "jedi")
  expected <- list(Job = c(n = 2, good = 0), Marital = c(n = 1, good = 1))
  for (f in names(expected)) {
    r <- m$results[[f]]
    J <- length(r$bin)
    miss <- is.na(cd[[f]])
    expect_identical(r$bin[J], "NA", info = f)
    expect_identical(r$neutral_na_bin, c(rep(FALSE, J - 1L), TRUE), info = f)
    expect_identical(r$woe[J], 0, info = f)
    expect_identical(r$iv[J], 0, info = f)
    # Counts are kept.
    expect_equal(r$count[J], unname(expected[[f]]["n"]), info = f)
    expect_equal(r$count_pos[J], unname(expected[[f]]["good"]), info = f)
    expect_equal(r$count_pos[J], sum(cd$Status[miss] == "good"), info = f)
    expect_equal(sum(r$count), nrow(cd), info = f)
    # The engine never saw the missing rows.
    expect_true(is.na(r$woe_engine[J]), info = f)
    # The other bins keep the closed form over all J bins.
    cf <- nn_closed(r$count_pos, r$count_neg)
    expect_equal(r$woe[-J], cf$woe[-J], tolerance = 1e-12, info = f)
    expect_equal(r$iv[-J], cf$iv[-J], tolerance = 1e-12, info = f)
    expect_equal(r$total_iv, sum(r$iv), tolerance = 1e-12, info = f)
    expect_identical(m$summary$total_iv[m$summary$feature == f], r$total_iv)
  }
  # Income has 381 missing rows: its bin keeps the estimated WoE.
  r <- m$results$Income
  J <- length(r$bin)
  expect_equal(r$count[J], 381)
  expect_false(r$neutral_na_bin[J])
  expect_lt(abs(r$woe[J] - (-1.2144)), 1e-4)
  expect_lt(abs(r$total_iv - 0.3920), 1e-4)
  expect_equal(r$total_iv, sum(r$iv), tolerance = 1e-12)
})

test_that("the rule applies below min_level_count rows: 19 vs 20 missing rows", {
  for (k in c(19L, 20L)) {
    d <- nn_num_data(k)
    r <- nn_fit(d, "y", "x", algorithm = "jedi")$results$x
    J <- length(r$bin)
    cf <- nn_closed(r$count_pos, r$count_neg)
    expect_equal(r$count[J], k)
    expect_identical(r$neutral_na_bin[J], k < 20L, info = k)
    if (k < 20L) {
      expect_identical(r$woe[J], 0)
      expect_identical(r$iv[J], 0)
    } else {
      expect_equal(r$woe[J], cf$woe[J], tolerance = 1e-12)
      expect_equal(r$iv[J], cf$iv[J], tolerance = 1e-12)
      expect_true(r$woe[J] != 0)
    }
    expect_equal(r$total_iv, sum(r$iv), tolerance = 1e-12)
  }
  # The threshold is min_level_count: 25 makes the 20-row bin neutral.
  r <- nn_fit(nn_num_data(20L), "y", "x",
    control = control.obwoe(min_level_count = 25)
  )$results$x
  expect_identical(r$woe[length(r$bin)], 0)
  expect_true(r$neutral_na_bin[length(r$bin)])
  # A categorical feature follows the same threshold.
  set.seed(4)
  v <- sample(c("a", "b", "c"), 1000, TRUE)
  y <- rbinom(1000, 1, ifelse(v == "a", 0.2, 0.5))
  for (k in c(19L, 20L)) {
    vk <- v
    vk[seq_len(k)] <- NA
    r <- nn_fit(data.frame(v = vk, y = y), "y", "v", algorithm = "jedi")$results$v
    J <- length(r$bin)
    expect_identical(r$neutral_na_bin[J], k < 20L, info = k)
    expect_identical(r$woe[J] == 0, k < 20L, info = k)
  }
})

test_that("min_level_count = 0 keeps the estimated WoE of a small missing-value bin", {
  skip_if_not_installed("modeldata")
  cd <- nn_cd()
  m <- nn_fit(cd, "Status", c("Job", "Marital"),
    algorithm = "jedi", control = control.obwoe(min_level_count = 0)
  )
  for (f in c("Job", "Marital")) {
    r <- m$results[[f]]
    J <- length(r$bin)
    cf <- nn_closed(r$count_pos, r$count_neg)
    expect_false(any(r$neutral_na_bin), info = f)
    expect_equal(r$woe, cf$woe, tolerance = 1e-12, info = f)
    expect_equal(r$iv, cf$iv, tolerance = 1e-12, info = f)
    expect_true(r$woe[J] != 0, info = f)
  }
  # Job's two missing rows have no "good" event: an empty cell again.
  expect_identical(m$summary$n_empty_cells[m$summary$feature == "Job"], 1L)
})

test_that("obwoe_apply(), SQLite SQL and step_obwoe score those rows at 0", {
  skip_if_not_installed("modeldata")
  skip_if_not_installed("recipes")
  skip_if_not_installed("RSQLite")
  skip_if_not_installed("DBI")
  cd <- nn_cd()
  feats <- c("Job", "Marital", "Income")
  d <- cd[, c("Status", feats)]
  m <- nn_fit(d, "Status", algorithm = "jedi")
  ap <- obwoe_apply(d, m)
  for (f in c("Job", "Marital")) {
    miss <- is.na(d[[f]])
    expect_identical(ap[[paste0(f, "_woe")]][miss], rep(0, sum(miss)), info = f)
    expect_true(all(ap[[paste0(f, "_bin")]][miss] == "NA"), info = f)
  }
  inc_na <- m$results$Income$woe[m$results$Income$is_na_bin]
  expect_true(all(ap$Income_woe[is.na(d$Income)] == inc_na))
  # SQL in SQLite: equal to obwoe_apply() on every row.
  con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
  on.exit(DBI::dbDisconnect(con), add = TRUE)
  tbl <- d
  for (v in names(tbl)) if (is.factor(tbl[[v]])) tbl[[v]] <- as.character(tbl[[v]])
  DBI::dbWriteTable(con, "cd", tbl)
  got <- DBI::dbGetQuery(con, as.character(obwoe_sql(m,
    table = "cd", dialect = "sqlite", output = "woe"
  )))
  for (f in feats) {
    w <- paste0(f, "_woe")
    expect_identical(max(abs(got[[w]] - ap[[w]])), 0, info = f)
  }
  expect_identical(got$Job_woe[is.na(d$Job)], c(0, 0))
  # Every dialect writes 0 for NULL in Job and Marital.
  dialects <- eval(formals(obwoe_sql)$dialect)
  for (dl in dialects) {
    sql <- as.character(obwoe_sql(m, dialect = dl, output = "woe", comment = FALSE))
    hits <- gregexpr("IS NULL THEN 0(e0)?\n", sql)[[1]]
    expect_identical(sum(hits > 0), 2L, info = dl)
  }
  # step_obwoe stores and bakes the same values.
  rec <- suppressMessages(quiet_constraints(recipes::prep(
    step_obwoe(recipes::recipe(Status ~ ., data = d), recipes::all_predictors(),
      outcome = "Status", algorithm = "jedi"
    ),
    training = d
  )))
  baked <- recipes::bake(rec, new_data = d)
  for (f in feats) {
    expect_identical(baked[[f]], ap[[paste0(f, "_woe")]], info = f)
  }
  td <- recipes::tidy(rec, number = 1)
  expect_identical(
    td$neutral_na_bin[td$is_na_bin],
    c(Job = TRUE, Marital = TRUE, Income = FALSE)[td$terms[td$is_na_bin]],
    ignore_attr = TRUE
  )
})

test_that("summary constraint columns count a missing-value bin only when its WoE is estimated", {
  # All missing rows are events: the missing-value bin has no non-event.
  small <- nn_fit(nn_num_data(10L, y_na = 1L), "y", "x", algorithm = "jedi")
  large <- nn_fit(nn_num_data(30L, y_na = 1L), "y", "x", algorithm = "jedi")
  off <- nn_fit(nn_num_data(10L, y_na = 1L), "y", "x",
    algorithm = "jedi", control = control.obwoe(min_level_count = 0)
  )
  expect_true(small$results$x$neutral_na_bin[length(small$results$x$bin)])
  expect_false(large$results$x$neutral_na_bin[length(large$results$x$bin)])
  expect_identical(small$summary$n_empty_cells, 0L)
  expect_identical(large$summary$n_empty_cells, 1L)
  expect_identical(off$summary$n_empty_cells, 1L)
  # Size checks always leave the missing-value bin out.
  for (fit in list(small, large, off)) {
    r <- fit$results$x
    eng <- !r$is_na_bin
    expect_identical(fit$summary$min_bin_count, as.integer(min(r$count[eng])))
    expect_equal(fit$summary$min_bin_pct, min(r$count[eng]) / sum(r$count[eng]))
    expect_false(r$below_cutoff[length(r$bin)])
  }
  # constraints_met does not depend on the missing-value bin.
  expect_identical(small$summary$constraints_met, off$summary$constraints_met)
  # obwoe_select() counts degenerate bins by the same rule.
  expect_identical(obwoe_select(small)$n_degenerate_bins, 0L)
  expect_identical(obwoe_select(large)$n_degenerate_bins, 1L)
  # enforce_constraints never merges the missing-value bin.
  enf <- nn_fit(nn_num_data(10L, y_na = 1L), "y", "x",
    algorithm = "jedi", control = control.obwoe(enforce_constraints = TRUE)
  )
  r <- enf$results$x
  J <- length(r$bin)
  expect_identical(r$bin[J], "NA")
  expect_equal(r$count[J], 10)
  expect_identical(r$woe[J], 0)
  expect_identical(enf$summary$n_empty_cells, 0L)
})

test_that("special-value bins keep the WoE of their own rows, however few", {
  d <- nn_num_data(5L)
  d$x[6:8] <- -1
  r <- nn_fit(d, "y", "x",
    algorithm = "jedi", control = control.obwoe(special_values = -1)
  )$results$x
  J <- length(r$bin)
  sp <- which(r$is_special_bin)
  cf <- nn_closed(r$count_pos, r$count_neg)
  expect_equal(r$count[sp], 3)
  expect_false(r$neutral_na_bin[sp])
  expect_equal(r$woe[sp], cf$woe[sp], tolerance = 1e-12)
  # The 5-row missing-value bin is neutral.
  expect_identical(r$neutral_na_bin, c(rep(FALSE, J - 1L), TRUE))
  expect_identical(r$woe[J], 0)
})

test_that("a multinomial target gives a small missing-value bin WoE 0 in every class", {
  set.seed(9)
  n <- 900
  x <- rnorm(n)
  y <- sample(0:2, n, TRUE)
  x[1:6] <- NA
  m <- nn_fit(data.frame(x = x, y = y), "y", "x")
  r <- m$results$x
  J <- length(r$bin)
  expect_identical(m$algorithm, "jedi_mwoe")
  expect_identical(unname(r$woe[J, ]), c(0, 0, 0))
  expect_identical(unname(r$iv[J, ]), c(0, 0, 0))
  expect_true(r$neutral_na_bin[J])
  expect_equal(r$total_iv, sum(r$iv), tolerance = 1e-12)
  expect_equal(unname(r$class_counts[J, ]), tabulate(y[1:6] + 1L, 3))
})

test_that("gains report the fitted 0 and the data-frame path reproduces it", {
  skip_if_not_installed("modeldata")
  cd <- nn_cd()
  m <- nn_fit(cd, "Status", "Job", algorithm = "jedi")
  r <- m$results$Job
  J <- length(r$bin)
  g <- obwoe_gains(m, feature = "Job")
  na_row <- g$table[g$table$is_na_bin, ]
  expect_identical(na_row$woe, 0)
  expect_identical(na_row$iv, 0)
  expect_true(na_row$neutral_na_bin)
  expect_equal(g$metrics$total_iv, r$total_iv, tolerance = 1e-12)
  # Grouping the training rows by Job_bin reproduces the fit ...
  ap <- obwoe_apply(cd, m)
  y <- as.integer(cd$Status == "good")
  gd <- obwoe_gains(ap, target = y, feature = "Job", use_column = "bin")
  t <- gd$table[match(r$bin, gd$table$bin), ]
  expect_equal(t$woe, r$woe, tolerance = 1e-12)
  expect_equal(gd$metrics$total_iv, r$total_iv, tolerance = 1e-12)
  expect_identical(t$neutral_na_bin, r$neutral_na_bin)
  # ... and min_level_count = 0 gives the sample's own estimate.
  g0 <- obwoe_gains(ap, target = y, feature = "Job", use_column = "bin", min_level_count = 0)
  cf <- nn_closed(r$count_pos, r$count_neg)
  t0 <- g0$table[match(r$bin, g0$table$bin), ]
  expect_equal(t0$woe, cf$woe, tolerance = 1e-12)
  expect_false(any(t0$neutral_na_bin))
  expect_error(obwoe_gains(ap, target = y, feature = "Job", min_level_count = -1))
})
