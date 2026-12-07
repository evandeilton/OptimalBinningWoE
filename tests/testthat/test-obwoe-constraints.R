# Binning constraints after fitting: size, trend and equal-rate diagnostics,
# their warnings, merging of small bins, and failure reporting.

cons_lc <- function() {
  data(lending_club, package = "modeldata", envir = environment())
  lc <- lending_club
  lc$bad <- as.integer(lc$Class == "bad")
  lc
}

# Section 2 WoE and IV from counts, smoothing a = 0.5.
cons_woe_iv <- function(b, g, a = 0.5) {
  J <- length(b)
  p <- (b + a) / (sum(b) + a * J)
  q <- (g + a) / (sum(g) + a * J)
  list(woe = log(p / q), iv = (p - q) * log(p / q))
}

# Bin of each row of a categorical feature, from the bin labels.
cons_cat_bin <- function(x, bins, sep = "%;%") {
  parts <- strsplit(bins, sep, fixed = TRUE)
  owner <- rep(seq_along(parts), lengths(parts))
  owner[match(x, unlist(parts))]
}

# A numerical fit whose engine partition is fixed by `cutpoints`; the
# mocked dispatcher stands in for the engine search and returns `engine`
# as further fields of its result.
cons_fixed_fit <- function(d, cutpoints, ..., engine = list()) {
  testthat::with_mocked_bindings(
    obwoe(d, "y", "x", algorithm = "dp", ...),
    .dispatch_algorithm = function(...) {
      c(list(
        bin = OptimalBinningWoE:::.ob_interval_labels(cutpoints),
        cutpoints = cutpoints, converged = TRUE, iterations = 0L
      ), engine)
    }
  )
}

# x = 1, 2, ... in consecutive bins of `size` rows with `events` events
# each, then `n_na` rows with missing x and `na_events` events.
cons_bins <- function(events, size = 250L, n_na = 0L, na_events = 0L) {
  size <- rep_len(size, length(events))
  y <- unlist(Map(function(e, m) rep(c(1L, 0L), c(e, m - e)), events, size))
  d <- data.frame(x = seq_along(y), y = y)
  if (n_na > 0L) {
    d <- rbind(d, data.frame(
      x = NA_real_, y = rep(c(1L, 0L), c(na_events, n_na - na_events))
    ))
  }
  d
}


test_that("sblp on addr_state without pooling misses the size constraint", {
  skip_if_not_installed("modeldata")
  lc <- cons_lc()
  expect_warning(
    fit <- obwoe(lc, "bad", "addr_state",
      algorithm = "sblp",
      control = control.obwoe(min_level_count = 0)
    ),
    paste(
      "^1 feature\\(s\\) do not meet the binning constraints \\(see summary",
      "columns min_bin_pct, n_bins_below_cutoff, monotonic, constraints_met;",
      "control\\.obwoe\\(enforce_constraints = TRUE\\) merges bins below",
      "bin_cutoff\\): addr_state\\.$"
    ),
    class = "obwoe_constraints_not_met"
  )
  s <- fit$summary
  r <- fit$results$addr_state
  n <- nrow(lc)
  expect_false(s$constraints_met)
  expect_identical(s$min_bin_count, 43L)
  expect_equal(s$min_bin_pct, 43 / n)
  expect_identical(r$below_cutoff, r$count / n < 0.05)
  expect_identical(s$n_bins_below_cutoff, sum(r$count / n < 0.05))
  expect_identical(s$n_bins_below_cutoff, 1L)
  expect_identical(s$n_empty_cells, sum(r$count_pos == 0 | r$count_neg == 0))
  expect_true(is.na(s$monotonic))
  expect_true(is.na(s$n_monotonic_violations))
  expect_identical(s$n_post_merges, 0L)
  expect_identical(r$n_post_merges, 0L)
})

test_that("smallest addr_state bins of sblp and jedi, with and without pooling", {
  skip_if_not_installed("modeldata")
  lc <- cons_lc()
  smallest <- function(a, m) {
    fit <- suppressWarnings(obwoe(lc, "bad", "addr_state",
      algorithm = a, control = control.obwoe(min_level_count = m)
    ))
    r <- fit$results$addr_state
    expect_identical(fit$summary$min_bin_count, as.integer(min(r$count[!r$is_na_bin])))
    c(fit$summary$min_bin_count, fit$summary$constraints_met)
  }
  # Required minimum: ceiling(0.05 * 9857) = 493 rows.
  expect_identical(ceiling(0.05 * nrow(lc)), 493)
  expect_identical(smallest("sblp", 20L), c(26L, 0L))
  expect_identical(smallest("sblp", 0L), c(43L, 0L))
  expect_identical(smallest("jedi", 20L), c(349L, 0L))
  expect_identical(smallest("jedi", 0L), c(349L, 0L))
})

test_that("German duration with cm meets every constraint without a warning", {
  skip_if_no_german()
  gc <- german_credit()
  fit <- NULL
  expect_no_warning(fit <- obwoe(gc, "target", "duration", algorithm = "cm"))
  s <- fit$summary
  r <- fit$results$duration
  expect_true(s$constraints_met)
  expect_identical(s$min_bin_count, as.integer(min(r$count)))
  expect_identical(s$min_bin_count, 82L)
  expect_equal(s$min_bin_pct, 0.082)
  expect_identical(s$n_bins_below_cutoff, 0L)
  expect_false(any(r$below_cutoff))
  expect_true(s$monotonic)
  expect_identical(s$n_monotonic_violations, 0L)
  rate <- r$count_pos / r$count
  expect_identical(s$n_equal_adjacent, sum(diff(rate) == 0))
})

test_that("the default fit of German credit reports its constraints", {
  skip_if_no_german()
  gc <- german_credit()
  expect_warning(
    fit <- obwoe(gc, "target"),
    paste(
      "7 feature\\(s\\) do not meet the binning constraints .*: credit_history,",
      "purpose, savings, other_debtors, other_installment_plans, job,",
      "foreign_worker\\."
    ),
    class = "obwoe_constraints_not_met"
  )
  s <- fit$summary
  # Each failing feature has a bin below the cutoff; the others have none.
  expect_identical(!s$constraints_met, s$n_bins_below_cutoff > 0L)
})

test_that("monotonic, violations and equal rates on a fixed partition", {
  # Event rates 0.1, 0.3, 0.2, 0.4 in cut order.
  d <- cons_bins(c(25L, 75L, 50L, 100L))
  fit <- quiet_constraints(cons_fixed_fit(d, c(250, 500, 750)))
  s <- fit$summary
  expect_identical(fit$results$x$count, rep(250L, 4))
  expect_false(s$monotonic)
  expect_identical(s$n_monotonic_violations, 1L)
  expect_identical(s$n_equal_adjacent, 0L)
  # No trend was requested and the sizes are fine.
  expect_true(s$constraints_met)

  # Rates 0.4, 0.2, 0.2, 0.1: monotone, one equal pair.
  d2 <- cons_bins(c(100L, 50L, 50L, 25L))
  s2 <- cons_fixed_fit(d2, c(250, 500, 750))$summary
  expect_true(s2$monotonic)
  expect_identical(s2$n_monotonic_violations, 0L)
  expect_identical(s2$n_equal_adjacent, 1L)

  # Falling overall (0.4 to 0.1) with two rises: violations count the rises.
  d3 <- cons_bins(c(100L, 125L, 25L, 50L, 25L))
  s3 <- quiet_constraints(cons_fixed_fit(d3, c(250, 500, 750, 1000)))$summary
  # Rates 0.4, 0.5, 0.1, 0.2, 0.1: first 0.4 > last 0.1, rises 2, falls 2.
  expect_false(s3$monotonic)
  expect_identical(s3$n_monotonic_violations, 2L)
  expect_identical(s3$n_equal_adjacent, 0L)

  # Rates 0.10, 0.50, 0.40, 0.30, 0.20, 0.15: rising overall (0.10 to 0.15),
  # so the four falls are the violations (one rise against four falls).
  d4 <- cons_bins(c(20L, 100L, 80L, 60L, 40L, 30L), size = 200L)
  s4 <- cons_fixed_fit(d4, c(200, 400, 600, 800, 1000))$summary
  expect_false(s4$monotonic)
  expect_identical(s4$n_monotonic_violations, 4L)
})

test_that("a requested trend the result breaks is reported", {
  d <- cons_bins(c(25L, 75L, 50L, 100L))
  w <- list()
  fit <- withCallingHandlers(
    cons_fixed_fit(d, c(250, 500, 750),
      control = control.obwoe(monotonic_trend = "ascending")
    ),
    warning = function(cond) {
      w[[length(w) + 1L]] <<- cond
      invokeRestart("muffleWarning")
    }
  )
  cls <- vapply(w, function(cond) class(cond)[1L], "")
  expect_setequal(cls, c("obwoe_constraints_not_met", "obwoe_trend_not_met"))
  trend <- w[[which(cls == "obwoe_trend_not_met")]]
  expect_identical(
    conditionMessage(trend),
    "The event rate does not follow monotonic_trend = \"ascending\" for: x."
  )
  expect_identical(trend$features, "x")
  expect_false(fit$summary$constraints_met)
  expect_identical(fit$summary$n_bins_below_cutoff, 0L)

  # Rates 0.1, 0.3, 0.2, 0.4 are neither a peak nor a valley; 0.1, 0.3,
  # 0.2, 0.2 are a peak and not a valley.
  chk <- function(events, trend) {
    res <- list(
      count = rep(250, 4), count_pos = events, is_na_bin = rep(FALSE, 4)
    )
    OptimalBinningWoE:::.ob_constraint_check(res, "numerical",
      control.obwoe(monotonic_trend = trend), 2L, 7L
    )$trend_met
  }
  expect_false(chk(c(25, 75, 50, 100), "peak"))
  expect_false(chk(c(25, 75, 50, 100), "valley"))
  expect_true(chk(c(25, 75, 50, 50), "peak"))
  expect_false(chk(c(25, 75, 50, 50), "valley"))
  expect_true(chk(c(100, 50, 50, 75), "valley"))
  expect_true(chk(c(25, 50, 50, 75), "auto"))
  expect_true(chk(c(25, 50, 50, 75), "peak"))
  expect_false(chk(c(25, 50, 50, 75), "descending"))
  expect_true(is.na(chk(c(25, 75, 50, 100), "none")))
  expect_true(is.na(chk(c(25, 75, 50, 100), "engine")))
})

test_that("event rates are compared exactly", {
  cmp <- OptimalBinningWoE:::.ob_rate_cmp
  n2 <- 2147483646
  # n2 / (n2 + 1) and (n2 - 1) / n2 differ by 1 / (n2 (n2 + 1)), which
  # doubles cannot resolve.
  expect_identical(n2 / (n2 + 1), (n2 - 1) / n2)
  expect_identical(cmp(n2, n2 + 1, n2 - 1, n2), 1)
  expect_identical(cmp(n2 - 1, n2, n2, n2 + 1), -1)
  expect_identical(cmp(715827882, 2147483646, 1, 3), 0)
  expect_identical(cmp(c(1, 2, 3), c(10, 20, 10), c(2, 1, 1), c(20, 20, 10)), c(0, 1, 1))

  # Categorical: equal rates anywhere in the bin list count, in rate order.
  res <- list(
    count = c(50, 40, 100, 30), count_pos = c(10, 4, 20, 3),
    is_na_bin = c(FALSE, FALSE, FALSE, FALSE)
  )
  chk <- OptimalBinningWoE:::.ob_constraint_check(res, "categorical",
    control.obwoe(), 2L, 7L
  )
  # Rates 1/5, 1/10, 1/5, 1/10: two distinct rates among four bins.
  expect_identical(chk$summary$n_equal_adjacent, 2L)
  expect_true(is.na(chk$summary$monotonic))
  # The missing-value bin takes no part in sizes or rates.
  res$is_na_bin <- c(FALSE, FALSE, FALSE, TRUE)
  chk <- OptimalBinningWoE:::.ob_constraint_check(res, "categorical",
    control.obwoe(), 2L, 7L
  )
  expect_identical(chk$summary$n_equal_adjacent, 1L)
  expect_identical(chk$summary$min_bin_count, 40L)
  # Share of the 190 non-missing rows (40 / 220 counting the NA bin).
  expect_equal(chk$summary$min_bin_pct, 40 / 190)
  expect_identical(chk$below_cutoff, c(FALSE, FALSE, FALSE, FALSE))
})

test_that("single-bin and multinomial fits", {
  set.seed(3)
  d <- data.frame(x = rep(1, 400), v = rep("only", 400), y = rbinom(400, 1, 0.3))
  fit <- suppressWarnings(obwoe(d, "y", c("x", "v"), algorithm = "cm"))
  s <- fit$summary
  expect_identical(s$constraints_met, c(FALSE, FALSE))
  expect_identical(s$min_bin_count, c(400L, 400L))
  expect_identical(s$monotonic, c(TRUE, NA))
  expect_identical(s$n_monotonic_violations, c(0L, NA))

  set.seed(4)
  n <- 900
  m <- data.frame(x = rnorm(n), v = sample(c("a", "b", "c", "d"), n, TRUE))
  m$y <- factor(sample(c("p", "q", "r"), n, TRUE))
  m$x[1:30] <- NA
  mf <- quiet_constraints(obwoe(m, "y", c("x", "v")))
  for (f in c("x", "v")) {
    r <- mf$results[[f]]
    sr <- mf$summary[mf$summary$feature == f, ]
    keep <- !r$is_na_bin
    n_obs <- sum(r$count[keep])
    expect_identical(n_obs, if (f == "x") 870L else 900L, info = f)
    expect_identical(sr$min_bin_count, as.integer(min(r$count[keep])), info = f)
    expect_equal(sr$min_bin_pct, min(r$count[keep]) / n_obs, info = f)
    expect_identical(sr$n_empty_cells, sum(rowSums(r$class_counts == 0) > 0), info = f)
    expect_true(is.na(sr$monotonic), info = f)
    expect_true(is.na(sr$n_equal_adjacent), info = f)
    expect_identical(
      sr$constraints_met,
      sum(keep) >= 2L && sum(keep) <= 7L && all(r$count[keep] / n_obs >= 0.05),
      info = f
    )
  }
})


# ---------------------------------------------------------------------------- #
# enforce_constraints
# ---------------------------------------------------------------------------- #

test_that("enforce_constraints merges small categorical bins", {
  skip_if_not_installed("modeldata")
  lc <- cons_lc()
  ctrl <- control.obwoe(min_level_count = 0, enforce_constraints = TRUE)
  base <- quiet_constraints(obwoe(lc, "bad", "addr_state",
    algorithm = "sblp", control = control.obwoe(min_level_count = 0)
  ))
  fit <- NULL
  expect_no_warning(fit <- obwoe(lc, "bad", "addr_state", algorithm = "sblp", control = ctrl))
  r <- fit$results$addr_state
  s <- fit$summary
  n <- nrow(lc)
  keep <- !r$is_na_bin
  expect_true(min(r$count[keep]) >= ceiling(0.05 * n) || sum(keep) == 2L)
  expect_true(s$constraints_met)
  expect_identical(s$n_post_merges, 1L)
  expect_identical(r$n_post_merges, 1L)
  expect_identical(length(r$bin), length(base$results$addr_state$bin) - 1L)
  # Counts are those of the merged partition.
  idx <- cons_cat_bin(as.character(lc$addr_state), r$bin)
  expect_false(anyNA(idx))
  expect_identical(r$count, tabulate(idx, length(r$bin)))
  expect_identical(r$count_pos, tabulate(idx[lc$bad == 1L], length(r$bin)))
  # WoE and IV of the reporting convention.
  w <- cons_woe_iv(r$count_pos, r$count_neg)
  expect_equal(r$woe, w$woe, tolerance = 1e-14)
  expect_equal(r$iv, w$iv, tolerance = 1e-14)
  expect_equal(r$total_iv, sum(w$iv), tolerance = 1e-14)
  # Engine values: NA for the merged bin, unchanged for the others.
  merged <- !r$bin %in% base$results$addr_state$bin
  expect_identical(sum(merged), 1L)
  expect_true(is.na(r$woe_engine[merged]))
  same <- match(r$bin[!merged], base$results$addr_state$bin)
  expect_identical(r$woe_engine[!merged], base$results$addr_state$woe_engine[same])
  expect_identical(s$total_iv_engine, base$summary$total_iv_engine)
  # The small bin went to the bin with the closest event rate.
  b0 <- base$results$addr_state
  small <- which.min(b0$count)
  rate <- b0$count_pos / b0$count
  target <- which.min(replace(abs(rate - rate[small]), small, Inf))
  expect_setequal(
    strsplit(r$bin[merged], "%;%", fixed = TRUE)[[1]],
    unlist(strsplit(b0$bin[c(small, target)], "%;%", fixed = TRUE))
  )

  # obwoe_apply() and SQL agree with the merged partition.
  skip_if_not_installed("RSQLite")
  skip_if_not_installed("DBI")
  ap <- obwoe_apply(lc, fit)
  expect_identical(ap$addr_state_bin, r$bin[idx])
  expect_identical(ap$addr_state_woe, r$woe[idx])
  con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
  on.exit(DBI::dbDisconnect(con), add = TRUE)
  dd <- data.frame(addr_state = as.character(lc$addr_state))
  DBI::dbWriteTable(con, "lc", dd)
  got <- DBI::dbGetQuery(con, as.character(obwoe_sql(fit,
    table = "lc", dialect = "sqlite", output = "both"
  )))
  expect_identical(got$addr_state_bin, ap$addr_state_bin)
  expect_identical(max(abs(got$addr_state_woe - ap$addr_state_woe)), 0)
})

test_that("bin sizes are shares of the non-missing rows", {
  # 1000 observed rows in bins of 50, 450 and 500, plus 200 missing rows: the
  # 50-row bin is 5% of the observed rows (4.2% of all rows).
  d <- cons_bins(c(10L, 90L, 150L), size = c(50L, 450L, 500L),
    n_na = 200L, na_events = 60L
  )
  fit <- NULL
  expect_no_warning(fit <- cons_fixed_fit(d, c(50, 500)))
  s <- fit$summary
  r <- fit$results$x
  expect_identical(r$count, c(50L, 450L, 500L, 200L))
  expect_identical(s$min_bin_count, 50L)
  expect_identical(s$min_bin_pct, 0.05)
  expect_identical(s$n_bins_below_cutoff, 0L)
  expect_identical(r$below_cutoff, rep(FALSE, 4))
  expect_true(s$constraints_met)
  # Nothing to merge either.
  en <- cons_fixed_fit(d, c(50, 500), control = control.obwoe(enforce_constraints = TRUE))
  expect_identical(en$summary$n_post_merges, 0L)
  expect_identical(en$results$x$cutpoints, c(50, 500))

  # 49 rows of 1000 observed is below the cutoff.
  d2 <- cons_bins(c(10L, 90L, 150L), size = c(49L, 451L, 500L),
    n_na = 200L, na_events = 60L
  )
  s2 <- quiet_constraints(cons_fixed_fit(d2, c(49, 500)))$summary
  expect_identical(s2$min_bin_pct, 0.049)
  expect_identical(s2$n_bins_below_cutoff, 1L)
  expect_false(s2$constraints_met)
})

test_that("enforce_constraints merges a numerical bin into the closer neighbor", {
  # Rates 0.1, 0.4, 0.5, 0.6 over 250, 30, 320 and 400 observed rows, plus
  # 200 missing rows. The 30-row bin (3%) is closer to its right neighbor.
  d <- cons_bins(c(25L, 12L, 160L, 240L), size = c(250L, 30L, 320L, 400L),
    n_na = 200L, na_events = 60L
  )
  engine <- list(woe = c(-1, -0.2, 0.1, 0.3), notes = c("a", "b", "c", "d"))
  base <- quiet_constraints(cons_fixed_fit(d, c(250, 280, 600), engine = engine))
  expect_identical(base$results$x$below_cutoff, c(FALSE, TRUE, FALSE, FALSE, FALSE))
  fit <- NULL
  expect_no_warning(fit <- cons_fixed_fit(d, c(250, 280, 600),
    control = control.obwoe(enforce_constraints = TRUE), engine = engine
  ))
  r <- fit$results$x
  keep <- !r$is_na_bin
  expect_identical(fit$summary$n_post_merges, 1L)
  expect_identical(r$n_post_merges, 1L)
  expect_identical(r$cutpoints, c(250, 600))
  expect_true(min(r$count[keep]) >= ceiling(0.05 * 1000))
  expect_true(fit$summary$constraints_met)
  # The missing-value bin stays last, unmerged.
  expect_identical(r$count, c(250L, 350L, 400L, 200L))
  expect_identical(r$count_pos, c(25L, 172L, 240L, 60L))
  expect_identical(r$bin, c(OptimalBinningWoE:::.ob_interval_labels(c(250, 600)), "NA"))
  w <- cons_woe_iv(r$count_pos, r$count_neg)
  expect_equal(r$woe, w$woe, tolerance = 1e-14)
  expect_equal(r$iv, w$iv, tolerance = 1e-14)
  # Engine per-bin values: NA for the merged bin and the NA bin; fields that
  # are not per-bin are kept as the engine returned them.
  expect_identical(r$woe_engine, c(-1, NA, 0.3, NA))
  expect_identical(r$notes, c("a", "b", "c", "d"))
  # Scoring follows the merged cut points.
  idx <- findInterval(d$x, r$cutpoints, left.open = TRUE) + 1L
  idx[is.na(d$x)] <- 4L
  expect_identical(r$count, tabulate(idx, 4L))
  ap <- obwoe_apply(d, fit)
  expect_identical(ap$x_woe, r$woe[idx])
  sql <- obwoe_sql(fit, style = "case", comment = FALSE)
  rows <- c(1, 250, 251, 280, 281, 600, 601, 1000, 1001)
  got <- vapply(d$x[rows], function(v) sql_eval_case_num(sql[["x_woe"]], v, "x"), 0)
  expect_identical(got, ap$x_woe[rows])
})

test_that("enforce_constraints breaks ties by the smaller, then the earlier bin", {
  # The 40-row bin (rate 0.5) is 0.25 away from both neighbors (0.25, 0.75).
  merged_cut <- function(left, right, cuts) {
    ev <- c(left * 0.25, 20, right * 0.75)
    d <- cons_bins(as.integer(ev), size = c(left, 40L, right))
    fit <- cons_fixed_fit(d, cuts, control = control.obwoe(enforce_constraints = TRUE))
    expect_identical(fit$summary$n_post_merges, 1L)
    fit$results$x$cutpoints
  }
  # Smaller neighbor on the left, then on the right, then equal sizes.
  expect_identical(merged_cut(400L, 560L, c(400, 440)), 440)
  expect_identical(merged_cut(560L, 400L, c(560, 600)), 560)
  expect_identical(merged_cut(480L, 480L, c(480, 520)), 520)
})

test_that("enforce_constraints stops at min_bins and leaves met features alone", {
  skip_if_no_german()
  gc <- german_credit()
  # A two-level feature with a level below the cutoff stays at min_bins.
  fit <- quiet_constraints(obwoe(gc, "target", c("foreign_worker", "duration"),
    algorithm = "cm", control = control.obwoe(enforce_constraints = TRUE)
  ))
  s <- fit$summary
  expect_identical(s$n_post_merges, c(0L, 0L))
  expect_identical(s$n_bins[1], 2L)
  expect_false(s$constraints_met[1])
  ref <- obwoe(gc, "target", "duration", algorithm = "cm")
  expect_identical(fit$results$duration$cutpoints, ref$results$duration$cutpoints)
  expect_identical(fit$results$duration$woe, ref$results$duration$woe)
})


# ---------------------------------------------------------------------------- #
# Failed features
# ---------------------------------------------------------------------------- #

test_that("failed features are named in one warning", {
  skip_if_no_german()
  gc <- german_credit()
  gc$allna <- NA_real_
  expect_warning(
    fit <- obwoe(gc, "target", c("duration", "allna")),
    "^Binning failed for 1 feature\\(s\\): allna \\(all values missing\\)\\.$",
    class = "obwoe_binning_failed"
  )
  expect_identical(fit$summary$error, c(FALSE, TRUE))
  expect_identical(fit$results$allna$error, "all values missing")
  expect_true(is.na(fit$summary$constraints_met[2]))
  # Only one feature is left to score.
  ap <- obwoe_apply(gc, fit)
  expect_true("duration_woe" %in% names(ap))
  expect_false("allna_woe" %in% names(ap))

  # A categorical-only engine on a numerical feature: one warning, both named.
  expect_warning(
    fit2 <- obwoe(gc, "target", c("duration", "age", "purpose"), algorithm = "sblp"),
    paste0(
      "^Binning failed for 2 feature\\(s\\): ",
      "duration \\(Algorithm 'sblp' does not support numerical features\\), ",
      "age \\(Algorithm 'sblp' does not support numerical features\\)\\.$"
    ),
    class = "obwoe_binning_failed"
  )
  expect_identical(fit2$summary$error, c(TRUE, TRUE, FALSE))

  # Every feature failed: obwoe_apply() stops.
  all_bad <- suppress_failures(obwoe(gc, "target", c("duration", "allna"), algorithm = "sblp"))
  expect_error(obwoe_apply(gc, all_bad), "No successful binning results")
})

test_that("step_obwoe prep names failed variables in one warning", {
  skip_if_not_installed("recipes")
  skip_if_no_german()
  gc <- german_credit()[, c("duration", "purpose", "target")]
  gc$allna <- NA_real_
  rec <- step_obwoe(recipes::recipe(target ~ ., data = gc),
    recipes::all_predictors(),
    outcome = "target", algorithm = "mdlp"
  )
  w <- character(0)
  prepped <- withCallingHandlers(recipes::prep(rec, training = gc),
    obwoe_binning_failed = function(cond) {
      w <<- c(w, conditionMessage(cond))
      invokeRestart("muffleWarning")
    }
  )
  expect_identical(w, paste0(
    "Binning failed for 2 feature(s): ",
    "purpose (Algorithm 'mdlp' does not support categorical features), ",
    "allna (all values missing)."
  ))
  expect_identical(names(prepped$steps[[1]]$binning_results), "duration")
})


# ---------------------------------------------------------------------------- #
# Defaults shared by obwoe() and step_obwoe()
# ---------------------------------------------------------------------------- #

test_that("step_obwoe and obwoe share max_bins and give the same bins", {
  skip_if_not_installed("recipes")
  skip_if_no_german()
  expect_identical(formals(step_obwoe)$max_bins, 7L)
  expect_true(formals(step_obwoe)$max_bins == formals(obwoe)$max_bins)
  gc <- german_credit()[, c("duration", "amount", "target")]
  prepped <- recipes::prep(step_obwoe(recipes::recipe(target ~ ., data = gc),
    recipes::all_predictors(),
    outcome = "target"
  ), training = gc)
  fit <- obwoe(gc, "target")
  for (f in c("duration", "amount")) {
    expect_identical(
      prepped$steps[[1]]$binning_results[[f]]$cutpoints,
      fit$results[[f]]$cutpoints,
      info = f
    )
  }
})
