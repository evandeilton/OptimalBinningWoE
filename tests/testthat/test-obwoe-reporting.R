# The reporting pass of obwoe(): counts recounted from the data, one WoE and
# IV convention for every engine, engine values kept beside them, one label
# format for numerical bins.

rep_german <- function() {
  gc <- german_credit()
  gc$bad <- gc$target
  gc$target <- NULL
  gc
}

rep_credit_data <- function() {
  data(credit_data, package = "modeldata", envir = environment())
  cd <- credit_data
  cd$bad <- as.integer(cd$Status == "bad")
  cd$Status <- NULL
  cd
}

# WoE and IV of the reporting convention over all bins of one feature.
rep_closed_form <- function(b, g, a = 0.5) {
  J <- length(b)
  p <- (b + a) / (sum(b) + a * J)
  q <- (g + a) / (sum(g) + a * J)
  list(woe = log(p / q), iv = (p - q) * log(p / q))
}

# Bin of every row, re-derived from the cut points or the level groups.
rep_bin_of <- function(r, x, sep = "%;%") {
  J <- length(r$bin)
  out <- rep(NA_integer_, length(x))
  if (identical(r$type, "numerical")) {
    ok <- !is.na(x)
    out[ok] <- as.integer(cut(x[ok], c(-Inf, r$cutpoints, Inf), right = TRUE))
  } else {
    xc <- as.character(x)
    ok <- !is.na(xc) & xc != "NA"
    xc[ok & xc %in% r$pooled_levels] <- r$other_label
    groups <- strsplit(r$bin[!r$is_na_bin], sep, fixed = TRUE)
    owner <- rep(seq_along(groups), lengths(groups))
    out[ok] <- owner[match(xc[ok], unlist(groups))]
  }
  out[!ok] <- J
  out
}

# Absolute-difference check for rounded reference values.
expect_near <- function(object, expected, tol, ...) {
  expect_true(max(abs(object - expected)) < tol, ...)
}

rep_check_fit <- function(fit, data, info) {
  for (f in fit$summary$feature[!fit$summary$error]) {
    r <- fit$results[[f]]
    lab <- paste(info, f)
    bin_of <- rep_bin_of(r, data[[f]])
    J <- length(r$bin)
    expect_identical(as.integer(table(factor(bin_of, levels = seq_len(J)))),
      as.integer(r$count),
      info = lab
    )
    expect_identical(as.integer(r$count_pos), tabulate(bin_of[data$bad == 1L], J),
      info = lab
    )
    expect_equal(sum(r$count), nrow(data), info = lab)
    cf <- rep_closed_form(r$count_pos, r$count_neg)
    # A missing-value bin below min_level_count is scored at WoE 0.
    neutral <- r$is_na_bin & r$count < fit$control$min_level_count
    expect_identical(r$neutral_na_bin, neutral, info = lab)
    cf$woe[neutral] <- 0
    cf$iv[neutral] <- 0
    expect_equal(r$woe, cf$woe, tolerance = 1e-12, info = lab)
    expect_equal(r$iv, cf$iv, tolerance = 1e-12, info = lab)
    expect_equal(r$total_iv, sum(r$iv), tolerance = 1e-12, info = lab)
    expect_identical(fit$summary$total_iv[fit$summary$feature == f], r$total_iv)
    expect_identical(fit$summary$n_bins[fit$summary$feature == f], J)
    expect_identical(r$is_na_bin, c(rep(FALSE, J - anyNA(data[[f]])),
      if (anyNA(data[[f]])) TRUE),
    info = lab
    )
  }
}

rep_binary_algorithms <- function() {
  al <- obwoe_algorithms()
  al$algorithm[!al$multinomial]
}

test_that("every engine reports the closed form on recounted bins (German credit)", {
  skip_if_no_german()
  gc <- rep_german()[, c("duration", "age", "credit_history", "purpose", "bad")]
  for (a in rep_binary_algorithms()) {
    fit <- suppressWarnings(obwoe(gc, "bad", algorithm = a))
    expect_true(any(!fit$summary$error), info = a)
    rep_check_fit(fit, gc, a)
  }
})

test_that("every engine reports the closed form on recounted bins (credit_data)", {
  skip_if_not_installed("modeldata")
  cd <- rep_credit_data()
  for (a in rep_binary_algorithms()) {
    fit <- suppressWarnings(obwoe(cd, "bad", algorithm = a))
    expect_true(any(!fit$summary$error), info = a)
    rep_check_fit(fit, cd, a)
  }
})

test_that("identical partitions give identical reported IV", {
  skip_if_no_german()
  gc <- rep_german()
  fits <- lapply(c(dp = "dp", fetb = "fetb", bb = "bb", dmiv = "dmiv"), function(a) {
    obwoe(gc, "bad", "duration", algorithm = a, max_bins = 6)
  })
  for (a in names(fits)) {
    r <- fits[[a]]$results$duration
    expect_identical(r$cutpoints, c(6, 10, 15, 30, 36), info = a)
    expect_near(fits[[a]]$summary$total_iv, 0.2543, 1e-4, info = a)
    expect_near(r$woe[1], -1.2044, 1e-4, info = a)
    expect_equal(r$total_iv, fits$dp$results$duration$total_iv, tolerance = 1e-12)
    expect_equal(r$woe, fits$dp$results$duration$woe, tolerance = 1e-12)
  }
  # The engine's own values are kept: dp uses a prevalence prior.
  expect_near(fits$dp$summary$total_iv_engine, 0.2591, 1e-4)
  expect_near(fits$dp$results$duration$woe_engine[1], -1.2351, 1e-4)
  expect_equal(sum(fits$dp$results$duration$iv_engine), 0.2591, tolerance = 1e-3)
})

test_that("sparse and tiny samples give finite, smoothed values", {
  set.seed(7)
  x <- rnorm(400)
  y <- rbinom(400, 1, plogis(-3.3 + 0.9 * x))
  sp <- data.frame(x = x, y = y)
  fit <- suppressWarnings(obwoe(sp, "y", "x", algorithm = "dp"))
  r <- fit$results$x
  expect_identical(sum(y), 24L)
  expect_true(all(is.finite(r$woe)))
  expect_true(any(r$count_pos == 0L))
  expect_near(fit$summary$total_iv, 0.674, 1e-3)
  expect_near(min(r$woe), -2.17, 1e-2)

  set.seed(3)
  tn <- data.frame(x = rnorm(10), y = rep(0:1, 5))
  fit <- suppressWarnings(obwoe(tn, "y", "x", algorithm = "jedi"))
  expect_near(fit$results$x$woe, c(-1.099, -0.251, 1.099, 1.099), 1e-3)
  expect_near(fit$summary$total_iv, 0.5067, 1e-4)
})

test_that("default jedi on German duration: smoothed and raw IV", {
  skip_if_no_german()
  gc <- rep_german()
  fit <- obwoe(gc, "bad", "duration")
  r <- fit$results$duration
  expect_near(fit$summary$total_iv, 0.2658, 1e-4)
  expect_near(fit$summary$total_iv_engine, 0.2729, 1e-4)

  raw <- obwoe(gc, "bad", "duration", control = control.obwoe(woe_smoothing = 0))
  rr <- raw$results$duration
  b <- rr$count_pos
  g <- rr$count_neg
  expect_equal(rr$woe, log((b / sum(b)) / (g / sum(g))), tolerance = 1e-12)
  expect_equal(rr$woe, rr$woe_engine, tolerance = 1e-12)
  expect_near(raw$summary$total_iv, 0.2729, 1e-4)
  expect_identical(rr$cutpoints, r$cutpoints)
})

test_that("woe_smoothing = 0 leaves empty cells undefined, with one warning", {
  set.seed(7)
  x <- rnorm(400)
  y <- rbinom(400, 1, plogis(-3.3 + 0.9 * x))
  sp <- data.frame(x = x, z = x, y = y)
  ctrl <- control.obwoe(woe_smoothing = 0)
  w <- list()
  fit <- withCallingHandlers(
    obwoe(sp, "y", algorithm = "dp", control = ctrl),
    warning = function(cond) {
      w[[length(w) + 1L]] <<- cond
      invokeRestart("muffleWarning")
    }
  )
  undefined <- Filter(function(cond) inherits(cond, "obwoe_undefined_woe"), w)
  expect_length(undefined, 1L)
  expect_identical(
    conditionMessage(undefined[[1]]),
    "woe_smoothing = 0 leaves WoE undefined in bins without events or non-events for: x, z. Use woe_smoothing > 0."
  )
  r <- fit$results$x
  empty <- r$count_pos == 0L | r$count_neg == 0L
  expect_true(any(empty))
  expect_true(all(is.na(r$woe[empty])))
  expect_true(all(is.na(r$iv[empty])))
  expect_true(all(is.finite(r$woe[!empty])))
  expect_identical(fit$summary$total_iv, c(NA_real_, NA_real_))
})

test_that("numerical labels share one format", {
  skip_if_no_german()
  gc <- rep_german()
  r <- obwoe(gc, "bad", "duration")$results$duration
  expect_identical(r$bin[1], "(-Inf;7]")
  expect_identical(r$bin, c(
    "(-Inf;7]", "(7;10]", "(10;16]", "(16;24]", "(24;33]", "(33;39]", "(39;+Inf]"
  ))
  expect_identical(
    obwoe(gc, "bad", "duration", algorithm = "udt")$results$duration$bin[1],
    "(-Inf;8.5]"
  )
  gc$y3 <- as.integer(factor(gc$housing)) - 1L
  m <- obwoe(gc[, c("duration", "y3")], "y3", "duration")
  rm <- m$results$duration
  expect_identical(m$algorithm, "jedi_mwoe")
  expect_identical(rm$bin[1], sprintf("(-Inf;%s]", format(rm$cutpoints[1])))
  expect_false(any(grepl(" ", rm$bin)))

  # Missing values get the bin "NA" after the intervals.
  skip_if_not_installed("modeldata")
  cd <- rep_credit_data()
  r <- obwoe(cd, "bad", "Income")$results$Income
  expect_identical(r$bin, c(
    "(-Inf;68]", "(68;86]", "(86;103]", "(103;138]", "(138;156]", "(156;+Inf]", "NA"
  ))
})

test_that("labels raise the digits when two cut points print alike", {
  lab <- OptimalBinningWoE:::.ob_interval_labels
  expect_identical(lab(numeric(0)), "(-Inf;+Inf]")
  expect_identical(lab(c(0.5, 2, 1e-20)[1:2]), c("(-Inf;0.5]", "(0.5;2]", "(2;+Inf]"))
  cp <- c(1, 1 + 2^-50)
  out <- lab(cp)
  expect_identical(anyDuplicated(out), 0L)
  expect_identical(out[2], "(1;1.000000000000001]")
  # Fixed notation for ordinary magnitudes, scientific for extreme ones,
  # whatever the scipen option.
  expect_identical(
    lab(c(1e-4, 1e5, 2.5e6, 1e9)),
    c("(-Inf;0.0001]", "(0.0001;100000]", "(100000;2500000]",
      "(2500000;1000000000]", "(1000000000;+Inf]")
  )
  expect_identical(lab(c(1e-20, 1e300)), c("(-Inf;1e-20]", "(1e-20;1e+300]", "(1e+300;+Inf]"))
  old <- options(scipen = 100)
  expect_identical(lab(c(1e-20, 1e5)), c("(-Inf;1e-20]", "(1e-20;100000]", "(100000;+Inf]"))
  options(scipen = -9)
  expect_identical(lab(c(1e-4, 1e9)), c("(-Inf;0.0001]", "(0.0001;1000000000]", "(1000000000;+Inf]"))
  options(old)

  # Through obwoe(): the labels stay distinct and scoring uses the cut points.
  set.seed(4)
  d <- data.frame(x = c(rep(1, 50), rep(1 + 2^-50, 50), rep(3, 50)), y = rep(0:1, 75))
  local_mocked_bindings(.dispatch_algorithm = function(...) {
    list(
      bin = c("a", "b", "c"), woe = c(0, 0, 0), iv = c(0, 0, 0),
      count = c(50L, 50L, 50L), count_pos = c(25L, 25L, 25L),
      count_neg = c(25L, 25L, 25L), cutpoints = cp
    )
  })
  fit <- obwoe(d, "y", "x")
  expect_identical(fit$results$x$bin, c("(-Inf;1]", "(1;1.000000000000001]", "(1.000000000000001;+Inf]"))
  expect_identical(fit$results$x$count, c(50L, 50L, 50L))
  out <- obwoe_apply(d, fit)
  expect_identical(out$x_bin, fit$results$x$bin[rep(1:3, each = 50)])
})

test_that("engine results that are not a partition are internal errors", {
  d <- data.frame(
    x = rep(c("a", "b", "c"), 40), n = rep(1:3, 40), y = rep(0:1, 60),
    stringsAsFactors = FALSE
  )
  mock <- function(bin, cutpoints = NULL) {
    force(bin)
    function(...) {
      list(
        bin = bin, woe = rep(0, length(bin)), iv = rep(0, length(bin)),
        count = rep(1L, length(bin)), count_pos = rep(1L, length(bin)),
        count_neg = rep(0L, length(bin)), cutpoints = cutpoints
      )
    }
  }
  local_mocked_bindings(.dispatch_algorithm = mock(c("a%;%b", "b%;%c")))
  expect_error(obwoe(d, "y", "x", algorithm = "cm"),
    "Internal error in ob_categorical_cm\\(\\): level\\(s\\) 'b' in more than one bin",
    class = "obwoe_internal_error"
  )
  local_mocked_bindings(.dispatch_algorithm = mock(c("a", "b")))
  expect_error(obwoe(d, "y", "x", algorithm = "cm"),
    "level\\(s\\) 'c' in no bin",
    class = "obwoe_internal_error"
  )
  local_mocked_bindings(.dispatch_algorithm = mock(c("lo", "hi"), c(2, 1)))
  expect_error(obwoe(d, "y", "n", algorithm = "cm"),
    "Internal error in ob_numerical_cm\\(\\): cut points are not finite and strictly increasing",
    class = "obwoe_internal_error"
  )
})

test_that("a level holding the bin separator is an error", {
  d <- data.frame(
    x = rep(c("a%;%b", "c", "d"), 40), y = rep(0:1, 60),
    stringsAsFactors = FALSE
  )
  # The engine warns about the separator as well.
  expect_error(
    suppressWarnings(obwoe(d, "y", "x", algorithm = "cm")),
    "contain the bin separator '%;%'"
  )
  fit <- obwoe(d, "y", "x", algorithm = "cm", control = control.obwoe(bin_separator = "|"))
  expect_equal(sum(fit$results$x$count), 120)
})

test_that("engine values pass through with NA in the missing-value bin", {
  skip_if_not_installed("modeldata")
  cd <- rep_credit_data()
  ctrl <- control.obwoe()
  for (tp in c("numerical", "categorical")) {
    f <- if (tp == "numerical") "Income" else "Home"
    fit <- obwoe(cd, "bad", f, algorithm = "orbe")
    r <- fit$results[[f]]
    J <- length(r$bin)
    prep <- OptimalBinningWoE:::.ob_prepare_feature(cd[[f]], tp, 20L)
    eng <- OptimalBinningWoE:::.dispatch_algorithm(
      tp, "orbe", cd$bad[!prep$miss], prep$x, 2L, 7L, ctrl
    )
    expect_true(r$is_na_bin[J], info = f)
    for (fld in c("woe_se", "woe_lower", "woe_upper")) {
      expect_identical(r[[fld]], c(eng[[fld]], NA), info = paste(f, fld))
    }
    expect_identical(r$woe_engine, c(eng$woe, NA), info = f)
    expect_identical(r$iv_engine, c(eng$iv, NA), info = f)
    expect_identical(r$total_iv_engine, eng$total_iv, info = f)
    expect_identical(fit$summary$total_iv_engine, eng$total_iv, info = f)
    expect_identical(r$total_iv_corrected, eng$total_iv_corrected, info = f)
  }
})

test_that("dmiv reports WoE by default and log odds on request", {
  skip_if_no_german()
  gc <- rep_german()
  r <- ob_numerical_dmiv(gc$duration, gc$bad)
  b <- r$count_pos
  g <- r$count_neg
  J <- length(b)
  # Laplace smoothing per bin: a = 0.5 over the J bins.
  expect_equal(r$woe,
    log(((b + 0.5) / (sum(b) + 0.5 * J)) / ((g + 0.5) / (sum(g) + 0.5 * J))),
    tolerance = 1e-12
  )
  expect_identical(r$bin_method, "woe")
  r1 <- ob_numerical_dmiv(gc$duration, gc$bad, bin_method = "woe1")
  expect_equal(r1$woe, log((r1$count_pos + 0.5) / (r1$count_neg + 0.5)), tolerance = 1e-12)
  for (f in c("duration", "amount", "age")) {
    a <- ob_numerical_dmiv(gc[[f]], gc$bad)
    a1 <- ob_numerical_dmiv(gc[[f]], gc$bad, bin_method = "woe1")
    expect_identical(a$cutpoints, a1$cutpoints, info = f)
    expect_identical(a$iv, a1$iv, info = f)
  }

  # Categorical: unsmoothed WoE by default. On these features the two
  # methods give the same groups and IV; bin_method sets the order of the bins.
  rc <- ob_categorical_dmiv(gc$purpose, gc$bad)
  expect_equal(rc$woe,
    log((rc$count_pos / sum(rc$count_pos)) / (rc$count_neg / sum(rc$count_neg))),
    tolerance = 1e-12
  )
  groups <- function(res) sort(vapply(strsplit(res$bin, "%;%", fixed = TRUE),
    function(p) paste(sort(p), collapse = "|"), ""))
  for (f in c("purpose", "credit_history")) {
    a <- ob_categorical_dmiv(gc[[f]], gc$bad)
    a1 <- ob_categorical_dmiv(gc[[f]], gc$bad, bin_method = "woe1")
    expect_identical(groups(a), groups(a1), info = f)
    expect_equal(sort(a$iv), sort(a1$iv), tolerance = 1e-12, info = f)
  }

  # obwoe(): numerical dmiv runs with "woe" and categorical dmiv with "woe1",
  # whose engine WoE is the log odds; the reported WoE follows the convention.
  mc <- obwoe(gc, "bad", "purpose", algorithm = "dmiv")$results$purpose
  ec <- ob_categorical_dmiv(
    OptimalBinningWoE:::.ob_prepare_feature(gc$purpose, "categorical", 20L)$x,
    gc$bad, min_bins = 2, max_bins = 7, bin_method = "woe1"
  )
  expect_identical(mc$bin, ec$bin)
  expect_identical(mc$woe_engine, ec$woe)
  expect_identical(mc$bin_method, "woe1")
  expect_equal(mc$woe_engine, log((mc$count_pos + 0.5) / (mc$count_neg + 0.5)),
    tolerance = 1e-12
  )
  expect_equal(mc$woe, rep_closed_form(mc$count_pos, mc$count_neg, 0.5)$woe,
    tolerance = 1e-12
  )
  m <- obwoe(gc, "bad", "duration", algorithm = "dmiv")$results$duration
  expect_near(m$woe, c(-1.204, -0.51, -0.314, 0.105, 0.611, 0.91), 1e-3)
  expect_equal(m$woe_engine, m$woe, tolerance = 1e-12)
  m1 <- obwoe(gc, "bad", "duration",
    algorithm = "dmiv",
    algorithm_args = list(bin_method = "woe1")
  )$results$duration
  expect_equal(m1$woe, m$woe, tolerance = 1e-12)
  expect_equal(m1$woe_engine, log((m1$count_pos + 0.5) / (m1$count_neg + 0.5)),
    tolerance = 1e-12
  )
})

test_that("categorical dmiv groups depend on bin_method under ties", {
  # Ten levels whose pairwise divergences tie, so the merge order decides.
  b <- c(10, 10, 2, 8, 5, 2, 8, 8, 2, 8)
  g <- c(30, 30, 38, 22, 15, 38, 12, 17, 38, 22)
  lv <- paste0("L", 1:10)
  x <- rep(lv, b + g)
  y <- unlist(lapply(1:10, function(i) rep(c(1, 0), c(b[i], g[i]))))
  groups <- function(bins) sort(vapply(strsplit(bins, "%;%", fixed = TRUE),
    function(p) paste(sort(p, method = "radix"), collapse = "|"), ""),
  method = "radix")
  e1 <- ob_categorical_dmiv(x, y, min_bins = 2, max_bins = 7, bin_method = "woe1")
  e0 <- ob_categorical_dmiv(x, y, min_bins = 2, max_bins = 7, bin_method = "woe")
  expect_identical(groups(e1$bin),
    c("L10", "L1|L2", "L3|L6|L9", "L4", "L5", "L7", "L8"))
  expect_identical(groups(e0$bin),
    c("L10", "L1|L5", "L2", "L3|L6|L9", "L4", "L7", "L8"))
  m <- obwoe(data.frame(x = x, y = y), "y", "x", algorithm = "dmiv")$results$x
  expect_identical(groups(m$bin), groups(e1$bin))
  expect_identical(m$bin, e1$bin)
})

test_that("jedi_mwoe requires three or more classes", {
  skip_if_no_german()
  gc <- rep_german()
  expect_error(
    obwoe(gc, "bad", "duration", algorithm = "jedi_mwoe"),
    "Algorithm 'jedi_mwoe' requires a target with three or more classes; use 'jedi' for a binary target.",
    fixed = TRUE
  )
  skip_if_not_installed("dials")
  expect_false("jedi_mwoe" %in% obwoe_algorithm()$values)
  expect_identical(
    obwoe_algorithm(outcome_type = "multinomial")$values,
    c("auto", "jedi_mwoe")
  )
})

test_that("step_obwoe prep rejects jedi_mwoe for a binary outcome", {
  skip_if_not_installed("recipes")
  skip_if_no_german()
  gc <- rep_german()[, c("duration", "bad")]
  gc$bad <- factor(gc$bad)
  rec <- recipes::recipe(bad ~ duration, data = gc) |>
    step_obwoe(recipes::all_predictors(), outcome = "bad", algorithm = "jedi_mwoe")
  expect_error(recipes::prep(rec, training = gc), "three or more classes")
})

test_that("multinomial WoE and IV are one-vs-rest per class", {
  ir <- data.frame(y = as.integer(iris$Species) - 1L, x = iris$Sepal.Length)
  fit <- obwoe(ir, "y", "x")
  r <- fit$results$x
  J <- length(r$bin)
  expect_identical(fit$algorithm, "jedi_mwoe")
  expect_identical(dim(r$woe), c(J, 3L))
  expect_identical(dim(r$woe_engine), c(J, 3L))
  bin_of <- findInterval(ir$x, r$cutpoints, left.open = TRUE) + 1L
  for (k in 0:2) {
    b <- tabulate(bin_of[ir$y == k], J)
    g <- tabulate(bin_of[ir$y != k], J)
    expect_identical(as.numeric(r$class_counts[, k + 1L]), as.numeric(b))
    cf <- rep_closed_form(b, g)
    expect_equal(r$woe[, k + 1L], cf$woe, tolerance = 1e-12, info = k)
    expect_equal(r$iv[, k + 1L], cf$iv, tolerance = 1e-12, info = k)
  }
  expect_equal(fit$summary$total_iv, sum(r$iv), tolerance = 1e-12)
  expect_identical(r$total_iv, sum(r$iv))

  # Both feature types on German credit, with a three-class target.
  skip_if_no_german()
  gc <- rep_german()
  gc$y3 <- as.integer(factor(gc$housing)) - 1L
  fit <- obwoe(gc[, c("duration", "age", "credit_history", "purpose", "y3")], "y3")
  for (f in fit$summary$feature) {
    r <- fit$results[[f]]
    J <- length(r$bin)
    bin_of <- rep_bin_of(r, gc[[f]])
    for (k in 0:2) {
      b <- tabulate(bin_of[gc$y3 == k], J)
      g <- tabulate(bin_of[gc$y3 != k], J)
      cf <- rep_closed_form(b, g)
      expect_equal(r$woe[, k + 1L], cf$woe, tolerance = 1e-12, info = paste(f, k))
      expect_equal(r$iv[, k + 1L], cf$iv, tolerance = 1e-12, info = paste(f, k))
    }
    expect_equal(r$total_iv, sum(r$iv), tolerance = 1e-12, info = f)
  }
})

test_that("consumers read the new labels and values", {
  skip_if_no_german()
  gc <- rep_german()
  fit <- quiet_constraints(obwoe(gc, "bad", c("duration", "purpose")))
  r <- fit$results$duration
  out <- obwoe_apply(gc, fit)
  expect_true(all(out$duration_bin %in% r$bin))
  expect_identical(out$duration_woe, r$woe[match(out$duration_bin, r$bin)])
  gn <- obwoe_gains(fit, feature = "duration")
  expect_identical(gn$table$bin, r$bin)
  expect_identical(gn$table$woe, r$woe)
  full <- as.data.frame(obwoe_select(fit, detail = "full", iv_min = 0))
  db <- full[full$feature == "duration", ]
  expect_identical(db$bin, r$bin)
  expect_identical(db$bin_lower, c(-Inf, r$cutpoints))
  expect_identical(db$bin_upper, c(r$cutpoints, Inf))
  summ <- summary(fit)
  expect_identical(summ$feature_summary$total_iv[summ$feature_summary$feature == "duration"], r$total_iv)
  expect_output(print(fit), sprintf("duration: IV = %.4f", r$total_iv), fixed = TRUE)
  pdf(NULL)
  on.exit(grDevices::dev.off(), add = TRUE)
  expect_silent(plot(fit, type = "woe", feature = "duration"))
  skip_if_not_installed("RSQLite")
  con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
  on.exit(DBI::dbDisconnect(con), add = TRUE)
  DBI::dbWriteTable(con, "t", gc[, c("duration", "purpose")])
  sql <- obwoe_sql(fit, dialect = "sqlite", output = "both", table = "t")
  got <- DBI::dbGetQuery(con, as.character(sql))
  expect_identical(got$duration_bin, out$duration_bin)
  expect_identical(got$duration_woe, out$duration_woe)
})

test_that("objects fitted by 1.15.0 keep their stored labels and WoE", {
  skip_on_cran()
  legacy <- readRDS(test_path("fixtures", "legacy-1.15.0.rds"))
  fit <- legacy$fits$german
  r <- fit$results$duration
  expect_identical(r$bin[1], "(-Inf;7.000000]")
  gn <- obwoe_gains(fit, feature = "duration")
  expect_identical(gn$table$woe, r$woe)
  expect_identical(summary(fit)$feature_summary$total_iv[1], fit$summary$total_iv[1])
  out <- suppressWarnings(obwoe_apply(legacy$data$german, fit, na_woe = -0.5))
  expect_identical(out$duration_bin, legacy$apply$german$duration_bin)
  expect_identical(out$duration_woe, legacy$apply$german$duration_woe)
  sel <- as.data.frame(obwoe_select(fit, iv_min = 0))
  expect_identical(sort(sel$feature), sort(fit$summary$feature))
  pdf(NULL)
  on.exit(grDevices::dev.off(), add = TRUE)
  expect_silent(plot(fit, type = "woe", feature = "duration"))
})

test_that("latin1 levels are binned and scored as their UTF-8 form", {
  set.seed(1)
  n <- 400
  lv_utf8 <- c("café", "naïve", "plain", "über")
  lv_latin1 <- iconv(lv_utf8, "UTF-8", "latin1")
  expect_identical(Encoding(lv_latin1[1]), "latin1")
  idx <- sample(4L, n, TRUE)
  y <- rbinom(n, 1, c(0.15, 0.3, 0.45, 0.6)[idx])
  d_utf8 <- data.frame(x = lv_utf8[idx], y = y, stringsAsFactors = FALSE)
  d_latin1 <- data.frame(x = lv_latin1[idx], y = y, stringsAsFactors = FALSE)
  d_factor <- data.frame(x = factor(lv_latin1[idx]), y = y)

  for (al in c("jedi", "dmiv", "cm", "sblp", "udt", "orbe")) {
    ref <- suppressWarnings(obwoe(d_utf8, "y", "x", algorithm = al))$results$x
    for (d in list(d_latin1, d_factor)) {
      r <- suppressWarnings(obwoe(d, "y", "x", algorithm = al))$results$x
      expect_true(all(validUTF8(r$bin)), info = al)
      expect_identical(enc2utf8(r$bin), enc2utf8(ref$bin), info = al)
      expect_identical(r$count, ref$count, info = al)
      expect_identical(r$woe, ref$woe, info = al)
    }
  }

  # Fit on latin1 levels, score latin1 and UTF-8 input.
  fit <- obwoe(d_latin1, "y", "x", algorithm = "jedi")
  s_utf8 <- obwoe_apply(d_utf8, fit)
  s_latin1 <- obwoe_apply(d_latin1, fit)
  s_factor <- obwoe_apply(d_factor, fit)
  expect_false(anyNA(s_utf8$x_woe))
  expect_identical(s_latin1$x_woe, s_utf8$x_woe)
  expect_identical(s_factor$x_woe, s_utf8$x_woe)
  r <- fit$results$x
  expect_identical(
    s_utf8$x_woe,
    r$woe[rep_bin_of(r, enc2utf8(d_utf8$x))]
  )

  skip_if_not_installed("recipes")
  d_step <- d_utf8
  d_step$y <- factor(d_step$y)
  rec <- recipes::recipe(y ~ x, data = d_step) |>
    step_obwoe(recipes::all_predictors(), outcome = "y", algorithm = "jedi")
  pr <- recipes::prep(rec, training = d_step)
  new_latin1 <- d_latin1
  new_latin1$y <- d_step$y
  b_utf8 <- recipes::bake(pr, new_data = d_step)
  b_latin1 <- recipes::bake(pr, new_data = new_latin1)
  expect_false(anyNA(b_utf8$x))
  expect_identical(b_latin1$x, b_utf8$x)
})
