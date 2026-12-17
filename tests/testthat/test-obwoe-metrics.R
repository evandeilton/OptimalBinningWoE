# Arquivo pesado: roda no CI e localmente (NOT_CRAN=true), mas não no CRAN,
# para manter o check do CRAN abaixo de 10 minutos no Windows.
skip_on_cran()

# One IV and one set of discrimination metrics across the reporting
# functions: summary(), print(), obwoe_gains(), obwoe_select() and the tidy()
# method of step_obwoe() read the fitted values, and AUC, Gini and KS are those
# of the WoE score.

met_german <- function() {
  gc <- german_credit()
  gc$bad <- gc$target
  gc$target <- NULL
  gc
}

met_credit_data <- function() {
  data(credit_data, package = "modeldata", envir = environment())
  cd <- credit_data
  cd$bad <- as.integer(cd$Status == "bad")
  cd$Status <- NULL
  cd
}

met_binary_algorithms <- function() {
  al <- obwoe_algorithms()
  al$algorithm[!al$multinomial]
}

# Mann-Whitney AUC of a score for the event class, ties counted one half.
met_mw_auc <- function(score, y) {
  rk <- rank(score)
  n1 <- sum(y == 1L)
  n0 <- sum(y == 0L)
  (sum(rk[y == 1L]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

# Every reporting function against the fit, for every successful feature.
met_check_fit <- function(fit, data, info) {
  ok <- fit$summary$feature[!fit$summary$error]
  summ <- summary(fit)$feature_summary
  sel <- as.data.frame(obwoe_select(fit, iv_min = 0))
  scored <- obwoe_apply(data, fit)
  for (f in ok) {
    lab <- paste(info, f)
    tiv <- fit$results[[f]]$total_iv
    g <- obwoe_gains(fit, feature = f)
    s <- sel[sel$feature == f, ]
    expect_equal(summ$total_iv[summ$feature == f], tiv, tolerance = 1e-12, info = lab)
    expect_equal(g$metrics$total_iv, tiv, tolerance = 1e-12, info = lab)
    expect_equal(s$total_iv, tiv, tolerance = 1e-12, info = lab)
    expect_equal(sum(g$table$iv), tiv, tolerance = 1e-12, info = lab)

    mw <- met_mw_auc(scored[[paste0(f, "_woe")]], data$bad)
    expect_equal(g$metrics$auc, mw, tolerance = 1e-12, info = lab)
    expect_equal(g$metrics$gini, 100 * (2 * g$metrics$auc - 1), tolerance = 1e-12, info = lab)
    expect_gte(g$metrics$auc, 0.5)
    expect_equal(s$auc, g$metrics$auc, tolerance = 1e-12, info = lab)
    expect_equal(100 * s$gini, g$metrics$gini, tolerance = 1e-12, info = lab)
    expect_equal(100 * s$ks, g$metrics$ks, tolerance = 1e-12, info = lab)
    expect_identical(g$table$is_na_bin, fit$results[[f]]$is_na_bin, info = lab)
    for (sb in c("woe", "event_rate", "bin")) {
      expect_identical(obwoe_gains(fit, feature = f, sort_by = sb)$metrics, g$metrics,
        info = paste(lab, sb)
      )
    }
  }
}

# Per-feature IV sums of tidy() on a step fitted with the same settings.
met_check_tidy <- function(fit, data, algorithm, info) {
  rec <- recipes::recipe(bad ~ ., data = data[, c(fit$summary$feature, "bad")])
  rec <- step_obwoe(rec, recipes::all_predictors(),
    outcome = "bad",
    algorithm = algorithm, min_bins = 2L, max_bins = 7L
  )
  td <- generics::tidy(suppressWarnings(recipes::prep(rec)), number = 1)
  ok <- fit$summary$feature[!fit$summary$error]
  for (f in ok) {
    rows <- td$terms == f
    expect_equal(sum(td$iv[rows]), fit$results[[f]]$total_iv,
      tolerance = 1e-12, info = paste(info, f)
    )
    expect_identical(td$is_na_bin[rows], fit$results[[f]]$is_na_bin, info = paste(info, f))
  }
}

test_that("every reporting function gives the fitted IV and the WoE-score AUC (German credit)", {
  skip_if_no_german()
  skip_if_not_installed("generics")
  gc <- met_german()[, c("duration", "age", "credit_history", "purpose", "bad")]
  for (a in met_binary_algorithms()) {
    fit <- suppressWarnings(obwoe(gc, "bad", algorithm = a))
    expect_true(any(!fit$summary$error), info = a)
    met_check_fit(fit, gc, a)
    met_check_tidy(fit, gc, a, a)
  }
})

test_that("every reporting function gives the fitted IV and the WoE-score AUC (credit_data)", {
  skip_if_not_installed("modeldata")
  skip_if_not_installed("generics")
  cd <- met_credit_data()
  for (a in met_binary_algorithms()) {
    fit <- suppressWarnings(obwoe(cd, "bad", algorithm = a))
    expect_true(any(!fit$summary$error), info = a)
    met_check_fit(fit, cd, a)
    met_check_tidy(fit, cd, a, a)
  }
})

test_that("summary, gains and select agree on the cm example", {
  skip_if_no_german()
  gc <- met_german()
  m <- obwoe(gc, "bad", c("duration", "credit_history", "age"), algorithm = "cm")
  expect_identical(m$results$duration$count, c(82L, 349L, 396L, 86L, 87L))
  gn <- obwoe_gains(m, feature = "duration")
  sel <- as.data.frame(obwoe_select(m))
  ivs <- c(
    m$summary$total_iv[m$summary$feature == "duration"],
    gn$metrics$total_iv,
    sel$total_iv[sel$feature == "duration"]
  )
  expect_true(all(abs(ivs - 0.2531) < 1e-4))
  expect_identical(ivs[2], ivs[1])
  expect_identical(ivs[3], ivs[1])
  expect_output(print(m), sprintf("duration: IV = %.4f", ivs[1]), fixed = TRUE)

  # WoE decreases along the bins of duration: the AUC is still that of the
  # WoE score, above one half, and agrees with Gini.
  mw <- met_mw_auc(obwoe_apply(gc, m)$duration_woe, gc$bad)
  expect_true(abs(gn$metrics$auc - 0.6310) < 1e-4)
  expect_true(abs(mw - 0.6310) < 1e-4)
  expect_equal(gn$metrics$auc, mw, tolerance = 1e-12)
  expect_true(abs(gn$metrics$gini - 26.19) < 5e-3)
  expect_equal(gn$metrics$gini, 100 * (2 * gn$metrics$auc - 1), tolerance = 1e-12)
  expect_equal(sel$auc[sel$feature == "duration"], gn$metrics$auc, tolerance = 1e-12)
  expect_output(print(gn), "AUC: 0.6310", fixed = TRUE)

  # age has WoE decreasing too; both functions agree with Mann-Whitney.
  ga <- obwoe_gains(m, feature = "age")
  mwa <- met_mw_auc(obwoe_apply(gc, m)$age_woe, gc$bad)
  expect_true(abs(ga$metrics$auc - 0.5756) < 1e-4)
  expect_equal(ga$metrics$auc, mwa, tolerance = 1e-12)
  expect_equal(sel$auc[sel$feature == "age"], ga$metrics$auc, tolerance = 1e-12)
})

test_that("KS and its bin come from the bins sorted by decreasing WoE", {
  skip_if_no_german()
  gc <- met_german()
  m <- obwoe(gc, "bad", "duration", algorithm = "cm")
  g <- obwoe_gains(m, feature = "duration", sort_by = "woe")
  # In WoE order the table's own KS column is the curve the metric reads.
  expect_equal(g$metrics$ks, 100 * max(g$table$ks), tolerance = 1e-12)
  expect_identical(g$metrics$ks_bin, g$table$bin[which.max(g$table$ks)])
  # Another display order leaves the metric unchanged.
  gi <- obwoe_gains(m, feature = "duration", sort_by = "id")
  expect_identical(gi$metrics$ks_bin, g$metrics$ks_bin)
  # KS of the WoE score on the rows.
  w <- obwoe_apply(gc, m)$duration_woe
  s <- sort(unique(w), decreasing = TRUE)
  f1 <- cumsum(tabulate(match(w[gc$bad == 1L], s), length(s))) / sum(gc$bad)
  f0 <- cumsum(tabulate(match(w[gc$bad == 0L], s), length(s))) / sum(1L - gc$bad)
  expect_equal(g$metrics$ks, 100 * max(abs(f1 - f0)), tolerance = 1e-12)
})

test_that("the AUC helper counts ties one half and sorts by decreasing score", {
  f <- OptimalBinningWoE:::.ob_auc_ks_binned
  # Hand count: events in the top bin beat 10 non-events, half-tie 2 more.
  r <- f(pos = c(1, 4, 5), neg = c(10, 2, 1), score = c(-1, 0.5, 2))
  pairs <- 5 * (2 + 10 + 0.5 * 1) + 4 * (10 + 0.5 * 2) + 1 * (0.5 * 10)
  expect_equal(r$auc, pairs / (10 * 13))
  expect_equal(r$gini, 2 * r$auc - 1)
  expect_identical(r$ks_index, 2L)
  # The same bins in any input order.
  o <- c(3, 1, 2)
  r2 <- f(pos = c(1, 4, 5)[o], neg = c(10, 2, 1)[o], score = c(-1, 0.5, 2)[o])
  expect_equal(r2$auc, r$auc)
  expect_equal(r2$ks, r$ks)
  # Two bins with one score are one tied group.
  r3 <- f(pos = c(1, 2, 2), neg = c(10, 1, 1), score = c(-1, 0.5, 0.5))
  r4 <- f(pos = c(1, 4), neg = c(10, 2), score = c(-1, 0.5))
  expect_equal(r3$auc, r4$auc)
  expect_equal(r3$ks, r4$ks)
  # Gini keeps its sign: a reversed score gives a negative value.
  rev <- f(pos = c(1, 4, 5), neg = c(10, 2, 1), score = c(2, 0.5, -1))
  expect_equal(rev$gini, 2 * rev$auc - 1)
  expect_lt(rev$gini, 0)
  # An undefined score in a non-empty bin leaves every metric undefined; an
  # empty bin is ignored.
  na <- f(pos = c(1, 0, 5), neg = c(10, 3, 1), score = c(-1, NA, 2))
  expect_true(all(is.na(unlist(na))))
  empty <- f(pos = c(1, 0, 5), neg = c(10, 0, 1), score = c(-1, NA, 2))
  expect_equal(empty$auc, (5 * (10 + 0.5) + 1 * (0.5 * 10)) / (6 * 11))
})

test_that("an undefined WoE leaves the metrics NA without an error", {
  set.seed(7)
  x <- rnorm(400)
  y <- rbinom(400, 1, plogis(-3.3 + 0.9 * x))
  d <- data.frame(x = x, y = y)
  w <- capture_warnings(
    m <- obwoe(d, "y", "x", algorithm = "dp", control = control.obwoe(woe_smoothing = 0))
  )
  expect_true(any(grepl("woe_smoothing = 0 leaves WoE undefined", w, fixed = TRUE)))
  expect_true(anyNA(m$results$x$woe))
  g <- expect_no_error(obwoe_gains(m, feature = "x"))
  expect_true(is.na(g$metrics$total_iv))
  expect_true(is.na(g$metrics$auc))
  expect_true(is.na(g$metrics$gini))
  expect_true(is.na(g$metrics$ks))
  expect_true(is.na(g$metrics$ks_bin))
  sel <- expect_no_error(as.data.frame(obwoe_select(m)))
  expect_true(is.na(sel$total_iv))
  expect_true(is.na(sel$auc))
  expect_identical(sel$iv_class, factor("Undefined", levels(sel$iv_class)))
  expect_false(sel$error)
  expect_false(sel$selected)
  expect_output(print(g), "AUC: NA", fixed = TRUE)
})

test_that("gains on obwoe_apply() output use the same AUC as the fit", {
  skip_if_no_german()
  gc <- met_german()
  m <- obwoe(gc, "bad", "duration", algorithm = "cm")
  scored <- obwoe_apply(gc, m)
  g_obj <- obwoe_gains(m, feature = "duration")
  g_df <- obwoe_gains(scored, target = gc$bad, feature = "duration", use_column = "bin")
  expect_equal(g_df$metrics$auc, g_obj$metrics$auc, tolerance = 1e-12)
  expect_equal(g_df$metrics$ks, g_obj$metrics$ks, tolerance = 1e-12)
  # Groups whose alphabetical order runs against the event rate.
  set.seed(3)
  grp <- sample(c("a", "b", "c"), 900, TRUE)
  y <- rbinom(900, 1, c(a = 0.1, b = 0.3, c = 0.6)[grp])
  gd <- obwoe_gains(data.frame(g = grp, y = y), target = "y", feature = "g", use_column = "direct")
  w <- gd$table$woe[match(grp, gd$table$bin)]
  expect_equal(gd$metrics$auc, met_mw_auc(w, y), tolerance = 1e-12)
  expect_gt(gd$metrics$auc, 0.5)
  expect_equal(gd$metrics$gini, 100 * (2 * gd$metrics$auc - 1), tolerance = 1e-12)
  for (sb in c("woe", "event_rate", "bin")) {
    expect_identical(
      obwoe_gains(data.frame(g = grp, y = y),
        target = "y", feature = "g",
        use_column = "direct", sort_by = sb
      )$metrics,
      gd$metrics
    )
  }
})

test_that("the NA bin enters the gains table and the metrics", {
  skip_if_not_installed("modeldata")
  cd <- met_credit_data()
  m <- obwoe(cd, "bad", "Income", algorithm = "jedi")
  r <- m$results$Income
  g <- obwoe_gains(m, feature = "Income", sort_by = "woe")
  # The NA bin has the largest WoE, so it heads the WoE order.
  expect_identical(g$table$bin[1], "NA")
  expect_true(g$table$is_na_bin[1])
  expect_equal(g$table$count[1], 381)
  expect_identical(g$table$woe[1], r$woe[r$is_na_bin])
  mw <- met_mw_auc(obwoe_apply(cd, m)$Income_woe, cd$bad)
  expect_equal(g$metrics$auc, mw, tolerance = 1e-12)
  full <- as.data.frame(obwoe_select(m, detail = "full"))
  expect_identical(full$is_na_bin, r$is_na_bin)
  expect_identical(full$woe, r$woe)
  expect_identical(full$iv, r$iv)
  expect_identical(unique(full$total_iv), r$total_iv)
  expect_true(is.na(full$bin_lower[r$is_na_bin]))
})

test_that("objects fitted by 1.15.0 report their stored values", {
  skip_on_cran()
  legacy <- readRDS(test_path("fixtures", "legacy-1.15.0.rds"))
  for (nm in names(legacy$fits)) {
    fit <- legacy$fits[[nm]]
    expect_null(fit$results[[1]]$woe_engine)
    sel <- as.data.frame(obwoe_select(fit, iv_min = 0))
    for (f in fit$summary$feature) {
      lab <- paste(nm, f)
      r <- fit$results[[f]]
      stored_iv <- fit$summary$total_iv[fit$summary$feature == f]
      g <- obwoe_gains(fit, feature = f)
      expect_identical(g$table$woe, r$woe, info = lab)
      expect_identical(g$table$iv, r$iv, info = lab)
      expect_identical(g$metrics$total_iv, stored_iv, info = lab)
      expect_identical(sel$total_iv[sel$feature == f], stored_iv, info = lab)
      expect_identical(summary(fit)$feature_summary$total_iv[
        summary(fit)$feature_summary$feature == f
      ], stored_iv, info = lab)
      # AUC of the stored WoE, from the stored counts expanded to rows.
      w <- c(rep(r$woe, r$count_pos), rep(r$woe, r$count_neg))
      yy <- c(rep(1L, sum(r$count_pos)), rep(0L, sum(r$count_neg)))
      expect_equal(g$metrics$auc, met_mw_auc(w, yy), tolerance = 1e-12, info = lab)
      expect_equal(sel$auc[sel$feature == f], g$metrics$auc, tolerance = 1e-12, info = lab)
    }
  }
  # Missing-value bins of 1.15.0: the trailing numerical "NA" bin of udt and
  # the categorical level "NA".
  expect_identical(
    obwoe_gains(legacy$fits$income_udt, feature = "Income")$table$is_na_bin,
    c(rep(FALSE, 4), TRUE)
  )
  expect_identical(
    obwoe_gains(legacy$fits$home_dp, feature = "Home")$table$is_na_bin,
    c(rep(FALSE, 6), TRUE)
  )
  expect_false(any(obwoe_gains(legacy$fits$german, feature = "duration")$table$is_na_bin))
})

test_that("multinomial fits: clear gains error, working summary, print and plots", {
  set.seed(1)
  n <- 600
  d <- data.frame(x = rnorm(n), c = sample(letters[1:4], n, TRUE))
  d$y <- as.integer(cut(d$x + rnorm(n), c(-Inf, -0.5, 0.5, Inf))) - 1L
  m <- obwoe(d, "y", c("x", "c"))
  expect_error(
    obwoe_gains(m, feature = "x"),
    "obwoe_gains() supports binary targets; feature 'x' was fitted on a 3-class target.",
    fixed = TRUE
  )
  expect_error(obwoe_gains(m), "3-class target")
  expect_error(obwoe_select(m), "binary targets only")
  r <- m$results$x
  expect_equal(r$total_iv, sum(r$iv), tolerance = 1e-12)
  fs <- summary(m)$feature_summary
  expect_identical(fs$total_iv[fs$feature == "x"], r$total_iv)
  expect_output(print(m), sprintf("x: IV = %.4f", r$total_iv), fixed = TRUE)
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off(), add = TRUE)
  expect_no_error(plot(m, type = "iv"))
  expect_no_error(plot(m, type = "woe", feature = c("x", "c")))
  expect_no_error(plot(m, type = "bins", feature = "x"))
})

test_that("step_obwoe() stops on a multinomial outcome; obwoe() keeps the IV matrix", {
  set.seed(1)
  n <- 600
  d <- data.frame(x = rnorm(n), v = sample(c("a", "b", "c"), n, TRUE))
  d$y <- factor(as.integer(cut(d$x + rnorm(n), c(-Inf, -0.5, 0.5, Inf))) - 1L)
  skip_if_not_installed("recipes")
  # One numerical and one categorical predictor.
  for (f in c("x", "v")) {
    rec <- step_obwoe(recipes::recipe(d[c(f, "y")], y ~ .),
      recipes::all_predictors(),
      outcome = "y", max_bins = 7L
    )
    expect_error(
      recipes::prep(rec, training = d[c(f, "y")]),
      "supports binary outcomes; 'y' has 3 classes",
      info = f
    )
  }
  m <- quiet_constraints(obwoe(d, "y", "x", max_bins = 7L))
  r <- m$results$x
  expect_identical(dim(r$iv), c(length(r$bin), 3L))
  expect_equal(sum(r$iv), r$total_iv, tolerance = 1e-12)
})

test_that("an undefined IV is labeled Undefined and counted in printed summaries", {
  set.seed(7)
  d <- data.frame(x = rnorm(400), z = rnorm(400))
  d$y <- rbinom(400, 1, plogis(-3.3 + 0.9 * d$x))
  m <- suppressWarnings(obwoe(d, "y", c("x", "z"),
    algorithm = "dp",
    control = control.obwoe(woe_smoothing = 0)
  ))
  expect_true(is.na(m$results$x$total_iv))
  expect_true(is.finite(m$results$z$total_iv))
  s <- summary(m)
  fs <- s$feature_summary
  expect_identical(as.character(fs$iv_class[fs$feature == "x"]), "Undefined")
  expect_false(fs$error[fs$feature == "x"])
  expect_identical(s$aggregate$n_undefined_iv, 1L)
  expect_identical(s$aggregate$total_iv_sum, m$results$z$total_iv)
  out <- capture.output(print(s))
  expect_true(any(grepl("Undefined IV: 1 feature, left out of the IV statistics", out, fixed = TRUE)))
  expect_true(any(grepl("Undefined   : 1 features", out, fixed = TRUE)))
  expect_false(any(grepl("nothing was measured", out, fixed = TRUE)))
  # With every IV undefined the total is NA and the note does not appear.
  s1 <- summary(suppressWarnings(obwoe(d, "y", "x",
    algorithm = "dp",
    control = control.obwoe(woe_smoothing = 0)
  )))
  out1 <- capture.output(print(s1))
  expect_true(any(grepl("Total IV: NA", out1, fixed = TRUE)))
  expect_true(any(grepl("Undefined IV: 1 feature,", out1, fixed = TRUE)))
  expect_false(any(grepl("nothing was measured", out1, fixed = TRUE)))
  # A failed feature stays "Error".
  expect_identical(
    as.character(OptimalBinningWoE:::.ob_iv_class(c(NA, NA, 0.2), c(TRUE, FALSE, FALSE))),
    c("Error", "Undefined", "Medium")
  )

  rec <- recipes::recipe(y ~ x + z, data = d)
  rec <- step_obwoe(rec, x, z,
    outcome = "y", algorithm = "dp", max_bins = 7L,
    control = list(woe_smoothing = 0)
  )
  pr <- suppressWarnings(recipes::prep(rec))
  out <- capture.output(print(pr$steps[[1]]))
  expect_true(any(grepl(
    sprintf("total IV=%.4f (1 undefined)", m$results$z$total_iv), out,
    fixed = TRUE
  )))
})

test_that("obwoe_sql() prints the fitted total IV in its header", {
  sql_iv <- function(sql, feature) {
    hdr <- strsplit(attr(sql, "header"), "\n", fixed = TRUE)[[1]]
    line <- grep(sprintf("^--   %s ", feature), hdr, value = TRUE)
    sub("^.* ", "", line)
  }
  set.seed(7)
  d <- data.frame(x = rnorm(400), z = rnorm(400))
  d$y <- rbinom(400, 1, plogis(-3.3 + 0.9 * d$x))
  m <- suppressWarnings(obwoe(d, "y", c("x", "z"),
    algorithm = "dp",
    control = control.obwoe(woe_smoothing = 0)
  ))
  sql <- obwoe_sql(m, style = "case")
  # Undefined total IV prints as "-", not the sum of the defined bins.
  expect_identical(sql_iv(sql, "x"), "-")
  expect_identical(sql_iv(sql, "z"), formatC(m$results$z$total_iv, format = "f", digits = 5))

  skip_on_cran()
  legacy <- readRDS(test_path("fixtures", "legacy-1.15.0.rds"))
  fit <- legacy$fits$german
  # duration stores no total of its own: the summary total is printed.
  expect_null(fit$results$duration$total_iv)
  sql <- obwoe_sql(fit, style = "case")
  for (f in fit$summary$feature) {
    expect_identical(sql_iv(sql, f),
      formatC(fit$summary$total_iv[fit$summary$feature == f], format = "f", digits = 5),
      info = f
    )
  }
  # A step prepped by 1.15.0 prints its stored totals.
  step <- legacy$step$steps[[1]]
  sql <- obwoe_sql(step, style = "case")
  for (f in names(step$binning_results)) {
    expect_identical(sql_iv(sql, f),
      formatC(step$binning_results[[f]]$total_iv, format = "f", digits = 5),
      info = f
    )
  }
  # Without a stored total, the sum of the stored IV, NA when one is NA.
  r <- list(iv = c(0.1, 0.2))
  expect_identical(OptimalBinningWoE:::.ob_total_iv(r), sum(r$iv))
  expect_true(is.na(OptimalBinningWoE:::.ob_total_iv(list(iv = c(0.1, NA)))))
  expect_true(is.na(OptimalBinningWoE:::.ob_total_iv(list())))
})

test_that("gains on the _bin column reproduce the fitted WoE, IV and total IV", {
  skip_if_no_german()
  skip_if_not_installed("modeldata")
  gc <- met_german()
  cd <- met_credit_data()
  cases <- list(
    list(data = gc, f = "duration", a = c("cm", "dp", "mob", "jedi")),
    list(data = gc, f = "purpose", a = c("dp", "jedi", "sblp")),
    list(data = cd, f = "Income", a = c("jedi", "udt", "mdlp")),
    list(data = cd, f = "Home", a = c("jedi", "dp"))
  )
  for (cs in cases) {
    for (a in cs$a) {
      lab <- paste(a, cs$f)
      m <- suppressWarnings(obwoe(cs$data, "bad", cs$f, algorithm = a))
      r <- m$results[[cs$f]]
      g <- obwoe_gains(obwoe_apply(cs$data, m),
        target = cs$data$bad, feature = cs$f,
        use_column = "bin"
      )
      t <- g$table[match(r$bin, g$table$bin), ]
      expect_equal(t$count, r$count, info = lab)
      expect_equal(t$woe, r$woe, tolerance = 1e-12, info = lab)
      expect_equal(t$iv, r$iv, tolerance = 1e-12, info = lab)
      expect_equal(g$metrics$total_iv, r$total_iv, tolerance = 1e-12, info = lab)
      expect_identical(t$is_na_bin, r$is_na_bin, info = lab)
      go <- obwoe_gains(m, feature = cs$f)
      expect_equal(g$metrics$auc, go$metrics$auc, tolerance = 1e-12, info = lab)
    }
  }
  # The cm example: 0.2531 on both paths.
  m <- obwoe(gc, "bad", "duration", algorithm = "cm")
  g <- obwoe_gains(obwoe_apply(gc, m), target = gc$bad, feature = "duration", use_column = "bin")
  expect_true(abs(g$metrics$total_iv - 0.2531) < 1e-4)
  # Smoothing of the data-frame path.
  m0 <- obwoe(gc, "bad", "duration", algorithm = "cm", control = control.obwoe(woe_smoothing = 0))
  g0 <- obwoe_gains(obwoe_apply(gc, m0),
    target = gc$bad, feature = "duration",
    use_column = "bin", woe_smoothing = 0
  )
  expect_equal(g0$metrics$total_iv, m0$results$duration$total_iv, tolerance = 1e-12)
  expect_error(obwoe_gains(gc, target = "bad", feature = "duration", woe_smoothing = -1), ">= 0")
  expect_error(obwoe_gains(gc, target = "bad", feature = "duration", woe_smoothing = NA), "single finite number")
})

# A credit-style score where a higher value means a lower event rate, and a
# score whose event rate is not monotone in it.
met_scores <- function() {
  set.seed(101)
  n <- 3000
  score <- round(rnorm(n, 600, 60))
  y <- rbinom(n, 1, plogis(-1 - (score - 600) / 40))
  u <- round(runif(n, -3, 3), 1)
  yu <- rbinom(n, 1, plogis(-1.5 + 0.5 * u^2 - 0.4 * u))
  list(score = score, y = y, u = u, yu = yu)
}

test_that("gains of a score column measure the score, not the best ordering", {
  s <- met_scores()
  d <- data.frame(score = s$score, y = s$y)
  g <- obwoe_gains(d, target = "y", feature = "score", use_column = "direct")
  mw <- met_mw_auc(s$score, s$y)
  expect_equal(g$metrics$auc, mw, tolerance = 1e-12)
  expect_lt(g$metrics$auc, 0.5)
  expect_lt(g$metrics$gini, 0)
  expect_equal(g$metrics$gini, 100 * (2 * g$metrics$auc - 1), tolerance = 1e-12)
  # KS of the score on the rows.
  v <- sort(unique(s$score), decreasing = TRUE)
  f1 <- cumsum(tabulate(match(s$score[s$y == 1L], v), length(v))) / sum(s$y)
  f0 <- cumsum(tabulate(match(s$score[s$y == 0L], v), length(v))) / sum(1L - s$y)
  expect_equal(g$metrics$ks, 100 * max(abs(f1 - f0)), tolerance = 1e-12)

  # Deciles: the AUC of the decile index.
  gq <- obwoe_gains(d, target = "y", feature = "score", use_column = "direct", n_groups = 10)
  br <- unique(stats::quantile(s$score, seq(0, 1, 0.1)))
  idx <- as.integer(cut(s$score, br, include.lowest = TRUE))
  expect_equal(gq$metrics$auc, met_mw_auc(idx, s$y), tolerance = 1e-12)
  expect_lt(gq$metrics$auc, 0.5)
  expect_equal(gq$metrics$gini, 100 * (2 * gq$metrics$auc - 1), tolerance = 1e-12)
  # The same groups as an ordered factor rank alike.
  go <- obwoe_gains(data.frame(b = factor(idx, ordered = TRUE), y = s$y),
    target = "y", feature = "b", use_column = "direct"
  )
  expect_equal(go$metrics$auc, gq$metrics$auc, tolerance = 1e-12)

  # Non-monotone score: its AUC is below that of the groups ranked by their
  # own event rate (unordered groups).
  du <- data.frame(u = s$u, y = s$yu)
  gu <- obwoe_gains(du, target = "y", feature = "u", use_column = "direct")
  expect_equal(gu$metrics$auc, met_mw_auc(s$u, s$yu), tolerance = 1e-12)
  oracle <- obwoe_gains(transform(du, u = as.character(u)),
    target = "y", feature = "u", use_column = "direct"
  )
  w <- oracle$table$woe[match(as.character(s$u), oracle$table$bin)]
  expect_equal(oracle$metrics$auc, met_mw_auc(w, s$yu), tolerance = 1e-12)
  expect_lt(gu$metrics$auc + 0.1, oracle$metrics$auc)
})

test_that("_bin and _woe groupings reproduce the fitted metrics", {
  skip_if_no_german()
  gc <- met_german()
  for (a in c("cm", "jedi", "mob")) {
    m <- quiet_constraints(obwoe(gc, "bad", c("duration", "purpose"), algorithm = a))
    ap <- obwoe_apply(gc, m)
    for (f in c("duration", "purpose")) {
      lab <- paste(a, f)
      go <- obwoe_gains(m, feature = f)
      for (uc in c("bin", "woe")) {
        g <- obwoe_gains(ap, target = gc$bad, feature = f, use_column = uc)
        expect_equal(g$metrics$auc, go$metrics$auc, tolerance = 1e-12, info = paste(lab, uc))
        expect_equal(g$metrics$ks, go$metrics$ks, tolerance = 1e-12, info = paste(lab, uc))
        expect_equal(g$metrics$total_iv, go$metrics$total_iv, tolerance = 1e-12, info = paste(lab, uc))
      }
    }
  }
})

test_that("gains of a holdout _bin column rank bins by the deployed WoE", {
  skip_if_no_german()
  gc <- met_german()
  set.seed(4)
  idx <- sample(nrow(gc), 500)
  tr <- gc[idx, ]
  ho <- gc[-idx, ]
  feats <- c("duration", "age", "amount", "purpose", "savings", "credit_history", "property")
  m <- suppressWarnings(obwoe(tr, "bad", feats, algorithm = "jedi"))
  ap <- suppressWarnings(obwoe_apply(ho, m))
  n_differ <- 0L
  for (f in feats) {
    w <- ap[[paste0(f, "_woe")]]
    g <- obwoe_gains(ap, target = ho$bad, feature = f)
    expect_equal(g$metrics$auc, met_mw_auc(w, ho$bad), tolerance = 1e-12, info = f)
    v <- sort(unique(w), decreasing = TRUE)
    f1 <- cumsum(tabulate(match(w[ho$bad == 1L], v), length(v))) / sum(ho$bad)
    f0 <- cumsum(tabulate(match(w[ho$bad == 0L], v), length(v))) / sum(1L - ho$bad)
    expect_equal(g$metrics$ks, 100 * max(abs(f1 - f0)), tolerance = 1e-12, info = f)
    expect_identical(obwoe_gains(ap, target = ho$bad, feature = f, use_column = "bin")$metrics, g$metrics)
    # Without the _woe column the bins are ranked in-sample.
    gi <- obwoe_gains(ap[paste0(f, "_bin")], target = ho$bad, feature = f, use_column = "bin")
    wi <- gi$table$woe[match(ap[[paste0(f, "_bin")]], gi$table$bin)]
    expect_equal(gi$metrics$auc, met_mw_auc(wi, ho$bad), tolerance = 1e-12, info = f)
    expect_gte(gi$metrics$auc, g$metrics$auc - 1e-12)
    if (abs(gi$metrics$auc - g$metrics$auc) > 1e-6) n_differ <- n_differ + 1L
    # The table reports the holdout's own WoE and IV.
    expect_equal(g$table$woe, gi$table$woe, tolerance = 1e-12, info = f)
  }
  expect_gt(n_differ, 0L)

  # A _woe column that varies within a bin is an error.
  bad <- ap
  bad$duration_woe[1] <- bad$duration_woe[1] + 1
  expect_error(
    obwoe_gains(bad, target = ho$bad, feature = "duration"),
    "is not constant within the bins"
  )
})

test_that("quantile-group KS bin is a label", {
  s <- met_scores()
  g <- obwoe_gains(data.frame(score = s$score, y = s$y),
    target = "y", feature = "score", use_column = "direct", n_groups = 10
  )
  expect_type(g$metrics$ks_bin, "character")
  expect_true(g$metrics$ks_bin %in% as.character(g$table$bin))
})
