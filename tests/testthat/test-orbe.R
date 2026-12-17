# Arquivo pesado: roda no CI e localmente (NOT_CRAN=true), mas não no CRAN,
# para manter o check do CRAN abaixo de 10 minutos no Windows.
skip_on_cran()

# Tests for the Order-Restricted Bayesian Evidence engines:
# ob_numerical_orbe() and ob_categorical_orbe().

# ------------------------------------------------------------------------------
# Reference implementation in R: exhaustive search over contiguous partitions
# ------------------------------------------------------------------------------

# Beta prior with mean pi0 and `strength` pseudo-events of the minority class
orbe_prior <- function(pi0, strength = 1) {
  strength * c(pi0, 1 - pi0) / min(pi0, 1 - pi0)
}

# Log evidence of a bin with n rows and e events
orbe_f <- function(n, e, ab) {
  lbeta(ab[1] + e, ab[2] + n - e) - lbeta(ab[1], ab[2])
}

# Leave-one-out log predictive score of a bin
orbe_f_loo <- function(n, e, ab) {
  den <- sum(ab) + n - 1
  ifelse(e > 0, e * log((ab[1] + e - 1) / den), 0) +
    ifelse(n - e > 0, (n - e) * log((ab[2] + n - e - 1) / den), 0)
}

# Log of the number of partitions of u atoms into at most k groups, k = 1..kmax:
# contiguous groups (numerical) or any groups (categorical, Stirling numbers)
orbe_log_prior <- function(u, kmax, contiguous = TRUE) {
  stirling <- function(k) {
    j <- 0:k
    sum((-1)^j * choose(k, j) * (k - j)^u) / factorial(k)
  }
  exact <- if (contiguous) choose(u - 1, seq_len(kmax) - 1) else vapply(seq_len(kmax), stirling, 0)
  log(cumsum(exact))
}

# Best additive score for every bin count, by enumeration of the cuts.
# `ok` receives the posterior logits of the bins and returns TRUE or FALSE.
orbe_brute <- function(n, e, ab, n_min, kmax, ok, f = orbe_f) {
  u <- length(n)
  best <- rep(-Inf, kmax)
  part <- vector("list", kmax)
  for (k in seq_len(min(kmax, u))) {
    cuts <- if (k == 1) list(integer(0)) else utils::combn(u - 1, k - 1, simplify = FALSE)
    for (cc in cuts) {
      g <- findInterval(seq_len(u), c(cc, u) + 1, left.open = FALSE) + 1
      bn <- as.numeric(tapply(n, g, sum))
      be <- as.numeric(tapply(e, g, sum))
      if (any(bn < n_min)) next
      if (!ok(digamma(ab[1] + be) - digamma(ab[2] + bn - be))) next
      val <- sum(f(bn, be, ab))
      if (val > best[k]) {
        best[k] <- val
        part[[k]] <- bn
      }
    }
  }
  list(best = best, part = part)
}

# Small numerical data set with few distinct values
orbe_small <- function(seed, u = 9, n = 400) {
  set.seed(seed)
  x <- sample(seq_len(u), n, replace = TRUE)
  y <- rbinom(n, 1, plogis(-1.5 + 0.35 * x + rnorm(u, 0, 0.4)[x]))
  list(x = x, y = y)
}

strictly_increasing <- function(r) all(diff(r) > 0)
strictly_decreasing <- function(r) all(diff(r) < 0)
is_peak <- function(r) {
  d <- sign(diff(r))
  all(d != 0) && !is.unsorted(-d)
}

# Categories in the order the categorical engine searches (observed event
# rate, then count, then name byte-wise), with their counts; the groups have
# no constraint on their logits
orbe_cat_order <- function(f, y, ab) {
  n <- as.numeric(table(f))
  e <- as.numeric(tapply(y, f, sum))
  ord <- order(e / n, n, names(table(f)), method = "radix")
  list(n = n[ord], e = e[ord], names = names(table(f))[ord], ok = function(r) TRUE)
}

# Best score over all set partitions of the categories (restricted growth
# strings), with the groups of the best one; `pen[k]` is subtracted from the
# score of a partition into k groups
orbe_set_partitions <- function(n, e, ab, f = orbe_f, pen = rep(0, length(n))) {
  m <- length(n)
  best <- -Inf
  arg <- NULL
  lab <- rep(1L, m)
  repeat {
    val <- sum(f(as.numeric(tapply(n, lab, sum)), as.numeric(tapply(e, lab, sum)), ab)) -
      pen[max(lab)]
    if (val > best) {
      best <- val
      arg <- lab
    }
    # Next restricted growth string
    i <- m
    while (i > 1 && lab[i] > max(lab[seq_len(i - 1)])) i <- i - 1
    if (i == 1) break
    lab[i] <- lab[i] + 1L
    if (i < m) lab[(i + 1):m] <- 1L
  }
  list(best = best, groups = split(seq_len(m), arg))
}

# ------------------------------------------------------------------------------
# Numerical: exactness
# ------------------------------------------------------------------------------

test_that("numerical orbe matches exhaustive search without a shape", {
  for (seed in 1:6) {
    d <- orbe_small(seed)
    n <- as.numeric(table(d$x))
    e <- as.numeric(tapply(d$y, d$x, sum))
    ab <- orbe_prior(mean(d$y))
    n_min <- ceiling(0.05 * length(d$x))
    ref <- orbe_brute(n, e, ab, n_min, 6, function(r) TRUE)
    # Prior over partitions: minus log the number of partitions into <= k bins
    ref_score <- ref$best - orbe_log_prior(length(n), 6)

    fit <- ob_numerical_orbe(d$x, d$y,
      min_bins = 1, max_bins = 6,
      monotonic_trend = "none", criterion = "evidence"
    )
    flat <- ob_numerical_orbe(d$x, d$y,
      min_bins = 1, max_bins = 6, monotonic_trend = "none",
      criterion = "evidence", partition_prior = "uniform"
    )
    ok <- is.finite(ref$best)
    expect_equal(flat$log_score_by_bins[ok], ref$best[ok], tolerance = 1e-9)
    expect_equal(flat$log_score, max(ref$best), tolerance = 1e-9)
    got <- fit$log_score_by_bins
    expect_equal(got[is.finite(ref_score)], ref_score[is.finite(ref_score)],
      tolerance = 1e-9
    )
    k <- which.max(ref_score)
    expect_equal(length(fit$bin), k)
    expect_equal(as.numeric(fit$count), ref$part[[k]])
    expect_equal(fit$log_score, max(ref_score), tolerance = 1e-9)
  }
})

test_that("numerical orbe matches exhaustive search under each shape", {
  shapes <- list(
    ascending = strictly_increasing,
    descending = strictly_decreasing,
    peak = is_peak,
    valley = function(r) is_peak(-r)
  )
  for (seed in 11:14) {
    d <- orbe_small(seed)
    n <- as.numeric(table(d$x))
    e <- as.numeric(tapply(d$y, d$x, sum))
    ab <- orbe_prior(mean(d$y))
    n_min <- ceiling(0.05 * length(d$x))
    for (shape in names(shapes)) {
      ref <- orbe_brute(n, e, ab, n_min, 5, shapes[[shape]])
      fit <- ob_numerical_orbe(d$x, d$y,
        min_bins = 1, max_bins = 5,
        monotonic_trend = shape, criterion = "evidence"
      )
      k <- length(fit$bin)
      expect_true(is.finite(ref$best[k]))
      expect_equal(as.numeric(fit$count), ref$part[[k]], info = paste(seed, shape))

      # Score = additive part + log Bayes factor of the order
      log_mass <- -lfactorial(k)
      if (shape %in% c("peak", "valley")) log_mass <- log_mass + (k - 1) * log(2)
      bf <- if (k > 1) log(fit$order_probability) - log_mass else 0
      expect_equal(fit$log_score,
        ref$best[k] + bf - orbe_log_prior(length(n), 5)[k],
        tolerance = 1e-8, info = paste(seed, shape)
      )
      # Feasibility of every bin count agrees with the enumeration
      expect_equal(
        is.finite(fit$log_score_by_bins),
        is.finite(ref$best[seq_along(fit$log_score_by_bins)])
      )
    }
  }
})

test_that("order_probability agrees with simulation", {
  set.seed(42)
  x <- rnorm(1500)
  y <- rbinom(1500, 1, plogis(-1 + 0.25 * x))
  fit <- ob_numerical_orbe(x, y,
    min_bins = 4, max_bins = 4, bin_cutoff = 0.1,
    monotonic_trend = "ascending"
  )
  ab <- orbe_prior(mean(y))
  draws <- sapply(seq_along(fit$bin), function(i) {
    rbeta(2e5, ab[1] + fit$count_pos[i], ab[2] + fit$count_neg[i])
  })
  mc <- mean(apply(draws, 1, function(r) all(diff(r) > 0)))
  expect_equal(fit$order_probability, mc, tolerance = 0.01)

  # A peak includes both monotone orders, so its probability is larger
  fit_p <- ob_numerical_orbe(x, y,
    min_bins = 4, max_bins = 4, bin_cutoff = 0.1,
    monotonic_trend = "peak"
  )
  ab_draws <- sapply(seq_along(fit_p$bin), function(i) {
    rbeta(2e5, ab[1] + fit_p$count_pos[i], ab[2] + fit_p$count_neg[i])
  })
  mc_p <- mean(apply(ab_draws, 1, is_peak))
  expect_equal(fit_p$order_probability, mc_p, tolerance = 0.01)
})

# ------------------------------------------------------------------------------
# Numerical: contract and invariants
# ------------------------------------------------------------------------------

test_that("numerical orbe returns a valid, monotone fit", {
  data <- generate_test_data(n = 1000, seed = 501)
  fit <- ob_numerical_orbe(data$feature, data$target)

  validate_binning_result(fit, type = "numerical")
  validate_woe_values(fit$woe)
  expect_equal(sum(fit$count), length(data$feature))
  expect_equal(length(fit$cutpoints), length(fit$bin) - 1)
  expect_true(fit$monotonic_trend %in% c("ascending", "descending"))
  expect_true(strictly_increasing(fit$woe) || strictly_decreasing(fit$woe))
  expect_true(all(fit$count >= ceiling(0.05 * length(data$feature))))
  expect_true(all(fit$woe_lower < fit$woe & fit$woe < fit$woe_upper))
  expect_true(all(fit$woe_se > 0))
  expect_true(fit$total_iv_corrected >= 0)
  expect_true(fit$order_probability > 0 && fit$order_probability <= 1)
  expect_equal(fit$total_iv, sum(fit$iv))
})

test_that("numerical orbe WoE is the digamma posterior mean", {
  data <- generate_test_data(n = 800, seed = 502)
  fit <- ob_numerical_orbe(data$feature, data$target, prior_strength = 2)
  pi0 <- mean(data$target)
  ab <- orbe_prior(pi0, 2)
  A <- ab[1] + fit$count_pos
  B <- ab[2] + fit$count_neg
  expect_equal(fit$woe, digamma(A) - digamma(B) - qlogis(pi0), tolerance = 1e-10)
  expect_equal(fit$woe_se, sqrt(trigamma(A) + trigamma(B)), tolerance = 1e-10)
  expect_equal(fit$woe_lower, qlogis(qbeta(0.025, A, B)) - qlogis(pi0), tolerance = 1e-8)
  expect_equal(fit$woe_upper, qlogis(qbeta(0.975, A, B)) - qlogis(pi0), tolerance = 1e-8)
})

test_that("numerical orbe selects the number of bins from the data", {
  set.seed(503)
  x <- rnorm(3000)
  # No relationship: one bin under the evidence, when allowed
  y0 <- rbinom(3000, 1, 0.2)
  fit0 <- ob_numerical_orbe(x, y0, min_bins = 1, max_bins = 10, criterion = "evidence")
  expect_equal(length(fit0$bin), 1)
  expect_equal(fit0$bin, "(-Inf;+Inf]")
  expect_equal(length(fit0$cutpoints), 0)

  # Two-level step: max_bins is not reached and a cut falls near the step
  y2 <- rbinom(3000, 1, ifelse(x > 0.3, 0.45, 0.10))
  fit2 <- ob_numerical_orbe(x, y2, min_bins = 1, max_bins = 10)
  expect_lt(length(fit2$bin), 10)
  expect_lt(min(abs(fit2$cutpoints - 0.3)), 0.15)

  # A penalty per bin recovers the two levels
  fit3 <- ob_numerical_orbe(x, y2,
    min_bins = 1, max_bins = 10,
    criterion = "evidence", bin_penalty = 3
  )
  expect_equal(length(fit3$bin), 2)
  expect_lt(abs(fit3$cutpoints - 0.3), 0.15)
})

test_that("numerical orbe recovers a peak", {
  set.seed(504)
  x <- runif(4000, -2, 2)
  y <- rbinom(4000, 1, plogis(0.5 - 1.5 * x^2))
  fit <- ob_numerical_orbe(x, y, monotonic_trend = "peak")
  expect_true(is_peak(fit$woe))
  expect_gt(length(fit$bin), 2)
  expect_gt(which.max(fit$woe), 1)
  expect_lt(which.max(fit$woe), length(fit$bin))

  fit_v <- ob_numerical_orbe(x, 1L - y, monotonic_trend = "valley")
  expect_equal(fit_v$count, fit$count)
  expect_true(is_peak(-fit_v$woe))
})

test_that("numerical orbe is invariant to row order and monotone transformations", {
  set.seed(505)
  x <- round(rexp(1500), 2)
  y <- rbinom(1500, 1, plogis(-2 + x))
  fit <- ob_numerical_orbe(x, y)

  idx <- sample(length(x))
  fit_perm <- ob_numerical_orbe(x[idx], y[idx])
  expect_identical(fit_perm$bin, fit$bin)
  expect_identical(fit_perm$woe, fit$woe)

  fit_log <- ob_numerical_orbe(log1p(x), y)
  expect_identical(fit_log$count, fit$count)
  expect_equal(fit_log$woe, fit$woe)
  expect_equal(expm1(fit_log$cutpoints), fit$cutpoints, tolerance = 1e-10)

  # A decreasing transformation mirrors the bins
  fit_neg <- ob_numerical_orbe(-x, y)
  expect_equal(fit_neg$monotonic_trend, "descending")
})

test_that("numerical orbe follows the NA and infinity rules", {
  set.seed(506)
  x <- rnorm(600)
  y <- rbinom(600, 1, plogis(x))
  fit <- ob_numerical_orbe(x, y)

  x_na <- c(x, NA, NaN, NA)
  y_na <- c(y, 1L, 0L, 1L)
  fit_na <- ob_numerical_orbe(x_na, y_na)
  expect_identical(fit_na$bin, c(fit$bin, "NA"))
  expect_identical(fit_na$count, c(fit$count, 3L))
  expect_identical(fit_na$woe_lower[length(fit_na$bin)], NA_real_)
  expect_na_bin(fit_na, is.na(x_na), y_na)
  expect_engine_part(fit_na, fit)

  x_inf <- c(x, -Inf, Inf)
  y_inf <- c(y, 0L, 1L)
  fit_inf <- ob_numerical_orbe(x_inf, y_inf)
  expect_equal(sum(fit_inf$count), 602)
  expect_true(all(is.finite(fit_inf$cutpoints)))

  expect_error(ob_numerical_orbe(c(1, 2, 3), c(1L, NA, 0L)), "missing")
  expect_error(ob_numerical_orbe(rep(NA_real_, 4), c(0L, 1L, 0L, 1L)), "is missing")
})

test_that("numerical orbe validates its arguments", {
  x <- c(1, 2, 3, 4, 5, 6)
  y <- c(0L, 0L, 1L, 0L, 1L, 1L)
  expect_error(ob_numerical_orbe(x, y[-1]), "match")
  expect_error(ob_numerical_orbe(numeric(0), integer(0)), "empty")
  expect_error(ob_numerical_orbe(x, y, min_bins = 0), "min_bins")
  expect_error(ob_numerical_orbe(x, y, min_bins = 4, max_bins = 3), "max_bins")
  expect_error(ob_numerical_orbe(x, y, bin_cutoff = 1), "bin_cutoff")
  expect_error(ob_numerical_orbe(x, y, max_n_prebins = 1), "max_n_prebins")
  expect_error(ob_numerical_orbe(x, y, monotonic_trend = "up"), "monotonic_trend")
  expect_error(ob_numerical_orbe(x, y, prior_strength = 0), "prior_strength")
  expect_error(ob_numerical_orbe(x, y, credible_level = 1), "credible_level")
  expect_error(ob_numerical_orbe(x, rep(0L, 6)), "both classes")
  expect_error(ob_numerical_orbe(x, c(0L, 1L, 2L, 0L, 1L, 2L)), "binary")
})

test_that("numerical orbe handles degenerate features", {
  y <- rep(c(0L, 1L), 50)
  # Constant feature: one bin whatever min_bins
  fit <- ob_numerical_orbe(rep(3, 100), y, min_bins = 3)
  expect_equal(length(fit$bin), 1)
  expect_equal(fit$count, 100L)

  # Two distinct values and min_bins above what is feasible
  fit2 <- ob_numerical_orbe(rep(c(1, 2), each = 50), c(rep(0:1, c(40, 10)), rep(0:1, c(15, 35))),
    min_bins = 4
  )
  expect_equal(length(fit2$bin), 2)

  # Pure bins have finite WoE and intervals
  x <- rep(1:4, each = 50)
  yp <- c(rep(0L, 50), rbinom(100, 1, 0.5), rep(1L, 50))
  fit3 <- ob_numerical_orbe(x, yp, bin_cutoff = 0)
  expect_true(all(is.finite(c(fit3$woe, fit3$woe_lower, fit3$woe_upper, fit3$iv))))
})

test_that("numerical orbe groups distinct values above max_n_prebins", {
  set.seed(507)
  x <- rnorm(5000)
  y <- rbinom(5000, 1, plogis(-1 + x))
  fit <- ob_numerical_orbe(x, y, max_n_prebins = 50)
  validate_binning_result(fit, type = "numerical")
  expect_equal(sum(fit$count), 5000)
  expect_true(strictly_increasing(fit$woe))
  # Cutpoints are observed values
  expect_true(all(fit$cutpoints %in% x))
  # The bins reproduce the counts
  expect_equal(
    as.integer(table(cut(x, c(-Inf, fit$cutpoints, Inf)))),
    as.integer(fit$count)
  )
})

# ------------------------------------------------------------------------------
# Categorical
# ------------------------------------------------------------------------------

test_that("categorical orbe matches exhaustive search over the rate order", {
  for (seed in 21:25) {
    set.seed(seed)
    lev <- letters[1:8]
    f <- sample(lev, 500, replace = TRUE, prob = c(rep(0.14, 6), 0.08, 0.08))
    y <- rbinom(500, 1, plogis(-1.5 + rnorm(8)[match(f, lev)]))
    ab <- orbe_prior(mean(y))
    o <- orbe_cat_order(f, y, ab)
    n_min <- ceiling(0.05 * 500)
    ref <- orbe_brute(o$n, o$e, ab, n_min, 6, o$ok)
    # Prior over groupings: the count is over all set partitions of the levels
    ref_score <- ref$best - orbe_log_prior(8, 6, contiguous = FALSE)

    fit <- ob_categorical_orbe(f, y, min_bins = 1, max_bins = 6, criterion = "evidence")
    ok <- is.finite(ref_score)
    expect_equal(fit$log_score_by_bins[ok], ref_score[ok], tolerance = 1e-9)
    k <- which.max(ref_score)
    expect_equal(length(fit$bin), k)
    expect_equal(sort(as.numeric(fit$count)), sort(ref$part[[k]]))
    # Groups in increasing WoE; categories within a group in the rate order
    expect_true(all(diff(fit$woe) > 0))
    members <- strsplit(fit$bin, "%;%", fixed = TRUE)
    expect_setequal(unlist(members), o$names)
    for (m in members) expect_identical(m, o$names[sort(match(m, o$names))])
  }
})

test_that("categorical orbe finds the best set partition under the evidence", {
  # Contiguous in the observed-rate order but not in the posterior-mean order
  n <- c(1, 15, 3, 15)
  e <- c(0, 2, 1, 3)
  f <- rep(c("c1", "c2", "c3", "c4"), n)
  y <- unlist(lapply(seq_along(n), function(i) rep(1:0, c(e[i], n[i] - e[i]))))
  ab <- orbe_prior(mean(y), 1)
  ref <- orbe_set_partitions(n, e, ab)
  expect_equal(unname(ref$groups), list(1L, 2:4))
  fit <- ob_categorical_orbe(f, y,
    min_bins = 1, max_bins = 4, bin_cutoff = 0,
    prior_strength = 1, criterion = "evidence", partition_prior = "uniform"
  )
  expect_equal(fit$log_score, ref$best, tolerance = 1e-10)
  expect_setequal(fit$bin, c("c1", "c2%;%c4%;%c3"))

  # Random instances: the engine attains the set-partition optimum
  for (seed in 1:15) {
    set.seed(seed)
    m <- 6
    n <- sample(c(1:12, 30), m, replace = TRUE)
    e <- rbinom(m, n, plogis(rnorm(m, -1, 1)))
    if (sum(e) == 0 || sum(e) == sum(n)) next
    f <- rep(paste0("k", seq_len(m)), n)
    y <- unlist(lapply(seq_len(m), function(i) rep(1:0, c(e[i], n[i] - e[i]))))
    for (s in c(0.5, 1, 3)) {
      for (pp in c("bins", "uniform")) {
        # The prior weight does not increase with the number of groups, so the
        # best set partition is contiguous in the observed-rate order
        pen <- if (pp == "bins") orbe_log_prior(m, m, contiguous = FALSE) else rep(0, m)
        kmax <- if (seed %% 2 == 0) m else 3
        pen[-seq_len(kmax)] <- Inf
        ref <- orbe_set_partitions(n, e, orbe_prior(mean(y), s), pen = pen)
        fit <- ob_categorical_orbe(f, y,
          min_bins = 1, max_bins = kmax, bin_cutoff = 0,
          prior_strength = s, criterion = "evidence", partition_prior = pp
        )
        expect_equal(fit$log_score, ref$best, tolerance = 1e-9, info = paste(seed, s, pp))
      }
    }
  }
})

test_that("categorical orbe puts missing values and the level \"NA\" in one trailing bin", {
  f <- c(rep("NA", 60), rep(NA, 60), rep("b", 80), rep("c", 40))
  y <- c(rep(0:1, c(57, 3)), rep(0:1, c(15, 45)), rep(0:1, c(40, 40)), rep(0:1, c(30, 10)))
  expect_warning(
    fit <- ob_categorical_orbe(f, y, min_bins = 1, bin_cutoff = 0, se_rule = 0),
    class = "obwoe_literal_na"
  )
  J <- length(fit$bin)
  expect_equal(as.integer(fit$count[J]), 120L)
  expect_equal(as.integer(fit$count_pos[J]), 48L)
  # No other bin holds a missing value.
  expect_setequal(unlist(strsplit(fit$bin[-J], "%;%", fixed = TRUE)), c("b", "c"))
  expect_na_bin(fit, is.na(f) | f %in% "NA", y)

  # Only missing values: no warning, the same trailing bin
  f2 <- c(rep("a", 60), rep(NA, 60), rep("b", 80), rep("c", 40))
  expect_no_warning(fit2 <- ob_categorical_orbe(f2, y, min_bins = 1, bin_cutoff = 0, se_rule = 0))
  J2 <- length(fit2$bin)
  expect_identical(fit2$bin[J2], "NA")
  expect_setequal(unlist(strsplit(fit2$bin[-J2], "%;%", fixed = TRUE)), c("a", "b", "c"))
  expect_identical(c(fit2$woe_lower[J2], fit2$woe_upper[J2], fit2$woe_se[J2]), rep(NA_real_, 3))
  applied <- ob_apply_woe_cat(fit2, f2)
  expect_true(all(is.finite(applied$woe)))
  expect_equal(unique(applied$woe[is.na(f2)]), fit2$woe[J2])
})

test_that("categorical orbe returns a valid fit ordered by WoE", {
  set.seed(601)
  f <- sample(LETTERS[1:10], 2000, replace = TRUE)
  y <- rbinom(2000, 1, plogis(-2 + match(f, LETTERS) / 4))
  fit <- ob_categorical_orbe(f, y)

  validate_binning_result(fit, type = "categorical")
  validate_woe_values(fit$woe)
  expect_equal(sum(fit$count), 2000)
  expect_true(strictly_increasing(fit$woe))
  expect_true(all(fit$woe_lower < fit$woe & fit$woe < fit$woe_upper))
  expect_setequal(unlist(strsplit(fit$bin, "%;%", fixed = TRUE)), LETTERS[1:10])
  expect_true(length(fit$bin) < 10)
})

test_that("categorical orbe merges rare categories by the evidence", {
  set.seed(602)
  lev <- c("a", "b", "c", "d", "rare1", "rare2", "rare3")
  f <- sample(lev, 3000, replace = TRUE, prob = c(rep(0.2475, 4), rep(0.0033, 3)))
  rate <- c(0.05, 0.15, 0.30, 0.50, 0.20, 0.20, 0.20)
  y <- rbinom(3000, 1, rate[match(f, lev)])
  fit <- ob_categorical_orbe(f, y, bin_cutoff = 0, min_bins = 1, criterion = "evidence")

  # The four frequent categories are separated; no rare one stands alone
  expect_equal(length(fit$bin), 4)
  members <- strsplit(fit$bin, "%;%", fixed = TRUE)
  expect_false(any(vapply(members, function(m) all(grepl("^rare", m)), logical(1))))
})

test_that("categorical orbe is invariant to row order and handles NA", {
  set.seed(603)
  f <- sample(c(letters[1:6], NA), 800, replace = TRUE)
  y <- rbinom(800, 1, 0.3)
  y[!is.na(f) & f %in% c("a", "b")] <- rbinom(sum(!is.na(f) & f %in% c("a", "b")), 1, 0.7)
  fit <- ob_categorical_orbe(f, y)
  idx <- sample(800)
  fit_perm <- ob_categorical_orbe(f[idx], y[idx])
  expect_identical(fit_perm$bin, fit$bin)
  expect_identical(fit_perm$woe, fit$woe)
  expect_true(any(grepl("NA", fit$bin, fixed = TRUE)))

  # Factors are accepted
  fit_fac <- ob_categorical_orbe(factor(f), y)
  expect_identical(fit_fac$bin, fit$bin)
})

test_that("categorical orbe validates its arguments and degenerate input", {
  f <- c("a", "b", "a", "b", "c", "c")
  y <- c(0L, 1L, 0L, 1L, 1L, 0L)
  expect_error(ob_categorical_orbe(f, y[-1]), "same size")
  expect_error(ob_categorical_orbe(character(0), integer(0)), "empty")
  expect_error(ob_categorical_orbe(f, y, min_bins = 0), "min_bins")
  expect_error(ob_categorical_orbe(f, y, min_bins = 3, max_bins = 2), "max_bins")
  expect_error(ob_categorical_orbe(f, y, bin_cutoff = -0.1), "bin_cutoff")
  expect_error(ob_categorical_orbe(f, y, prior_strength = -1), "prior_strength")
  expect_error(ob_categorical_orbe(f, rep(1L, 6)), "both values")
  expect_error(ob_categorical_orbe(f, c(y[-1], NA)), "missing")

  # One category: one bin
  fit <- ob_categorical_orbe(rep("only", 20), rep(0:1, 10), min_bins = 2)
  expect_equal(fit$bin, "only")
  expect_equal(fit$count, 20L)
})

# ------------------------------------------------------------------------------
# Integration with the package interface
# ------------------------------------------------------------------------------

test_that("orbe is registered for numerical and categorical features", {
  algos <- obwoe_algorithms()
  row <- algos[algos$algorithm == "orbe", ]
  expect_equal(nrow(row), 1)
  expect_true(row$numerical)
  expect_true(row$categorical)
  expect_false(row$multinomial)
})

test_that("obwoe() fits and applies orbe on mixed features", {
  set.seed(701)
  n <- 1200
  df <- data.frame(
    num = rnorm(n),
    cat = sample(c("x", "y", "z", "w"), n, replace = TRUE),
    stringsAsFactors = FALSE
  )
  df$target <- rbinom(n, 1, plogis(-1 + 0.9 * df$num + 0.8 * (df$cat == "x")))
  df$num[sample(n, 30)] <- NA

  fit <- obwoe(df, target = "target", algorithm = "orbe")
  expect_s3_class(fit, "obwoe")
  expect_false(any(vapply(fit$results, function(r) !is.null(r$error), logical(1))))
  expect_true(all(is.finite(fit$summary$total_iv)))

  scored <- obwoe_apply(df, fit)
  expect_equal(nrow(scored), n)
  expect_true(all(c("num_woe", "cat_woe") %in% names(scored)))
  expect_true(all(is.finite(scored$cat_woe)))
})

test_that("orbe works through ob_apply_woe_num and ob_apply_woe_cat", {
  set.seed(702)
  x <- rnorm(500)
  y <- rbinom(500, 1, plogis(x))
  fit <- ob_numerical_orbe(x, y)
  applied <- ob_apply_woe_num(fit, x)
  expect_equal(nrow(applied), 500)
  expect_setequal(unique(applied$woe), fit$woe)

  f <- sample(letters[1:5], 500, replace = TRUE)
  yc <- rbinom(500, 1, plogis(-1 + match(f, letters) / 2))
  fit_c <- ob_categorical_orbe(f, yc)
  applied_c <- ob_apply_woe_cat(fit_c, f)
  expect_equal(nrow(applied_c), 500)
  expect_true(all(applied_c$woe %in% fit_c$woe))
})

test_that("step_obwoe accepts orbe", {
  skip_if_not_installed("recipes")
  set.seed(703)
  df <- data.frame(x = rnorm(400), g = sample(c("a", "b", "c"), 400, replace = TRUE))
  df$y <- factor(rbinom(400, 1, plogis(df$x + (df$g == "a"))))
  rec <- recipes::recipe(y ~ ., data = df)
  rec <- step_obwoe(rec, recipes::all_predictors(), outcome = "y", algorithm = "orbe")
  prepped <- recipes::prep(rec, training = df)
  baked <- recipes::bake(prepped, new_data = df)
  expect_equal(nrow(baked), 400)
  expect_true(all(vapply(baked[c("x", "g")], is.numeric, logical(1))))
})

test_that("orbe keeps the atoms when max_bins is very large", {
  set.seed(801)
  x <- rnorm(500)
  y <- rbinom(500, 1, plogis(x))
  fit <- ob_numerical_orbe(x, y, max_bins = 1e6, bin_cutoff = 0.01)
  ref <- ob_numerical_orbe(x, y, max_bins = 100, bin_cutoff = 0.01)
  expect_identical(fit$bin, ref$bin)
  expect_equal(fit$log_score, ref$log_score)
})

test_that("orbe accepts a bin with exactly bin_cutoff of the rows", {
  # 0.07 * 100 is slightly above 7 in floating point
  x <- c(rep(1, 7), rep(2, 93))
  y <- c(rep(1L, 7), rep(0:1, c(90, 3)))
  fit <- ob_numerical_orbe(x, y, min_bins = 2, bin_cutoff = 0.07, monotonic_trend = "none")
  expect_equal(as.integer(fit$count), c(7L, 93L))
})

test_that("order_probability is accurate for many similar bins", {
  # Twelve nearly equal bins, where the quadrature error is largest
  x <- rep(1:12, each = 100)
  y2 <- unlist(lapply(1:12, function(i) rep(0:1, c(70 - i, 30 + i))))
  fit2 <- ob_numerical_orbe(x, y2,
    min_bins = 12, max_bins = 12, bin_cutoff = 0,
    monotonic_trend = "ascending"
  )
  ab <- orbe_prior(mean(y2))
  set.seed(802)
  draws <- sapply(1:12, function(i) rbeta(4e5, ab[1] + 30 + i, ab[2] + 70 - i))
  mc <- mean(apply(draws, 1, function(r) all(diff(r) > 0)))
  expect_equal(fit2$order_probability, mc, tolerance = 0.05)
})

test_that("categorical orbe warns when the separator is inside a category", {
  f <- rep(c("a%;%b", "c", "d"), each = 30)
  y <- rep(c(0L, 1L, 1L, 0L, 0L, 1L), 15)
  expect_warning(ob_categorical_orbe(f, y), "bin_separator")
})

test_that("bin_penalty subtracts a cost per additional bin", {
  d <- orbe_small(31)
  free <- ob_numerical_orbe(d$x, d$y, min_bins = 1, max_bins = 6, monotonic_trend = "none")
  pen <- ob_numerical_orbe(d$x, d$y,
    min_bins = 1, max_bins = 6, monotonic_trend = "none",
    bin_penalty = 1.5
  )
  k <- seq_along(free$log_score_by_bins)
  expect_equal(pen$log_score_by_bins, free$log_score_by_bins - 1.5 * (k - 1))
  expect_lte(length(pen$bin), length(free$bin))

  f <- sample(letters[1:8], 600, replace = TRUE)
  y <- rbinom(600, 1, plogis(-1 + match(f, letters) / 5))
  free_c <- ob_categorical_orbe(f, y, min_bins = 1)
  pen_c <- ob_categorical_orbe(f, y, min_bins = 1, bin_penalty = 2)
  kc <- seq_along(free_c$log_score_by_bins)
  expect_equal(pen_c$log_score_by_bins, free_c$log_score_by_bins - 2 * (kc - 1))

  expect_error(ob_numerical_orbe(d$x, d$y, bin_penalty = -1), "bin_penalty")
  expect_error(ob_categorical_orbe(f, y, bin_penalty = NA), "bin_penalty")
})

test_that("orbe matches exhaustive search with the predictive criterion", {
  for (seed in 41:46) {
    d <- orbe_small(seed)
    n <- as.numeric(table(d$x))
    e <- as.numeric(tapply(d$y, d$x, sum))
    ab <- orbe_prior(mean(d$y))
    n_min <- ceiling(0.05 * length(d$x))

    ref <- orbe_brute(n, e, ab, n_min, 6, function(r) TRUE, orbe_f_loo)
    fit <- ob_numerical_orbe(d$x, d$y,
      min_bins = 1, max_bins = 6, monotonic_trend = "none",
      criterion = "predictive", se_rule = 0
    )
    expect_equal(fit$criterion, "predictive")
    # The prior over partitions does not enter the predictive score
    expect_identical(fit, ob_numerical_orbe(d$x, d$y,
      min_bins = 1, max_bins = 6, monotonic_trend = "none",
      criterion = "predictive", se_rule = 0, partition_prior = "uniform"
    ))
    ok <- is.finite(ref$best)
    expect_equal(fit$log_score_by_bins[ok], ref$best[ok], tolerance = 1e-9)
    expect_equal(as.numeric(fit$count), ref$part[[which.max(ref$best)]])

    ref_a <- orbe_brute(n, e, ab, n_min, 6, strictly_increasing, orbe_f_loo)
    fit_a <- ob_numerical_orbe(d$x, d$y,
      min_bins = 1, max_bins = 6, monotonic_trend = "ascending",
      criterion = "predictive", se_rule = 0
    )
    k <- length(fit_a$bin)
    expect_equal(as.numeric(fit_a$count), ref_a$part[[k]])
    # The predictive score has no order factor: it is the additive score
    expect_equal(fit_a$log_score, ref_a$best[k], tolerance = 1e-9)
    expect_equal(k, which.max(ref_a$best))
  }

  # Categorical: same engine over the rate order
  set.seed(47)
  lev <- letters[1:7]
  f <- sample(lev, 400, replace = TRUE)
  y <- rbinom(400, 1, plogis(-1 + rnorm(7)[match(f, lev)]))
  ab <- orbe_prior(mean(y))
  o <- orbe_cat_order(f, y, ab)
  ref <- orbe_brute(o$n, o$e, ab, 20, 6, o$ok, orbe_f_loo)
  fit <- ob_categorical_orbe(f, y, min_bins = 1, max_bins = 6, criterion = "predictive", se_rule = 0)
  ok <- is.finite(ref$best)
  expect_equal(fit$log_score_by_bins[ok], ref$best[ok], tolerance = 1e-9)
  expect_equal(sort(as.numeric(fit$count)), sort(ref$part[[which.max(ref$best)]]))
})

test_that("orbe validates the criterion and the evidence is more parsimonious", {
  set.seed(48)
  x <- rnorm(3000)
  y <- rbinom(3000, 1, plogis(-2 + 0.8 * x))
  expect_error(ob_numerical_orbe(x, y, criterion = "aic"), "criterion")
  expect_error(ob_numerical_orbe(x, y, criterion = c("predictive", "evidence")), "criterion")
  expect_error(ob_numerical_orbe(x, y, bin_penalty = 1e308), "bin_penalty")
  expect_error(ob_categorical_orbe(letters[1 + (x > 0)], y, criterion = "aic"), "criterion")
  expect_error(ob_numerical_orbe(x, y, partition_prior = "flat"), "partition_prior")
  expect_error(ob_categorical_orbe(letters[1 + (x > 0)], y, partition_prior = NA), "partition_prior")
  pred <- ob_numerical_orbe(x, y, criterion = "predictive", se_rule = 0)
  evid <- ob_numerical_orbe(x, y, criterion = "evidence")
  expect_equal(evid$criterion, "evidence")
  expect_gt(length(pred$bin), length(evid$bin))
  expect_gte(length(pred$bin), 5)
})

# ------------------------------------------------------------------------------
# Selection within standard errors of the best score
# ------------------------------------------------------------------------------

# Row-wise leave-one-out log predictive probabilities of a partition given by
# the row counts of its bins: one value per event row and per non-event row.
orbe_row_scores <- function(n, e, bn, ab) {
  g <- findInterval(cumsum(n), cumsum(bn), left.open = TRUE) + 1
  gn <- as.numeric(tapply(n, g, sum))[g]
  ge <- as.numeric(tapply(e, g, sum))[g]
  den <- sum(ab) + gn - 1
  list(ev = log((ab[1] + ge - 1) / den), ne = log((ab[2] + gn - ge - 1) / den))
}

# Bin count selected by the one-standard-error rule from the exhaustive search
# `ref`: the fewest bins whose score is within se_rule standard errors of the
# best score.
orbe_se_select <- function(n, e, ab, ref, se_rule) {
  k_best <- which.max(ref$best)
  s_best <- orbe_row_scores(n, e, ref$part[[k_best]], ab)
  w <- c(e, n - e)
  for (k in seq_len(k_best - 1)) {
    if (!is.finite(ref$best[k])) next
    s_k <- orbe_row_scores(n, e, ref$part[[k]], ab)
    d <- c(s_k$ev - s_best$ev, s_k$ne - s_best$ne)
    d <- rep(d[w > 0], w[w > 0])
    se <- sqrt(length(d) * stats::var(d))
    if (ref$best[k] >= ref$best[k_best] - se_rule * se) return(k)
  }
  k_best
}

test_that("se_rule selects the coarsest grouping within the tolerance", {
  moved <- 0L
  for (seed in 61:72) {
    set.seed(seed)
    lev <- letters[1:8]
    f <- sample(lev, 600, replace = TRUE)
    y <- rbinom(600, 1, plogis(-1.2 + rnorm(8, 0, 0.5)[match(f, lev)]))
    ab <- orbe_prior(mean(y))
    o <- orbe_cat_order(f, y, ab)
    ref <- orbe_brute(o$n, o$e, ab, 30, 7, o$ok, orbe_f_loo)
    for (rule in c(0, 0.5, 1, 2)) {
      k <- orbe_se_select(o$n, o$e, ab, ref, rule)
      fit <- ob_categorical_orbe(f, y,
        min_bins = 1, max_bins = 7, criterion = "predictive", se_rule = rule
      )
      expect_equal(length(fit$bin), k)
      expect_equal(sort(as.numeric(fit$count)), sort(ref$part[[k]]))
      expect_equal(fit$log_score, ref$best[k], tolerance = 1e-9)
      expect_true(all(diff(fit$woe) > 0))
      if (rule == 1 && k < which.max(ref$best)) moved <- moved + 1L
    }
  }
  # The rule changes the selection in part of the cases
  expect_gt(moved, 0L)
})

test_that("se_rule defaults, limits and scope", {
  set.seed(81)
  lev <- letters[1:8]
  f <- sample(lev, 800, replace = TRUE)
  y <- rbinom(800, 1, plogis(-1.2 + rnorm(8, 0, 0.5)[match(f, lev)]))
  x <- match(f, lev) + 0

  # Defaults: the predictive score with se_rule = 0 and the "bins" prior for
  # both feature types
  expect_identical(
    ob_categorical_orbe(f, y),
    ob_categorical_orbe(f, y, criterion = "predictive", se_rule = 0, partition_prior = "bins")
  )
  expect_identical(
    ob_numerical_orbe(x, y),
    ob_numerical_orbe(x, y, criterion = "predictive", se_rule = 0, partition_prior = "bins")
  )
  expect_identical(
    ob_categorical_orbe(f, y, criterion = "predictive"),
    ob_categorical_orbe(f, y, criterion = "predictive", se_rule = 0)
  )
  expect_identical(
    ob_numerical_orbe(x, y, criterion = "predictive"),
    ob_numerical_orbe(x, y, criterion = "predictive", se_rule = 0)
  )
  expect_identical(ob_numerical_orbe(x, y)$criterion, "predictive")
  expect_identical(ob_categorical_orbe(f, y)$criterion, "predictive")
  expect_identical(formals(ob_numerical_orbe)$criterion, "predictive")
  expect_identical(formals(ob_numerical_orbe)$se_rule, 0)
  expect_identical(formals(ob_categorical_orbe)$criterion, "predictive")
  expect_identical(formals(ob_categorical_orbe)$se_rule, 0)

  # The number of bins does not increase with the tolerance
  k <- vapply(c(0, 0.5, 1, 2, 1e6), function(r) {
    length(ob_categorical_orbe(f, y, min_bins = 1, criterion = "predictive", se_rule = r)$bin)
  }, 0L)
  expect_false(is.unsorted(rev(k)))
  expect_equal(k[5], 1L)
  kn <- vapply(c(0, 1, 1e6), function(r) {
    fit <- ob_numerical_orbe(x, y, min_bins = 1, criterion = "predictive", se_rule = r)
    expect_true(length(fit$bin) == 1 || all(diff(fit$woe) > 0) || all(diff(fit$woe) < 0))
    length(fit$bin)
  }, 0L)
  expect_false(is.unsorted(rev(kn)))

  # min_bins bounds the rule from below
  expect_gte(length(ob_categorical_orbe(f, y,
    min_bins = 2, criterion = "predictive", se_rule = 1e6
  )$bin), 2)

  # The scores by bin count do not depend on the rule
  expect_equal(
    ob_categorical_orbe(f, y, criterion = "predictive", se_rule = 0)$log_score_by_bins,
    ob_categorical_orbe(f, y, criterion = "predictive", se_rule = 3)$log_score_by_bins
  )

  # The evidence criterion ignores the rule
  expect_identical(
    ob_categorical_orbe(f, y, criterion = "evidence", se_rule = 0),
    ob_categorical_orbe(f, y, criterion = "evidence", se_rule = 5)
  )

  expect_error(ob_categorical_orbe(f, y, se_rule = -1), "se_rule")
  expect_error(ob_categorical_orbe(f, y, se_rule = NA), "se_rule")
  expect_error(ob_numerical_orbe(x, y, se_rule = Inf), "se_rule")
})

test_that("se_rule searches both directions under monotonic_trend = \"auto\"", {
  set.seed(5)
  x <- sample(1:8, 1500, replace = TRUE)
  y <- rbinom(1500, 1, plogis(-1 - 0.12 * x))
  best <- ob_numerical_orbe(x, y,
    min_bins = 1, bin_cutoff = 0.02,
    criterion = "predictive", se_rule = 0
  )
  k_best <- length(best$bin)
  expect_gt(k_best, 2)
  expect_equal(best$monotonic_trend, "descending")

  # The rule returns fewer bins; the scores are those of the selected direction
  fit <- ob_numerical_orbe(x, y,
    min_bins = 1, bin_cutoff = 0.02,
    criterion = "predictive", se_rule = 1
  )
  k <- length(fit$bin)
  expect_lt(k, k_best)
  expect_equal(fit$log_score, fit$log_score_by_bins[k])
  expect_equal(sum(fit$count), 1500)
  if (k > 1) {
    expect_equal(fit$monotonic_trend, "descending")
    expect_true(all(diff(fit$woe) < 0))
  }
})

# ------------------------------------------------------------------------------
# Scores, intervals and IV
# ------------------------------------------------------------------------------

test_that("the order factor enters the evidence only", {
  for (seed in 91:94) {
    d <- orbe_small(seed)
    n <- as.numeric(table(d$x))
    e <- as.numeric(tapply(d$y, d$x, sum))
    ab <- orbe_prior(mean(d$y))
    n_min <- ceiling(0.05 * length(d$x))
    asc <- orbe_brute(n, e, ab, n_min, 6, strictly_increasing, orbe_f_loo)$best
    desc <- orbe_brute(n, e, ab, n_min, 6, strictly_decreasing, orbe_f_loo)$best
    fit <- ob_numerical_orbe(d$x, d$y,
      min_bins = 1, max_bins = 6,
      criterion = "predictive", se_rule = 0
    )
    k <- length(fit$bin)
    expect_equal(fit$log_score, max(asc, desc), tolerance = 1e-9)
    by_dir <- if (fit$monotonic_trend == "descending") desc else asc
    ok <- is.finite(by_dir)
    expect_equal(fit$log_score_by_bins[ok], by_dir[ok], tolerance = 1e-9)

    # Evidence: additive score plus the log Bayes factor of the order (auto)
    fe <- ob_numerical_orbe(d$x, d$y, min_bins = 1, max_bins = 6, criterion = "evidence")
    ke <- length(fe$bin)
    ref <- orbe_brute(n, e, ab, n_min, 6,
      if (fe$monotonic_trend == "descending") strictly_decreasing else strictly_increasing
    )$best
    bf <- if (ke > 1) log(fe$order_probability) + lfactorial(ke) - log(2) else 0
    expect_equal(fe$log_score, ref[ke] + bf - orbe_log_prior(length(n), 6)[ke],
      tolerance = 1e-8
    )
  }
})

test_that("a single bin reports no trend", {
  set.seed(95)
  x <- rnorm(2000)
  y <- rbinom(2000, 1, 0.2)
  for (trend in c("auto", "ascending", "peak")) {
    fit <- ob_numerical_orbe(x, y,
      min_bins = 1, criterion = "evidence", bin_penalty = 5,
      monotonic_trend = trend
    )
    expect_equal(length(fit$bin), 1)
    expect_equal(fit$monotonic_trend, "none")
    expect_equal(fit$order_probability, 1)
  }
})

test_that("credible limits bracket the WoE for a very weak prior", {
  # Pure bins with prior_strength = 0.001: Beta shapes near 0.001
  x <- rep(1:4, each = 50)
  y <- c(rep(0L, 50), rep(0:1, c(40, 10)), rep(0:1, c(15, 35)), rep(1L, 50))
  for (s in c(0.001, 0.01, 1)) {
    fit <- ob_numerical_orbe(x, y,
      min_bins = 4, max_bins = 4, bin_cutoff = 0,
      monotonic_trend = "ascending", prior_strength = s
    )
    expect_equal(length(fit$bin), 4)
    expect_true(all(is.finite(c(fit$woe, fit$woe_lower, fit$woe_upper))))
    expect_true(all(fit$woe_lower <= fit$woe & fit$woe <= fit$woe_upper), info = s)

    # Reference: log x - log(1 - x) for the quantile x of Beta(A, B), with
    # 1 - x from the upper tail of Beta(B, A); an underflowed quantile comes
    # from the expansion F(x) = x^A / (A B(A, B)) near zero
    ab <- orbe_prior(mean(y), s)
    A <- ab[1] + fit$count_pos
    B <- ab[2] + fit$count_neg
    asym <- function(p, A, B) (log(p) + log(A) + lbeta(A, B)) / A
    logit_q <- function(p) {
      x <- qbeta(p, A, B)
      r <- qbeta(p, B, A, lower.tail = FALSE)
      ifelse(x > 1e-200, log(x), asym(p, A, B)) -
        ifelse(r > 1e-200, log(r), asym(1 - p, B, A))
    }
    l0 <- qlogis(mean(y))
    expect_equal(fit$woe_lower, logit_q(0.025) - l0, tolerance = 1e-8)
    expect_equal(fit$woe_upper, logit_q(0.975) - l0, tolerance = 1e-8)
  }
})

test_that("mirror bins have symmetric WoE and limits for a tiny prior", {
  # pi0 = 0.5, so a = b = 1e-4 and the two pure bins mirror each other
  x <- rep(1:2, each = 6000)
  y <- rep(0:1, each = 6000)
  fit <- ob_numerical_orbe(x, y,
    min_bins = 2, max_bins = 2, bin_cutoff = 0,
    monotonic_trend = "none", prior_strength = 1e-4
  )
  expect_equal(fit$woe[2], -fit$woe[1], tolerance = 1e-9)
  expect_equal(fit$woe_upper[2], -fit$woe_lower[1], tolerance = 1e-9)
  expect_equal(fit$woe_lower[2], -fit$woe_upper[1], tolerance = 1e-9)
  expect_true(all(fit$woe_lower <= fit$woe & fit$woe <= fit$woe_upper))
})

test_that("total_iv_corrected is the plug-in IV minus its second-order bias", {
  plug_in <- function(e, ne) {
    add <- if (any(e == 0 | ne == 0)) 0.5 else 0
    k <- length(e)
    p <- (e + add) / (sum(e) + add * k)
    q <- (ne + add) / (sum(ne) + add * k)
    bias <- sum((1 - p) * (1 + q / p)) / (2 * sum(e)) +
      sum((1 - q) * (1 + p / q)) / (2 * sum(ne))
    max(0, sum((p - q) * log(p / q)) - bias)
  }
  set.seed(96)
  x <- rnorm(1500)
  y <- rbinom(1500, 1, plogis(-1.5 + 0.7 * x))
  fit <- ob_numerical_orbe(x, y)
  expect_equal(fit$total_iv_corrected, plug_in(fit$count_pos, fit$count_neg), tolerance = 1e-12)

  # Pure bins: normalized Jeffreys shares keep the estimate finite
  xp <- rep(1:4, each = 50)
  yp <- c(rep(0L, 50), rep(0:1, c(40, 10)), rep(0:1, c(15, 35)), rep(1L, 50))
  fp <- ob_numerical_orbe(xp, yp, min_bins = 4, bin_cutoff = 0, monotonic_trend = "ascending")
  expect_true(is.finite(fp$total_iv_corrected))
  expect_equal(fp$total_iv_corrected, plug_in(fp$count_pos, fp$count_neg), tolerance = 1e-12)

  # No relationship and fixed bins: the correction removes most of the bias
  sim <- replicate(200, {
    xx <- rep(1:5, each = 200)
    yy <- rbinom(1000, 1, 0.2)
    f <- ob_numerical_orbe(xx, yy, min_bins = 5, max_bins = 5, bin_cutoff = 0, monotonic_trend = "none")
    ne <- f$count_neg
    e <- f$count_pos
    c(raw = sum((e / sum(e) - ne / sum(ne)) * log((e / sum(e)) / (ne / sum(ne)))),
      corr = f$total_iv_corrected)
  })
  expect_lt(mean(sim["corr", ]), 0.5 * mean(sim["raw", ]))
})

# ------------------------------------------------------------------------------
# Prior over partitions
# ------------------------------------------------------------------------------

test_that("a feature unrelated to the target gives one bin under the default prior", {
  for (seed in 1:3) {
    set.seed(seed)
    x <- rnorm(3000)
    y <- rbinom(3000, 1, 0.03)
    f <- sample(sprintf("L%02d", 1:15), 3000, replace = TRUE)
    expect_equal(length(ob_numerical_orbe(x, y, min_bins = 1, criterion = "evidence")$bin), 1)
    expect_equal(length(ob_categorical_orbe(f, y,
      min_bins = 1, bin_cutoff = 0,
      criterion = "evidence"
    )$bin), 1)
    # Every partition equally likely: the same noise is split
    flat <- ob_numerical_orbe(x, y,
      min_bins = 1, monotonic_trend = "none", criterion = "evidence",
      partition_prior = "uniform"
    )
    expect_gt(length(flat$bin), 1)
  }
})

test_that("the prior over partitions subtracts log counts of partitions", {
  # Numerical: log sum_{j <= k} choose(u - 1, j - 1) with u = 12 distinct values
  set.seed(11)
  x <- sample(1:12, 2000, replace = TRUE)
  y <- rbinom(2000, 1, plogis(-1 + 0.1 * x))
  args <- list(x, y,
    min_bins = 1, max_bins = 8, monotonic_trend = "none",
    criterion = "evidence"
  )
  bins <- do.call(ob_numerical_orbe, args)
  flat <- do.call(ob_numerical_orbe, c(args, partition_prior = "uniform"))
  expect_equal(flat$log_score_by_bins - bins$log_score_by_bins, orbe_log_prior(12, 8),
    tolerance = 1e-10
  )

  # Categorical: Stirling numbers, in log space for many categories
  log_stirling_cum <- function(u, kmax) {
    lse <- function(v) {
      m <- max(v)
      if (m == -Inf) -Inf else m + log(sum(exp(v - m)))
    }
    row <- c(0, rep(-Inf, kmax))
    for (n in seq_len(u)) {
      row <- c(-Inf, vapply(seq_len(kmax), function(i) lse(c(log(i) + row[i + 1], row[i])), 0))
    }
    vapply(seq_len(kmax), function(k) lse(row[2:(k + 1)]), 0)
  }
  f <- sprintf("c%02d", sample(60, 6000, replace = TRUE))
  yc <- rbinom(6000, 1, 0.2)
  bins_c <- ob_categorical_orbe(f, yc, min_bins = 1, bin_cutoff = 0, criterion = "evidence")
  flat_c <- ob_categorical_orbe(f, yc,
    min_bins = 1, bin_cutoff = 0, criterion = "evidence",
    partition_prior = "uniform"
  )
  d <- flat_c$log_score_by_bins - bins_c$log_score_by_bins
  expect_true(all(is.finite(d)))
  expect_equal(d, log_stirling_cum(60, 10), tolerance = 1e-9)
})

test_that("the prior over partitions leaves the posterior summaries unchanged", {
  set.seed(12)
  x <- rnorm(1500)
  y <- rbinom(1500, 1, plogis(-1.5 + x))
  a <- ob_numerical_orbe(x, y, min_bins = 4, max_bins = 4, criterion = "evidence")
  b <- ob_numerical_orbe(x, y,
    min_bins = 4, max_bins = 4, criterion = "evidence",
    partition_prior = "uniform"
  )
  expect_identical(a$count, b$count)
  expect_identical(a$woe, b$woe)
  expect_identical(a$woe_lower, b$woe_lower)
  expect_identical(a$woe_upper, b$woe_upper)
  expect_true(all(a$woe_lower < a$woe & a$woe < a$woe_upper))
})

test_that("auto_unimodal weighs the four shapes by their prior masses", {
  set.seed(13)
  x <- runif(4000, -2, 2)
  y <- rbinom(4000, 1, plogis(0.5 - 1.5 * x^2))
  fit <- ob_numerical_orbe(x, y, monotonic_trend = "auto_unimodal", criterion = "evidence")
  expect_equal(fit$monotonic_trend, "peak")
  expect_true(is_peak(fit$woe))
  # Each shape has prior 1/4: the score is the best single-shape score - log 4
  single <- vapply(c("ascending", "descending", "peak", "valley"), function(sh) {
    ob_numerical_orbe(x, y, monotonic_trend = sh, criterion = "evidence")$log_score
  }, 0)
  expect_equal(fit$log_score, max(single) - log(4), tolerance = 1e-9)
  expect_equal(names(which.max(single)), "peak")
  # "auto" stays monotone
  expect_true(ob_numerical_orbe(x, y, criterion = "evidence")$monotonic_trend %in%
    c("ascending", "descending"))

  # A monotone relationship keeps a monotone shape: the peak cone has the
  # larger prior mass, 2^(k - 1) / k! against 1 / k!
  y2 <- rbinom(4000, 1, plogis(-1 + 1.2 * x))
  fit2 <- ob_numerical_orbe(x, y2, monotonic_trend = "auto_unimodal", criterion = "evidence")
  expect_equal(fit2$monotonic_trend, "ascending")
  expect_equal(fit2$count, ob_numerical_orbe(x, y2, criterion = "evidence")$count)
})

test_that("the categorical prior counts the categories above the atom cap", {
  # 200 categories pooled into at most 20 atoms: the prior is on the 200
  for (seed in 1:2) {
    set.seed(seed)
    lev <- sprintf("L%03d", 1:200)
    f <- sample(lev, 20000, replace = TRUE)
    y0 <- rbinom(20000, 1, 0.1)
    null <- ob_categorical_orbe(f, y0,
      min_bins = 1, bin_cutoff = 0, max_n_prebins = 20,
      criterion = "evidence"
    )
    expect_equal(length(null$bin), 1)

    # Two true groups of 100 categories each are recovered
    grp <- rep(0:1, 100)[match(f, lev)]
    y1 <- rbinom(20000, 1, plogis(qlogis(0.1) + 0.8 * (grp - 0.5)))
    fit <- ob_categorical_orbe(f, y1,
      min_bins = 1, bin_cutoff = 0, max_n_prebins = 20,
      criterion = "evidence"
    )
    expect_equal(length(fit$bin), 2)
    members <- strsplit(fit$bin, "%;%", fixed = TRUE)
    hi <- members[[2]]
    # Atoms pool adjacent categories, so a few may sit in the other group
    expect_gt(mean((f %in% hi) == (grp == 1)), 0.85)
  }

  # The prior weight is log M_k on the categories, not on the atoms
  set.seed(3)
  f <- sprintf("c%03d", sample(60, 6000, replace = TRUE))
  y <- rbinom(6000, 1, 0.2)
  bins <- ob_categorical_orbe(f, y,
    min_bins = 1, bin_cutoff = 0, max_n_prebins = 10,
    criterion = "evidence"
  )
  flat <- ob_categorical_orbe(f, y,
    min_bins = 1, bin_cutoff = 0, max_n_prebins = 10, criterion = "evidence",
    partition_prior = "uniform"
  )
  d <- flat$log_score_by_bins - bins$log_score_by_bins
  expect_equal(d[1:2], c(0, 59 * log(2)), tolerance = 1e-9)
})

# ------------------------------------------------------------------------------
# min_bins: the minimum bin size gives way to the number of bins
# ------------------------------------------------------------------------------

orbe_trends <- c("auto", "auto_unimodal", "ascending", "descending", "peak", "valley", "none")

# 963 and 37 rows: the rare value holds less than bin_cutoff = 0.05 of the
# rows and has the lower event rate
orbe_rare_pair <- function() {
  x <- rep(c(1, 2), c(963, 37))
  y <- c(rep(0:1, c(667, 296)), rep(0:1, c(33, 4)))
  list(x = x, y = y, f = c("A201", "A202")[x])
}

test_that("two values give two bins when one is below bin_cutoff", {
  d <- orbe_rare_pair()
  for (cr in c("predictive", "evidence")) {
    for (tr in setdiff(orbe_trends, "ascending")) {
      expect_no_warning(fit <- ob_numerical_orbe(d$x, d$y, criterion = cr, monotonic_trend = tr))
      expect_identical(fit$count, c(963L, 37L), info = paste(cr, tr))
      expect_identical(as.numeric(fit$cutpoints), 1, info = paste(cr, tr))
      expect_true(all(is.finite(c(fit$woe, fit$woe_lower, fit$woe_upper))))
      expect_gt(fit$woe[1], fit$woe[2])
    }
    fit_c <- ob_categorical_orbe(d$f, d$y, criterion = cr)
    expect_setequal(fit_c$bin, c("A201", "A202"))
    expect_identical(sort(fit_c$count), c(37L, 963L), info = cr)
  }

  # Missing values keep their own bin, never merged with the rare value
  x_na <- c(d$x, rep(NA, 20))
  f_na <- c(d$f, rep(NA, 20))
  y_na <- c(d$y, rep(0:1, 10))
  for (cr in c("predictive", "evidence")) {
    fit <- ob_numerical_orbe(x_na, y_na, criterion = cr)
    expect_identical(fit$count, c(963L, 37L, 20L), info = cr)
    expect_na_bin(fit, is.na(x_na), y_na, info = cr)
    fit_c <- ob_categorical_orbe(f_na, y_na, criterion = cr)
    expect_length(fit_c$bin, 3)
    expect_identical(sort(fit_c$count[-3]), c(37L, 963L), info = cr)
    expect_na_bin(fit_c, is.na(f_na), y_na, info = cr)
  }
})

test_that("a trend against the data gives two bins without a shape and a warning", {
  # The rates fall from the first value to the second; "ascending" admits no split
  d <- orbe_rare_pair()
  for (cr in c("predictive", "evidence")) {
    for (cut in c(0.05, 0)) {
      expect_warning(
        fit <- ob_numerical_orbe(d$x, d$y,
          criterion = cr, monotonic_trend = "ascending", bin_cutoff = cut
        ),
        "admits no split"
      )
      expect_identical(fit$count, c(963L, 37L), info = paste(cr, cut))
      expect_identical(fit$monotonic_trend, "none")
      expect_equal(fit$order_probability, 1)
      expect_length(fit$log_score_by_bins, 2)
    }
  }
  # With min_bins = 1 the shape holds and one bin is returned
  expect_no_warning(fit1 <- ob_numerical_orbe(d$x, d$y, min_bins = 1, monotonic_trend = "ascending"))
  expect_identical(fit1$count, 1000L)
})

test_that("obwoe() with orbe gives two bins to a feature with a rare level", {
  d <- orbe_rare_pair()
  df <- data.frame(worker = factor(d$f), num = d$x, target = d$y)
  fit <- suppressWarnings(obwoe(df, target = "target", algorithm = "orbe"))
  expect_identical(fit$summary$n_bins, c(2L, 2L))

  skip_if_no_german()
  gc <- german_credit()
  fit_gc <- suppressWarnings(obwoe(gc, target = "target", algorithm = "orbe"))
  s <- fit_gc$summary
  expect_identical(s$n_bins[s$feature == "foreign_worker"], 2L)
  expect_true(all(s$n_bins >= 2L))
})

test_that("min_bins lowers the minimum bin size when bin_cutoff leaves no partition", {
  # Six values of 100 rows with increasing rates: at most one bin holds 90%
  x <- rep(1:6, each = 100)
  y <- unlist(lapply(1:6, function(i) rep(0:1, c(100 - 10 * i, 10 * i))))
  for (cr in c("predictive", "evidence")) {
    for (tr in setdiff(orbe_trends, "descending")) {
      fit <- ob_numerical_orbe(x, y, bin_cutoff = 0.9, criterion = cr, monotonic_trend = tr)
      # The largest minimum size that admits two bins: 300 rows
      expect_identical(fit$count, c(300L, 300L), info = paste(cr, tr))
      expect_length(fit$log_score_by_bins, 6)
    }
    # The refit stops at min_bins bins, whatever max_bins
    fit3 <- ob_numerical_orbe(x, y, min_bins = 3, bin_cutoff = 0.9, criterion = cr)
    expect_identical(fit3$count, c(200L, 200L, 200L), info = cr)
    expect_true(all(diff(fit3$woe) > 0))
    expect_length(fit3$log_score_by_bins, 6)
    expect_true(all(is.finite(fit3$log_score_by_bins[1:3])))
    expect_true(all(is.na(fit3$log_score_by_bins[4:6])))

    f <- letters[x]
    fit_c <- ob_categorical_orbe(f, y, min_bins = 3, bin_cutoff = 0.9, criterion = cr)
    expect_identical(fit_c$count, c(200L, 200L, 200L), info = cr)
    expect_identical(fit_c$bin, c("a%;%b", "c%;%d", "e%;%f"))
  }

  # min_bins = 1: nothing is relaxed
  expect_identical(ob_numerical_orbe(x, y, min_bins = 1, bin_cutoff = 0.9)$count, 600L)
})

test_that("the shape takes precedence over min_bins above two bins", {
  # Three values whose rate rises and falls: no monotone partition into three
  x <- rep(1:3, each = 200)
  y <- c(rep(0:1, c(180, 20)), rep(0:1, c(100, 100)), rep(0:1, c(150, 50)))
  for (cr in c("predictive", "evidence")) {
    expect_no_warning(fit <- ob_numerical_orbe(x, y, min_bins = 3, criterion = cr))
    expect_length(fit$bin, 2)
    expect_true(fit$monotonic_trend %in% c("ascending", "descending"))
    expect_true(strictly_increasing(fit$woe) || strictly_decreasing(fit$woe))
    # A peak admits the three bins
    fit_u <- ob_numerical_orbe(x, y, min_bins = 3, criterion = cr, monotonic_trend = "auto_unimodal")
    expect_identical(fit_u$count, c(200L, 200L, 200L), info = cr)
    expect_identical(fit_u$monotonic_trend, "peak", info = cr)
  }
})

test_that("a dominant value above the atom cap leaves enough atoms for min_bins", {
  # 30 values of one row, then one value with 970 rows: the equal-frequency
  # grouping alone makes a single atom
  x <- c(seq_len(30), rep(100, 970))
  y <- c(rep(0L, 15), rep(0:1, c(12, 3)), rep(0:1, c(679, 291)))
  for (cr in c("predictive", "evidence")) {
    fit <- ob_numerical_orbe(x, y, max_n_prebins = 20, criterion = cr)
    expect_identical(fit$count, c(30L, 970L), info = cr)
    expect_identical(as.numeric(fit$cutpoints), 30)
    # Three atoms; the rates rise across them, so three bins under "auto"
    fit3 <- ob_numerical_orbe(x, y, min_bins = 3, max_n_prebins = 20, criterion = cr)
    expect_identical(fit3$count, c(15L, 15L, 970L), info = cr)
    expect_identical(as.numeric(fit3$cutpoints), c(15, 30))
    expect_true(strictly_increasing(fit3$woe))
    # With min_bins = 1 the single atom is kept, so the fit has one bin
    fit1 <- ob_numerical_orbe(x, y, min_bins = 1, max_n_prebins = 20, criterion = cr)
    expect_identical(fit1$count, 1000L, info = cr)
  }

  # Categorical: 30 categories of one row and no event come first in the
  # rate order, then a dominant category
  f <- c(sprintf("r%02d", 1:30), rep("big", 970))
  yc <- c(rep(0L, 30), rep(0:1, c(679, 291)))
  for (cr in c("predictive", "evidence")) {
    fit_c <- ob_categorical_orbe(f, yc, max_n_prebins = 20, criterion = cr)
    expect_identical(fit_c$bin[2], "big")
    expect_identical(fit_c$count, c(30L, 970L), info = cr)
    fit_c3 <- ob_categorical_orbe(f, yc, min_bins = 3, max_n_prebins = 20, criterion = cr)
    expect_identical(sort(fit_c3$count), c(15L, 15L, 970L), info = cr)
    expect_true("big" %in% fit_c3$bin)
  }
})

test_that("equal posterior rates give two bins without a shape", {
  # Two values with the same counts: no strict shape separates them
  x <- rep(1:2, each = 500)
  y <- rep(rep(0:1, c(450, 50)), 2)
  for (cr in c("predictive", "evidence")) {
    for (tr in orbe_trends) {
      if (tr == "none") {
        expect_no_warning(fit <- ob_numerical_orbe(x, y, criterion = cr, monotonic_trend = tr))
      } else {
        expect_warning(
          fit <- ob_numerical_orbe(x, y, criterion = cr, monotonic_trend = tr),
          "admits no split"
        )
      }
      expect_identical(fit$count, c(500L, 500L), info = paste(cr, tr))
      expect_identical(fit$monotonic_trend, "none", info = paste(cr, tr))
      expect_equal(fit$woe[1], fit$woe[2])
    }
    fit_c <- ob_categorical_orbe(c("a", "b")[x], y, criterion = cr)
    expect_identical(fit_c$count, c(500L, 500L), info = cr)
  }
})

test_that("min_bins = 1 still returns a single bin", {
  set.seed(1202)
  x <- rnorm(3000)
  y <- rbinom(3000, 1, 0.2)
  f <- sample(letters[1:6], 3000, replace = TRUE)
  expect_length(ob_numerical_orbe(x, y, min_bins = 1, criterion = "evidence")$bin, 1)
  expect_length(ob_categorical_orbe(f, y, min_bins = 1, criterion = "evidence")$bin, 1)
  expect_length(ob_categorical_orbe(f, y,
    min_bins = 1, criterion = "predictive", se_rule = 1e6
  )$bin, 1)

  # A rare value below bin_cutoff joins the other one
  d <- orbe_rare_pair()
  expect_identical(ob_numerical_orbe(d$x, d$y, min_bins = 1)$count, 1000L)
  expect_identical(ob_categorical_orbe(d$f, d$y, min_bins = 1)$count, 1000L)
})

test_that("infinite values and tiny samples meet min_bins", {
  # -Inf joins the smallest finite value; +Inf is a value of its own
  x <- c(-Inf, rep(1, 40), rep(2, 950), rep(Inf, 9))
  y <- c(1L, rep(0:1, c(30, 10)), rep(0:1, c(700, 250)), rep(0:1, c(3, 6)))
  fit <- ob_numerical_orbe(x, y)
  expect_gte(length(fit$bin), 2)
  expect_equal(sum(fit$count), 1000)
  expect_true(all(is.finite(fit$cutpoints)))
  # -Inf and one finite value form a single atom: one bin
  expect_identical(ob_numerical_orbe(c(-Inf, 1, 1, 1), c(1L, 0L, 1L, 0L))$count, 4L)

  # Three rows, two values
  fit_small <- ob_numerical_orbe(c(1, 1, 2), c(0L, 1L, 1L))
  expect_identical(fit_small$count, c(2L, 1L))
  fit_small_c <- ob_categorical_orbe(c("a", "a", "b"), c(0L, 1L, 1L))
  expect_identical(sort(fit_small_c$count), c(1L, 2L))
})
