# ORBE engines against plain R references: atoms from fully sorted data, a
# state-by-state dynamic program, and the order probability by quadrature.

# One past the last distinct value of each atom: runs of about sum(n) / cap
# rows, the largest one split where it is best balanced until `min_atoms`
ref_group_atoms <- function(n, cap, min_atoms) {
  pre <- c(0, cumsum(n))
  u <- length(n)
  if (u <= cap) {
    return(seq_len(u))
  }
  step <- pre[u + 1] / cap
  goal <- step
  ends <- integer(0)
  for (i in seq_len(u)) {
    if (pre[i + 1] >= goal - 1e-9 || i == u) {
      ends <- c(ends, i)
      while (goal <= pre[i + 1] + 1e-9) goal <- goal + step
    }
  }
  while (length(ends) < min(min_atoms, u)) {
    from <- c(0, ends[-length(ends)])
    rows <- ifelse(ends - from >= 2, pre[ends + 1] - pre[from + 1], -1)
    t <- which.max(rows)
    cut <- (from[t] + 1):(ends[t] - 1)
    gap <- abs(2 * pre[cut + 1] - pre[from[t] + 1] - pre[ends[t] + 1])
    ends <- sort(c(ends, cut[which.min(gap)]))
  }
  ends
}

# Counts per atom from a table of the distinct values; -Inf joins the next one
ref_atoms <- function(x, y, cap, min_atoms) {
  v <- sort(unique(x))
  id <- match(x, v)
  n <- tabulate(id, length(v))
  e <- tabulate(id[y == 1], length(v))
  if (v[1] == -Inf) {
    n[2] <- n[2] + n[1]
    e[2] <- e[2] + e[1]
    v <- v[-1]
    n <- n[-1]
    e <- e[-1]
  }
  ends <- ref_group_atoms(n, cap, min_atoms)
  list(
    upper = v[ends], count = diff(c(0, cumsum(n)[ends])),
    pos = diff(c(0, cumsum(e)[ends]))
  )
}

test_that("numerical orbe atoms equal those of fully sorted data", {
  set.seed(21)
  cap <- 12L
  gens <- list(
    continuous = function(n) rnorm(n),
    skewed = function(n) rexp(n)^4,
    sorted = function(n) as.numeric(seq_len(n)),
    decreasing = function(n) -as.numeric(seq_len(n)),
    ties = function(n) round(rnorm(n), 1),
    dominant = function(n) ifelse(runif(n) < 0.9, 3, runif(n, 0, 5)),
    few_and_rare = function(n) ifelse(runif(n) < 0.99, sample(0:8, n, TRUE), rnorm(n)),
    signed_zero = function(n) ifelse(runif(n) < 0.3, sample(c(-0, 0), n, TRUE), rnorm(n)),
    infinite = function(n) sample(c(-Inf, Inf, rnorm(50)), n, TRUE)
  )
  for (g in names(gens)) {
    for (n in c(300, 2047, 2048, 6000)) {
      x <- gens[[g]](n)
      y <- rbinom(n, 1, 0.3)
      ref <- ref_atoms(x, y, cap, cap)
      # As many bins as atoms: every atom is a bin
      fit <- ob_numerical_orbe(x, y,
        min_bins = cap, max_bins = cap, max_n_prebins = cap,
        bin_cutoff = 0, monotonic_trend = "none"
      )
      expect_identical(as.numeric(fit$count), as.numeric(ref$count), info = paste(g, n))
      expect_identical(as.numeric(fit$count_pos), as.numeric(ref$pos), info = paste(g, n))
      expect_identical(fit$cutpoints, ref$upper[-length(ref$upper)], info = paste(g, n))
    }
  }
})

# Best score by bin count under a shape, state by state
ref_dp <- function(n, e, ab, n_min, kmax, shape, f) {
  u <- length(n)
  cn <- c(0, cumsum(n))
  ce <- c(0, cumsum(e))
  bn <- outer(cn, cn, function(i, j) j - i)
  be <- outer(ce, ce, function(i, j) j - i)
  use <- bn >= n_min & bn > 0
  s <- matrix(-Inf, u + 1, u + 1)
  s[use] <- f(bn[use], be[use], ab)
  r <- matrix(0, u + 1, u + 1)
  r[use] <- digamma(ab[1] + be[use]) - digamma(ab[2] + bn[use] - be[use])
  if (shape %in% c("descending", "valley")) r <- -r
  two <- shape %in% c("peak", "valley")
  up <- down <- matrix(-Inf, u + 1, u + 1)
  up[1, ] <- s[1, ]
  best <- up[1, u + 1]
  for (k in seq_len(kmax)[-1]) {
    up2 <- down2 <- matrix(-Inf, u + 1, u + 1)
    for (i in 2:u) {
      for (j in (i + 1):(u + 1)) {
        h <- seq_len(i - 1)
        rise <- if (shape == "none") rep(TRUE, i - 1) else r[h, i] < r[i, j]
        up2[i, j] <- s[i, j] + max(-Inf, up[h, i][rise])
        if (two) {
          fall <- r[h, i] > r[i, j]
          down2[i, j] <- s[i, j] + max(-Inf, up[h, i][fall], down[h, i][fall])
        }
      }
    }
    up <- up2
    down <- down2
    best[k] <- max(up[, u + 1], down[, u + 1])
  }
  ifelse(best == -Inf, NA, best)
}

test_that("numerical orbe scores equal a state-by-state dynamic program", {
  loo <- function(n, e, ab) {
    den <- sum(ab) + n - 1
    term <- function(m, a) ifelse(m > 0, m * log((a + pmax(m, 1) - 1) / den), 0)
    term(e, ab[1]) + term(n - e, ab[2])
  }
  set.seed(22)
  for (shape in c("none", "ascending", "descending", "peak", "valley")) {
    for (n in c(60, 900)) {
      x <- sample.int(24, n, TRUE)
      y <- rbinom(n, 1, plogis(sin(x / 4)))
      tab <- tabulate(x, 24)
      pos <- tabulate(x[y == 1], 24)[tab > 0]
      tab <- tab[tab > 0]
      strength <- sample(c(0.5, 1, 4), 1)
      ab <- strength * c(mean(y), 1 - mean(y)) / min(mean(y), 1 - mean(y))
      fit <- ob_numerical_orbe(x, y,
        min_bins = 1, max_bins = 7, bin_cutoff = 0.05,
        monotonic_trend = shape, prior_strength = strength
      )
      ref <- ref_dp(tab, pos, ab, ceiling(0.05 * n - 1e-9), 7, shape, loo)
      expect_equal(fit$log_score_by_bins, ref, tolerance = 1e-12, info = paste(shape, n))
      expect_equal(fit$log_score, max(ref, na.rm = TRUE), tolerance = 1e-12)
      # The reported bins attain the score
      expect_equal(sum(loo(fit$count, fit$count_pos, ab)), fit$log_score, tolerance = 1e-12)
    }
  }
})

test_that("order_probability equals the quadrature over posterior quantiles", {
  set.seed(23)
  ref <- function(A, B) {
    k <- length(A)
    m <- max(64, 16 * k)
    p <- (seq_len(m) - 0.5) / m
    grid <- sort(unique(c(0, 1, unlist(Map(function(a, b) qbeta(p, a, b), A, B)))))
    g <- rep(1, length(grid))
    for (i in seq_len(k)) {
      cdf <- pbeta(grid, A[i], B[i])
      g <- c(0, cumsum(0.5 * (g[-1] + g[-length(g)]) * diff(cdf)))
    }
    g[length(g)]
  }
  for (n in c(80, 2000, 50000)) {
    x <- rnorm(n)
    y <- rbinom(n, 1, plogis(-1 + 0.5 * x))
    for (crit in c("predictive", "evidence")) {
      fit <- ob_numerical_orbe(x, y, criterion = crit, monotonic_trend = "ascending")
      ab <- c(mean(y), 1 - mean(y)) / min(mean(y), 1 - mean(y))
      expect_gt(length(fit$woe), 1)
      expect_equal(fit$order_probability,
        ref(ab[1] + fit$count_pos, ab[2] + fit$count_neg),
        tolerance = 1e-11
      )
    }
  }
})

test_that("the evidence reports the order factor for every bin count", {
  set.seed(24)
  x <- sample.int(15, 1200, TRUE)
  y <- rbinom(1200, 1, plogis(-1 + 0.1 * x))
  one <- lapply(c("ascending", "descending", "peak", "valley"), function(s) {
    ob_numerical_orbe(x, y, min_bins = 1, criterion = "evidence", monotonic_trend = s)
  })
  # Each of m candidate shapes has prior 1 / m
  compare <- function(trend, m, s) {
    fit <- ob_numerical_orbe(x, y, min_bins = 1, criterion = "evidence", monotonic_trend = trend)
    k <- length(fit$log_score_by_bins)
    expect_identical(fit$monotonic_trend, one[[s]]$monotonic_trend)
    expect_equal(fit$log_score_by_bins,
      one[[s]]$log_score_by_bins - log(m) * (seq_len(k) > 1),
      tolerance = 1e-12
    )
  }
  compare("auto", 2, 1)
  top <- vapply(one, function(f) max(-Inf, f$log_score_by_bins[-1], na.rm = TRUE), 0)
  compare("auto_unimodal", 4, which.max(top))
})

test_that("categorical orbe counts equal strings in different encodings together", {
  utf8 <- c("área", "bé", "c", "d")
  set.seed(25)
  id <- sample.int(4, 800, TRUE)
  y <- rbinom(800, 1, c(0.1, 0.3, 0.5, 0.7)[id])
  f <- utf8[id]
  fit <- ob_categorical_orbe(f, y, bin_cutoff = 0, min_bins = 4, max_bins = 4)
  # The same bytes, marked as UTF-8 in some rows and as bytes in the others
  g <- f
  odd <- seq(1, 800, by = 2)
  h <- g[odd]
  Encoding(h) <- "bytes"
  g[odd] <- h
  raw <- function(z) lapply(z, charToRaw)
  mixed <- .Call("_OptimalBinningWoE_optimal_binning_categorical_orbe",
    y, g, 4L, 4L, 0, 200L, "%;%", 1, 0.95, 0, "predictive", 0, "bins",
    PACKAGE = "OptimalBinningWoE"
  )
  expect_identical(mixed$count, fit$count)
  expect_identical(mixed$count_pos, fit$count_pos)
  expect_identical(raw(mixed$bin), raw(fit$bin))
})

test_that("categorical orbe orders tied categories by count, then by name", {
  # Two rates; inside a group the labels list the categories in that order
  n <- c(zz = 20, z = 20, a_long_name_2 = 20, a_long_name_1 = 20, big = 40)
  f <- rep(names(n), n)
  y <- unlist(lapply(n, function(m) rep(0:1, each = m / 2)), use.names = FALSE)
  f <- c(f, rep("low", 100))
  y <- c(y, rep(c(0L, 1L), c(95, 5)))
  fit <- ob_categorical_orbe(f, y, bin_cutoff = 0, min_bins = 2, max_bins = 2)
  expect_identical(
    as.character(fit$bin), c("low", "a_long_name_1%;%a_long_name_2%;%z%;%zz%;%big")
  )
})
