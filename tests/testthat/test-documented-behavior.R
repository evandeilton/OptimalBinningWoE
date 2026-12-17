# Behaviors stated in the help pages of the engines. A deliberate change to one
# of them changes its help page too.

test_that("lpdb: polynomial_degree is validated but does not change the fit", {
  set.seed(20261012)
  x <- c(rnorm(300, -2), rnorm(400, 0), rnorm(300, 2))
  y <- rbinom(1000, 1, plogis(x))
  a <- ob_numerical_lpdb(x, y, polynomial_degree = 1)
  b <- ob_numerical_lpdb(x, y, polynomial_degree = 10)
  expect_identical(a$cutpoints, b$cutpoints)
  expect_identical(a$woe, b$woe)
  expect_error(ob_numerical_lpdb(x, y, polynomial_degree = 11), "polynomial_degree")
})

test_that("ir: max_n_prebins above max_bins changes nothing", {
  set.seed(20261013)
  x <- rnorm(5000)
  y <- rbinom(5000, 1, plogis(0.8 * x))
  base <- ob_numerical_ir(x, y, min_bins = 2, max_bins = 5, max_n_prebins = 5)
  for (p in c(20, 100)) {
    r <- ob_numerical_ir(x, y, min_bins = 2, max_bins = 5, max_n_prebins = p)
    expect_identical(r$cutpoints, base$cutpoints, info = paste("max_n_prebins", p))
  }
  # a larger max_bins gives the isotonic fit more pre-bins to pool
  wide <- ob_numerical_ir(x, y, min_bins = 2, max_bins = 12, max_n_prebins = 20)
  expect_gt(length(wide$woe), length(base$woe))
})

test_that("ldb: min_bins takes precedence over bin_cutoff", {
  # A smooth unimodal sample has no interior density minima, so the cuts come
  # from the sparse tails and min_bins keeps the tiny bins alive.
  set.seed(20260930)
  n <- 1e5
  x <- rnorm(n)
  y <- rbinom(n, 1, plogis(-2 + 0.8 * x))
  r <- ob_numerical_ldb(x, y, min_bins = 3, max_bins = 5, bin_cutoff = 0.05)
  expect_length(r$count, 3L)
  expect_true(any(r$count < 0.05 * n))
  expect_equal(sum(r$count), n)

  # with min_bins = 2 the same cutoff is applied as far as the floor allows
  r2 <- ob_numerical_ldb(x, y, min_bins = 2, max_bins = 5, bin_cutoff = 0.05)
  expect_length(r2$count, 2L)
})

test_that("jedi: a bin without events has WoE ln(1e-10 / q), not clamped", {
  set.seed(11)
  n <- 20000
  x <- rnorm(n)
  y <- ifelse(x < -1.2, 0L, rbinom(n, 1, plogis(-1 + 0.9 * x)))
  r <- ob_numerical_jedi(x, y, min_bins = 2, max_bins = 5, bin_cutoff = 0.02)
  empty <- which(r$count_pos == 0)
  expect_gte(length(empty), 1L)
  q <- r$count_neg[empty] / sum(r$count_neg)
  expect_equal(r$woe[empty], log(1e-10 / q))
  expect_true(all(r$woe[empty] < -20))
})

test_that("categorical cm: the Chi2 variant is one pass at level 0.5", {
  set.seed(6)
  lv <- paste0("L", 1:12)
  f <- sample(lv, 2000, TRUE)
  y <- rbinom(2000, 1, seq(0.1, 0.4, length.out = 12)[match(f, lv)])
  fit <- function(...) {
    ob_categorical_cm(f, y, min_bins = 2, max_bins = 8, ...)
  }
  chi2 <- fit(use_chi2_algorithm = TRUE)
  # chi_merge_threshold and bin_cutoff are ignored
  expect_identical(
    fit(use_chi2_algorithm = TRUE, chi_merge_threshold = 0.001, bin_cutoff = 0.2)$bin,
    chi2$bin
  )
  # same bins as ChiMerge at 0.5 when no level is rare
  expect_identical(fit(chi_merge_threshold = 0.5, bin_cutoff = 0.001)$bin, chi2$bin)
})
