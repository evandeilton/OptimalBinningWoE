# Arquivo pesado: roda no CI e localmente (NOT_CRAN=true), mas não no CRAN,
# para manter o check do CRAN abaixo de 10 minutos no Windows.
skip_on_cran()

# Bins of ob_categorical_cm() come in ascending order of their own WoE.

test_that("a bin of merged levels is placed by its pooled WoE", {
  # Levels "a" to "d" have events only. "a", "b" and "c" are merged into a bin of
  # 9 events, whose smoothed WoE passes the one of "d" (4 events).
  f <- rep(c("z", "a", "b", "c", "d"), c(14, 2, 3, 4, 4))
  y <- rep(c(0L, 1L), c(14, 13))
  fit <- suppressWarnings(ob_categorical_cm(f, y, max_bins = 4, bin_cutoff = 0.1))
  expect_identical(fit$bin, c("z", "d", "a%;%b%;%c"))
  expect_identical(fit$count_pos, c(0L, 4L, 9L))
  expect_false(is.unsorted(fit$woe))
  expect_identical(as.integer(fit$id), 1:3)
})

test_that("bins are in ascending WoE on sparse and pure levels", {
  set.seed(21)
  for (r in 1:200) {
    n <- sample(c(30, 200, 1000), 1)
    k <- sample(4:25, 1)
    i <- sample(k, n, TRUE)
    y <- if (r %% 2 == 0) as.integer(i %% 2) else rbinom(n, 1L, runif(k)[i])
    if (length(unique(y)) < 2 || length(unique(i)) < 2) next
    for (chi2 in c(FALSE, TRUE)) {
      fit <- suppressWarnings(ob_categorical_cm(paste0("c", i), y,
        max_bins = sample(3:8, 1), bin_cutoff = 0.1, use_chi2_algorithm = chi2
      ))
      expect_false(is.unsorted(fit$woe), info = paste("run", r))
      expect_identical(sum(fit$count), as.integer(n))
    }
  }
})
