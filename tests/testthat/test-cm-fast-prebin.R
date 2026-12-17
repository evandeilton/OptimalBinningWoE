# Arquivo pesado: roda no CI e localmente (NOT_CRAN=true), mas não no CRAN,
# para manter o check do CRAN abaixo de 10 minutos no Windows.
skip_on_cran()

# ChiMerge engines against plain R references: sort-and-cut pre-binning for the
# numerical engine, full-scan merging for the categorical one.

# Equal-frequency blocks from fully sorted data, never splitting a run of ties.
ref_equal_frequency <- function(x, y, n_bins) {
  o <- order(x)
  x <- x[o]
  y <- y[o]
  n <- length(x)
  size <- max(1, n %/% n_bins)
  cuts <- count <- pos <- numeric(0)
  start <- 0
  while (start < n) {
    end <- min(start + size, n)
    while (end < n && (x[end + 1] == x[end] || x[end] == -Inf)) end <- end + 1
    i <- (start + 1):end
    cuts <- c(cuts, x[end])
    count <- c(count, length(i))
    pos <- c(pos, sum(y[i]))
    start <- end
  }
  list(cuts = cuts[-length(cuts)], count = count, pos = pos)
}

# Yates chi-square of one 2x2 table, clamped at zero.
ref_chi <- function(p1, n1, p2, n2) {
  o <- matrix(c(p1, p2, n1, n2), 2)
  if (any(colSums(o) == 0)) {
    return(0)
  }
  e <- outer(rowSums(o), colSums(o)) / sum(o)
  sum(pmax(abs(o - e) - 0.5, 0)^2 / e)
}

test_that("numerical pre-bins equal the cuts of fully sorted data", {
  set.seed(11)
  # min_bins = max_bins = max_n_prebins leaves the initial bins unmerged.
  k <- 12L
  gens <- list(
    continuous = function(n) rnorm(n),
    skewed = function(n) exp(4 * rnorm(n)),
    ties = function(n) round(rnorm(n), 1),
    some_ties = function(n) round(rnorm(n), 3),
    mixture = function(n) ifelse(runif(n) < 0.5, round(rnorm(n)), rnorm(n)),
    infinite = function(n) ifelse(runif(n) < 0.2, sample(c(-Inf, Inf), n, TRUE), rnorm(n)),
    sorted = function(n) sort(rnorm(n)),
    periodic = function(n) as.numeric(seq_len(n) %% 97)
  )
  # Multiples of k, on both sides of the switch to bucketed selection (2048).
  for (n in c(504, 2040, 2052, 30000)) {
    for (g in names(gens)) {
      x <- gens[[g]](n)
      y <- rbinom(n, 1L, 0.4)
      ref <- ref_equal_frequency(x, y, k)
      fit <- suppressWarnings(ob_numerical_cm(x, y,
        min_bins = k, max_bins = k, max_n_prebins = k, bin_cutoff = 1e-9
      ))
      expect_lte(length(ref$count), k)
      expect_identical(fit$cutpoints, ref$cuts, info = paste(g, n))
      expect_equal(fit$count, ref$count, info = paste(g, n))
      expect_equal(fit$count_pos, ref$pos, info = paste(g, n))
    }
  }
})

test_that("numerical counts match findInterval() on the reported cutpoints", {
  set.seed(12)
  x <- c(rnorm(20000), rep(0, 3000), -Inf, Inf)
  y <- rbinom(length(x), 1L, plogis(pmin(pmax(x, -5), 5) - 1))
  for (m in c("equal_frequency", "equal_width")) {
    for (chi2 in c(FALSE, TRUE)) {
      fit <- ob_numerical_cm(x, y, init_method = m, use_chi2_algorithm = chi2, max_n_prebins = 80)
      b <- factor(findInterval(x, fit$cutpoints, left.open = TRUE), seq_along(fit$count) - 1)
      expect_equal(fit$count, as.vector(table(b)))
      expect_equal(fit$count_pos, as.vector(tapply(y, b, sum)))
    }
  }
})

test_that("categorical merges equal a full rescan of adjacent pairs", {
  set.seed(13)
  for (k in c(4, 30, 400)) {
    n <- 40 * k
    f <- sprintf("c%03d", sample(k, n, TRUE))
    y <- rbinom(n, 1L, plogis(rnorm(k)[as.integer(substring(f, 2))]))
    # use_chi2_algorithm skips the rare-level step and merges at level 0.5.
    fit <- ob_categorical_cm(f, y, max_bins = 6, use_chi2_algorithm = TRUE)

    pos <- tapply(y, f, sum)
    neg <- tapply(1 - y, f, sum)
    woe <- log(((pos + 0.5) / (sum(pos) + 1)) / ((neg + 0.5) / (sum(neg) + 1)))
    o <- order(woe, pos + neg, names(pos))
    lab <- names(pos)[o]
    pos <- as.vector(pos[o])
    neg <- as.vector(neg[o])
    repeat {
      chi <- vapply(seq_len(length(pos) - 1), function(i) {
        ref_chi(pos[i], neg[i], pos[i + 1], neg[i + 1])
      }, 0)
      i <- which.min(chi)
      if (length(pos) <= 3 || (length(pos) <= 6 && chi[i] > qchisq(0.5, 1))) break
      pos[i] <- pos[i] + pos[i + 1]
      neg[i] <- neg[i] + neg[i + 1]
      lab[i] <- paste(lab[i], lab[i + 1], sep = "%;%")
      pos <- pos[-(i + 1)]
      neg <- neg[-(i + 1)]
      lab <- lab[-(i + 1)]
    }
    expect_equal(fit$count_pos, pos, info = paste("k =", k))
    expect_equal(fit$count_neg, neg, info = paste("k =", k))
    expect_identical(fit$bin, lab, info = paste("k =", k))
  }
})

test_that("levels with the same bytes are one category", {
  engine <- getFromNamespace("optimal_binning_categorical_cm", "OptimalBinningWoE")
  set.seed(14)
  f <- sample(c("a", "b", "NA", NA), 400, TRUE)
  u <- "é"
  b <- u
  Encoding(b) <- "bytes"
  f[1:50] <- u
  f[51:100] <- b
  y <- rbinom(400, 1L, 0.4)
  fit <- engine(y, f)
  expect_identical(fit$metadata$unique_categories, 4L)
  expect_identical(sum(fit$count), 400L)
})

test_that("high-cardinality features keep every row", {
  set.seed(15)
  f <- as.character(sample(60000, 90000, TRUE))
  y <- rbinom(90000, 1L, 0.3)
  fit <- ob_categorical_cm(f, y, bin_cutoff = 1e-6)
  expect_identical(sum(fit$count), 90000L)
  expect_lte(length(fit$bin), 5L)
})
