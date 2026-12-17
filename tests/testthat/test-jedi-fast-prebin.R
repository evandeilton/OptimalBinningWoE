# Arquivo pesado: roda no CI e localmente (NOT_CRAN=true), mas não no CRAN,
# para manter o check do CRAN abaixo de 10 minutos no Windows.
skip_on_cran()

# JEDI engines against plain R references: sort-and-cut pre-binning for the
# numerical engine, full-scan merging for the categorical one.

# Cuts at equally spaced positions among the sorted distinct finite values.
ref_distinct_cuts <- function(x, n_pre) {
  u <- sort(unique(x[is.finite(x)]))
  i <- seq_len(min(n_pre, length(u)) - 1)
  u[unique(floor(i / min(n_pre, length(u)) * (length(u) - 1))) + 1]
}

ref_counts <- function(x, y, cuts) {
  b <- factor(findInterval(x, cuts, left.open = TRUE), 0:length(cuts))
  pos <- tapply(y, b, sum)
  pos[is.na(pos)] <- 0
  list(count = as.vector(table(b)), pos = as.vector(pos))
}

test_that("numerical pre-bins equal the cuts of the sorted distinct values", {
  set.seed(21)
  gens <- list(
    continuous = function(n) rnorm(n),
    skewed = function(n) exp(4 * rnorm(n)),
    wide = function(n) sample(c(-1, 1), n, TRUE) * 10^runif(n, -320, 308),
    huge = function(n) rnorm(n) * 5e307,
    close = function(n) 1 + sample.int(2000, n, TRUE) * .Machine$double.eps,
    ties = function(n) round(rnorm(n), 1),
    some_ties = function(n) round(rnorm(n), 3),
    about_256 = function(n) sample(sample(254:259, 1), n, TRUE) / 7,
    mixture = function(n) ifelse(runif(n) < 0.5, round(rnorm(n)), rnorm(n)),
    signed_zero = function(n) ifelse(runif(n) < 0.3, sample(c(-0.0, 0), n, TRUE), rnorm(n)),
    infinite = function(n) ifelse(runif(n) < 0.2, sample(c(-Inf, Inf), n, TRUE), rnorm(n)),
    sorted = function(n) sort(rnorm(n)),
    periodic = function(n) as.numeric(seq_len(n) %% 97)
  )
  # Both sides of the switch to bucketed selection, and several bucket counts.
  for (n in c(60, 511, 512, 2048, 20000)) {
    for (g in names(gens)) {
      x <- gens[[g]](n)
      y <- rbinom(n, 1L, 0.4)
      y[1:2] <- 0:1
      for (k in c(4L, 23L)) {
        # min_bins = max_bins = max_n_prebins leaves the initial bins unmerged.
        fit <- ob_numerical_jedi(x, y,
          min_bins = k, max_bins = k, max_n_prebins = k, bin_cutoff = 1e-9
        )
        cuts <- ref_distinct_cuts(x, k)
        ref <- ref_counts(x, y, cuts)
        expect_identical(fit$cutpoints, cuts, info = paste(g, n, k))
        expect_equal(fit$count, ref$count, info = paste(g, n, k))
        expect_equal(fit$count_pos, ref$pos, info = paste(g, n, k))
      }
    }
  }
})

test_that("numerical counts match findInterval() on the reported cutpoints", {
  set.seed(22)
  x <- c(rnorm(20000), rep(0, 3000), -Inf, Inf)
  y <- rbinom(length(x), 1L, plogis(pmin(pmax(x, -5), 5) - 1))
  for (pre in c(20L, 300L)) {
    fit <- ob_numerical_jedi(x, y, max_n_prebins = pre, bin_cutoff = 0.01)
    ref <- ref_counts(x, y, fit$cutpoints)
    expect_equal(fit$count, ref$count)
    expect_equal(fit$count_pos, ref$pos)
  }
})

test_that("the numerical engine reads integer, double and logical targets alike", {
  engine <- getFromNamespace("optimal_binning_numerical_jedi", "OptimalBinningWoE")
  set.seed(23)
  x <- c(rnorm(500), NA, NaN, Inf)
  y <- rbinom(503, 1L, 0.4)
  fit <- engine(y, x)
  expect_identical(sum(fit$count), 501L)
  expect_identical(engine(as.numeric(y), x), fit)
  expect_identical(engine(as.logical(y), x), fit)
  expect_error(engine(replace(y, 3, NA), x), "missing values")
  expect_error(engine(replace(as.numeric(y), 3, NA), x), "missing values")
  expect_error(engine(replace(y, 3, 2L), x), "only 0 and 1")
  expect_error(engine(replace(as.numeric(y), 3, 0.5), x), "only 0 and 1")
})

# Smoothed IV of one bin, and the total IV summed in bin order.
ref_iv <- function(pos, neg, tp, tn) {
  prior <- 0.5 * tp / (tp + tn)
  p <- (pos + prior) / (tp + 0.5)
  q <- (neg + (0.5 - prior)) / (tn + 0.5)
  (p - q) * log(p / q)
}
ref_total <- function(iv) Reduce(`+`, iv, 0)

# Merge the adjacent pair with the smallest loss of total IV, first pair on ties.
ref_greedy <- function(pos, neg, lab, max_bins) {
  tp <- sum(pos)
  tn <- sum(neg)
  while (length(pos) > max_bins) {
    k <- length(pos)
    iv <- ref_iv(pos, neg, tp, tn)
    loss <- vapply(seq_len(k - 1), function(i) {
      joined <- ref_iv(pos[i] + pos[i + 1], neg[i] + neg[i + 1], tp, tn)
      ref_total(iv) - ref_total(c(iv[seq_len(i - 1)], joined, iv[seq_len(k) > i + 1]))
    }, 0)
    i <- which.min(loss)
    pos[i] <- pos[i] + pos[i + 1]
    neg[i] <- neg[i] + neg[i + 1]
    lab[i] <- paste(lab[i], lab[i + 1], sep = "%;%")
    pos <- pos[-(i + 1)]
    neg <- neg[-(i + 1)]
    lab <- lab[-(i + 1)]
  }
  list(pos = pos, neg = neg, lab = lab)
}

test_that("categorical merges equal a full rescan of adjacent pairs", {
  set.seed(24)
  # rows per level: many levels with the same counts give tied losses.
  cases <- list(c(4, 50), c(30, 40), c(120, 30), c(80, 4), c(60, 2))
  for (case in cases) {
    k <- case[1]
    n <- case[2]
    f <- rep(sprintf("c%03d", sample(k)), each = n)
    y <- rbinom(k * n, 1L, rep(plogis(rnorm(k)), each = n))
    pos <- tapply(y, f, sum)
    neg <- tapply(1 - y, f, sum)
    tp <- sum(pos)
    tn <- sum(neg)
    prior <- 0.5 * tp / (tp + tn)
    woe <- log(((pos + prior) / (tp + 0.5)) / ((neg + (0.5 - prior)) / (tn + 0.5)))
    o <- order(woe, pos + neg, names(pos), method = "radix")
    ref <- ref_greedy(as.vector(pos[o]), as.vector(neg[o]), names(pos)[o], 4)
    fit <- ob_categorical_jedi(f, y, max_bins = 4, bin_cutoff = 1e-9, max_n_prebins = 25)
    expect_equal(fit$count_pos, ref$pos, info = paste(case, collapse = " "))
    expect_equal(fit$count_neg, ref$neg, info = paste(case, collapse = " "))
    expect_identical(fit$bin, ref$lab, info = paste(case, collapse = " "))
  }
})

test_that("categories are ordered by bytes, whatever their common prefix", {
  # Equal rates and counts: the order of the names decides the order in the bin.
  lv <- c("pre", "pre_", "pre_a", "pre_aaaaaaaab", "pre_aaaaaaaaa", "pre_Z", "pre_é", "pre_1")
  f <- rep(lv, each = 10)
  y <- rep(0:1, 40)
  fit <- ob_categorical_jedi(f, y, min_bins = 1, max_bins = 1, bin_cutoff = 1e-9)
  expect_identical(enc2utf8(strsplit(fit$bin, "%;%", fixed = TRUE)[[1]]), sort(lv, method = "radix"))
})

test_that("levels with the same bytes are one category", {
  engine <- getFromNamespace("optimal_binning_categorical_jedi", "OptimalBinningWoE")
  set.seed(25)
  f <- sample(c("a", "b", "NA", NA), 400, TRUE)
  u <- "é"
  b <- u
  Encoding(b) <- "bytes"
  f[1:50] <- u
  f[51:100] <- b
  y <- rbinom(400, 1L, 0.4)
  expect_warning(
    fit <- engine(y, f, min_bins = 4, max_bins = 10, bin_cutoff = 1e-9),
    paste(sum(is.na(f)), "missing values")
  )
  expect_length(fit$bin, 4L)
  expect_identical(sum(fit$count), 400L)
  expect_identical(fit$count[fit$bin == "NA"], sum(is.na(f) | f %in% "NA"))
})

test_that("the categorical engine keeps its input checks", {
  engine <- getFromNamespace("optimal_binning_categorical_jedi", "OptimalBinningWoE")
  f <- rep(c("a", "b", "c"), 10)
  y <- rep(0:1, 15)
  expect_error(engine(replace(y, 7, NA), f), "position 7")
  expect_error(engine(replace(y, 7, 2L), f), "must be binary")
  expect_error(engine(replace(y, 7, -1L), f), "must be binary")
  expect_error(engine(rep(1L, 30), f), "both 0 and 1")
  expect_error(engine(y, replace(f, 4, "")), "empty strings")
  expect_error(engine(y, f, min_bins = 0), "at least 1")
})

test_that("high-cardinality features keep every row", {
  set.seed(26)
  f <- as.character(sample(60000, 90000, TRUE))
  y <- rbinom(90000, 1L, 0.3)
  fit <- ob_categorical_jedi(f, y)
  expect_identical(sum(fit$count), 90000L)
  expect_lte(length(fit$bin), 5L)
})
