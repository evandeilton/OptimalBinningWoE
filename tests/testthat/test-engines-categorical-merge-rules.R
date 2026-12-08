# Merge rules of the categorical engines mob, dmiv, sab, sblp, gmb, mba and
# sketch: bin_cutoff on rare categories, event-rate order, minimum evidence
# and exact search. Each test uses a minimal scenario with its expected result.

# Build a feature/target pair from per-category (count, events) pairs.
catmerge_make <- function(spec) {
  x <- unlist(lapply(names(spec), function(k) rep(k, spec[[k]][1])))
  y <- unlist(lapply(names(spec), function(k) {
    c(rep(1, spec[[k]][2]), rep(0, spec[[k]][1] - spec[[k]][2]))
  }))
  list(x = x, y = y)
}
catmerge_cats <- function(label) strsplit(label, "%;%", fixed = TRUE)[[1]]

# ---- ob_categorical_mob: bin_cutoff when ncat <= max_bins ----------------------
test_that("ob_categorical_mob merges a rare category of a low-cardinality feature", {
  # 4 categories and max_bins = 5: R (10 rows of 10 000, 0.1%) is below
  # bin_cutoff and is merged even though every category could be its own bin.
  d <- catmerge_make(list(A = c(4000, 400), B = c(3000, 600), C = c(2990, 900), R = c(10, 5)))
  r <- ob_categorical_mob(d$x, d$y, min_bins = 3, max_bins = 5, bin_cutoff = 0.05)
  expect_false("R" %in% r$bin)
  expect_equal(length(r$bin), 3L)
  expect_true(all(r$count / sum(r$count) >= 0.05))
  expect_equal(sum(r$count), 10000)
  # R (rate 0.5) joins the category with the closest event rate, C (0.30).
  expect_true(any(vapply(r$bin, function(b) setequal(catmerge_cats(b), c("C", "R")), TRUE)))
  # min_bins still wins: with min_bins = 4 nothing can be merged.
  r4 <- ob_categorical_mob(d$x, d$y, min_bins = 4, max_bins = 5, bin_cutoff = 0.05)
  expect_equal(length(r4$bin), 4L)
})

# ---- ob_categorical_dmiv: bin_cutoff and pre-binning ---------------------------
test_that("ob_categorical_dmiv applies bin_cutoff to rare categories", {
  # r1 and r2 hold 0.5% of the rows each, below bin_cutoff.
  d <- catmerge_make(list(A = c(3000, 300), B = c(3000, 600), C = c(2000, 600),
                    D = c(1900, 800), r1 = c(50, 5), r2 = c(50, 40)))
  r <- ob_categorical_dmiv(d$x, d$y, min_bins = 2, max_bins = 6, bin_cutoff = 0.05)
  expect_false(any(r$bin %in% c("r1", "r2")))
  expect_true(all(r$count >= 0.05 * 10000))
  expect_equal(sum(r$count), 10000)
  # Each rare category joins its event-rate neighbor: r1 (0.10) with A
  # (0.10), r2 (0.80) with D (0.42), the highest-rate frequent category.
  expect_true(any(vapply(r$bin, function(b) setequal(catmerge_cats(b), c("A", "r1")), TRUE)))
  expect_true(any(vapply(r$bin, function(b) setequal(catmerge_cats(b), c("D", "r2")), TRUE)))
  # With a tiny cutoff both rare levels stay apart.
  r0 <- ob_categorical_dmiv(d$x, d$y, min_bins = 2, max_bins = 6, bin_cutoff = 0.001)
  expect_true(all(c("r1", "r2") %in% r0$bin))
})

test_that("ob_categorical_dmiv bounds the bins entering the merge phase", {
  # 300 levels of 20 rows each (0.33% < bin_cutoff): pooled in rate order to
  # at most max_n_prebins bins before the divergence merges.
  set.seed(11)
  lv <- sprintf("L%03d", 1:300)
  x <- rep(lv, each = 20)
  y <- rbinom(6000, 1, rep(seq(0.05, 0.7, length.out = 300), each = 20))
  r <- ob_categorical_dmiv(x, y, min_bins = 3, max_bins = 5, max_n_prebins = 10)
  expect_lte(length(r$bin), 5L)
  expect_equal(sum(r$count), 6000)
  expect_lte(r$iterations, 10L)   # <= max_n_prebins - min_bins merges remain
})

# ---- ob_categorical_sab: exact search ------------------------------------------
# All set partitions of 1..m into exactly k non-empty blocks (restricted growth).
catmerge_set_partitions <- function(m, k) {
  out <- list()
  rec <- function(a, i, mx) {
    if (i > m) {
      if (mx == k) out[[length(out) + 1L]] <<- a
      return(invisible())
    }
    if (mx + (m - i + 1) < k) return(invisible())
    for (b in seq_len(min(mx + 1L, k))) {
      a[i] <- b
      rec(a, i + 1L, max(mx, b))
    }
  }
  rec(integer(m), 1L, 0L)
  out
}
# SAB's reported estimator: Bayesian prior of strength 0.5 split by the base rate.
catmerge_sab_iv <- function(pos, cnt, tp, tn) {
  w <- 0.5
  r <- tp / (tp + tn)
  p <- (pos + w * r) / (tp + w)
  q <- (cnt - pos + w * (1 - r)) / (tn + w)
  sum((p - q) * log(p / q))
}

# ---- ob_categorical_sblp: the DP optimizes the reported IV ----------------------
test_that("ob_categorical_sblp returns the best reported IV over K and cut points", {
  # The DP normalizes the smoothing by the final K and tries every K, so its
  # partition is the optimum of the reported IV. Brute force over every K in
  # [min_bins, max_bins] and every contiguous partition in exact rate order,
  # scored with the reported estimator (alpha, K).
  sblp_iv <- function(pos, neg, alpha = 0.5) {
    K <- length(pos)
    p <- (pos + alpha) / (sum(pos) + alpha * K)
    q <- (neg + alpha) / (sum(neg) + alpha * K)
    sum((p - q) * log(p / q))
  }
  set.seed(21)
  for (rep in 1:5) {
    lv <- LETTERS[1:8]
    n_cat <- sample(12:30, 8, TRUE)
    x <- rep(lv, n_cat)
    y <- unlist(lapply(seq_along(lv), function(i) rbinom(n_cat[i], 1, runif(1, 0.05, 0.8))))
    if (length(unique(y)) < 2) next
    r <- ob_categorical_sblp(x, y, min_bins = 2, max_bins = 4,
                             bin_cutoff = 0.01, max_n_prebins = 20)
    pos <- as.numeric(tapply(y, x, sum)[lv])
    cnt <- as.numeric(tapply(y, x, length)[lv])
    o <- order(pos / cnt, cnt)
    pos <- pos[o]
    neg <- cnt[o] - pos
    best <- -Inf
    for (k in 2:4) for (cuts in combn(7, k - 1, simplify = FALSE)) {
      g <- findInterval(seq_len(8), cuts + 1) + 1
      best <- max(best, sblp_iv(tapply(pos, g, sum), tapply(neg, g, sum)))
    }
    expect_equal(r$total_iv, best, tolerance = 1e-10)
    expect_true(r$converged)
    expect_false(is.unsorted(r$woe))
  }
})

# ---- ob_categorical_gmb: pre-bins follow the event rate ------------------------
test_that("ob_categorical_gmb reduces pre-bins along the event-rate order", {
  # 60 equal-size categories, event rates linear from 2% to 60%. With
  # max_n_prebins = 20 the pre-bins are runs in event-rate order, so no bin
  # absorbs most of the data and the IV stays close to that of 60 categories.
  lv <- sprintf("c%02d", 1:60)
  ev <- round(seq(0.02, 0.60, length.out = 60) * 1000)
  x <- rep(lv, each = 1000)
  y <- unlist(lapply(ev, function(e) c(rep(1, e), rep(0, 1000 - e))))
  r <- ob_categorical_gmb(x, y, bin_cutoff = 0.01, max_n_prebins = 20,
                          min_bins = 3, max_bins = 5)
  a <- 0.5
  K <- 60
  dp <- (ev + a) / (sum(ev) + K * a)
  dn <- (1000 - ev + a) / (sum(1000 - ev) + K * a)
  iv60 <- sum((dp - dn) * log(dp / dn))
  expect_gte(r$total_iv, 0.9 * iv60)
  expect_lt(max(r$count), 30000)            # no bin holds half of the rows
  expect_equal(sum(r$count), 60000)
  # Every bin is a run of consecutive categories in event-rate order.
  for (b in r$bin) {
    idx <- sort(match(catmerge_cats(b), lv))
    expect_true(all(diff(idx) == 1L))
  }
})

# ---- mba, sketch: bin_cutoff applies to observations, not to events -----------
test_that("a large low-risk category keeps its own bin (mba, sketch)", {
  # LOW holds 50% of the rows and 20 of the 1220 events (rate 0.2%). With
  # bin_cutoff = 0.05 it meets the row share, so LOW, the most informative
  # bin, is not merged for having fewer than 0.05 * 1220 = 61 events.
  d <- catmerge_make(list(LOW = c(10000, 20), M1 = c(4000, 200),
                    M2 = c(4000, 400), HI = c(2000, 600)))
  for (f in list(ob_categorical_mba, ob_categorical_sketch)) {
    r <- f(d$x, d$y, bin_cutoff = 0.05)
    expect_true("LOW" %in% r$bin)
    expect_equal(length(r$bin), 4L)
    expect_equal(r$count[r$bin == "LOW"], 10000)
    expect_equal(which.min(r$woe), which(r$bin == "LOW"))
  }
})


# ---- mba, sketch: minimum evidence (empirical-Bayes order and merges) ----------
# Posterior-mean event rate under a beta prior centered on the overall rate with
# m = 20 pseudo-observations (the constant of OBC_MBA / OBC_Sketch / OBC_SAB).
catmerge_shrunk <- function(x, y, m = 20) {
  r0 <- mean(y)
  (tapply(y, x, sum) + m * r0) / (tapply(y, x, length) + m)
}

test_that("a pure category joins its nearest neighbor when bins must be merged (mba, sketch)", {
  # A has no event (10% of the rows). Reducing 4 bins to max_bins = 3, the
  # raw IV would keep the pure bin and merge C and D (rates 0.30 and 0.63).
  # Under the empirical-Bayes IV the cheapest merge is A with B (rate 0.057),
  # which is also the maximum-likelihood one.
  d <- catmerge_make(list(A = c(204, 0), B = c(653, 37), C = c(606, 180), D = c(637, 402)))
  for (f in list(ob_categorical_mba, ob_categorical_sketch)) {
    r <- f(d$x, d$y, min_bins = 2, max_bins = 3)
    expect_equal(length(r$bin), 3L)
    expect_true(any(vapply(r$bin, function(b) setequal(catmerge_cats(b), c("A", "B")), TRUE)))
    expect_true(all(c("C", "D") %in% r$bin))
  }
})

test_that("ob_categorical_mba bins are contiguous runs in the shrunk-rate order", {
  # 200 sparse categories (about 10 rows each). Ordering by the raw rate would
  # pool the categories that have no event by chance; the shrunk rate ranks a
  # tiny category near the overall rate unless its data say otherwise.
  set.seed(2001)
  lv <- sprintf("c%03d", 1:200)
  x <- sample(lv, 2100, TRUE, prob = rexp(200))
  y <- rbinom(2100, 1, setNames(plogis(rnorm(200, -1.5, 1)), lv)[x])
  r <- ob_categorical_mba(x, y)
  expect_equal(sum(r$count), 2100)
  s <- catmerge_shrunk(x, y)
  rng <- t(vapply(r$bin, function(b) range(s[catmerge_cats(b)]), numeric(2)))
  rng <- rng[order(rng[, 1]), , drop = FALSE]
  expect_true(all(rng[-1, 1] >= rng[-nrow(rng), 2]))
  # No bin is made only of categories without events.
  expect_true(all(r$count_pos > 0))
})

# ---- ob_categorical_sketch: bin_cutoff after merges ----------------------------
test_that("ob_categorical_sketch leaves no bin below bin_cutoff", {
  # D (30 rows) and the pooled rare categories (10 rows) are both below the
  # 5% cutoff (50 rows); after D merges with the pool, the merged 40-row bin
  # is still checked, so no bin below the cutoff survives while 4 > min_bins.
  d <- catmerge_make(list(A = c(400, 40), B = c(300, 60), C = c(260, 78),
                    D = c(30, 15), r1 = c(5, 3), r2 = c(5, 2)))
  r <- ob_categorical_sketch(d$x, d$y, bin_cutoff = 0.05, min_bins = 3)
  expect_true(all(r$count >= ceiling(0.05 * length(d$x))) ||
                length(r$bin) == 3L)
  expect_equal(sum(r$count), length(d$x))
  expect_false(any(vapply(r$bin, function(b) setequal(catmerge_cats(b), c("D", "r1", "r2")), TRUE)))
})

# ---- ob_categorical_sab: exact DP with minimum evidence ------------------------
# Empirical-Bayes IV of a partition (ob::eb_woe_iv, m pseudo-observations per
# bin, shares normalized over the K bins of the partition).
catmerge_eb_iv <- function(pos, cnt, tp, tn, m = 20) {
  K <- length(pos)
  r0 <- tp / (tp + tn)
  p <- (pos + m * r0) / (tp + K * m * r0)
  q <- (cnt - pos + m * (1 - r0)) / (tn + K * m * (1 - r0))
  sum((p - q) * log(p / q))
}

test_that("ob_categorical_sab returns the exact optimum of its documented objective (brute force)", {
  # The search is exact: for each k in [min_bins, max_bins] the best
  # contiguous partition of the categories in shrunk-rate order under the
  # empirical-Bayes IV, then the k with the largest reported IV. Checked here
  # against enumeration of all cut points.
  set.seed(7)
  for (rep in 1:4) {
    lv <- LETTERS[1:7]
    n_cat <- sample(60:140, 7, TRUE)
    rate <- runif(7, 0.02, 0.6)
    x <- rep(lv, n_cat)
    y <- unlist(lapply(seq_along(lv), function(i) rbinom(n_cat[i], 1, rate[i])))
    r <- ob_categorical_sab(x, y, min_bins = 2, max_bins = 4, bin_cutoff = 0.01)
    pos <- tapply(y, x, sum)[lv]
    cnt <- tapply(y, x, length)[lv]
    tp <- sum(y)
    tn <- length(y) - tp
    o <- order(catmerge_shrunk(x, y)[lv], cnt)
    pos <- pos[o]
    cnt <- cnt[o]
    best <- -Inf
    for (k in 2:4) {
      cuts <- combn(6, k - 1)
      val <- apply(cuts, 2, function(cc) {
        g <- findInterval(1:7, cc + 1) + 1
        catmerge_eb_iv(tapply(pos, g, sum), tapply(cnt, g, sum), tp, tn)
      })
      cc <- cuts[, which.max(val)]
      g <- findInterval(1:7, cc + 1) + 1
      best <- max(best, catmerge_sab_iv(tapply(pos, g, sum), tapply(cnt, g, sum), tp, tn))
    }
    expect_equal(r$total_iv, best, tolerance = 1e-10)
    expect_true(r$converged)
    expect_identical(r$iterations, 0L)
  }
})

test_that("ob_categorical_sab does not depend depend on set.seed() and keeps bin_cutoff", {
  set.seed(3)
  lv <- sprintf("c%02d", 1:40)
  x <- sample(lv, 4000, TRUE)
  y <- rbinom(4000, 1, setNames(seq(0.05, 0.6, length.out = 40), lv)[x])
  set.seed(1)
  r1 <- ob_categorical_sab(x, y)
  set.seed(99)
  r2 <- ob_categorical_sab(x, y)
  expect_identical(r1, r2)
  expect_true(all(r1$count / sum(r1$count) >= 0.05))
  expect_equal(sum(r1$count), 4000)
  # Bins are contiguous in the shrunk event rate: their ranges never overlap.
  s <- catmerge_shrunk(x, y)
  rng <- t(vapply(r1$bin, function(b) range(s[catmerge_cats(b)]), numeric(2)))
  rng <- rng[order(rng[, 1]), , drop = FALSE]
  expect_true(all(rng[-1, 1] >= rng[-nrow(rng), 2]))
})

test_that("ob_categorical_sab does not isolate sparse categories without events", {
  # 200 sparse categories (about 10 rows each). In raw-rate order the exact DP
  # would isolate the categories that have no event by chance, maximizing
  # training IV; in the shrunk-rate order a tiny category is ranked near the
  # overall rate unless its data say otherwise.
  set.seed(2001)
  lv <- sprintf("c%03d", 1:200)
  x <- sample(lv, 2100, TRUE, prob = rexp(200))
  y <- rbinom(2100, 1, setNames(plogis(rnorm(200, -1.5, 1)), lv)[x])
  r <- ob_categorical_sab(x, y)
  expect_equal(sum(r$count), 2100)
  expect_true(all(r$count_pos > 0))
  expect_true(all(r$count / 2100 >= 0.05))
  zero <- names(which(tapply(y, x, sum) == 0))
  for (b in r$bin) expect_false(all(catmerge_cats(b) %in% zero))
})
