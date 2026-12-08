# Merge criterion of the greedy numerical binners (bb, jedi, mob, oslp,
# mrblp, dmiv), evidence required for pure bins, and multiclass monotonicity
# in jedi_mwoe. Each test uses a minimal scenario with its expected result.

# Reference IV of a partition: normalized Jeffreys smoothing (alpha = 0.5,
# K = number of bins).
merge_ref_iv <- function(pos, neg, a = 0.5) {
  K <- length(pos)
  dp <- (pos + a) / (sum(pos) + K * a)
  dn <- (neg + a) / (sum(neg) + K * a)
  sum((dp - dn) * log(dp / dn))
}

# Best contiguous partition of m ordered groups into k bins (exhaustive).
merge_brute_iv <- function(pos, neg, k) {
  m <- length(pos)
  best <- -Inf
  for (cs in utils::combn(m - 1, k - 1, simplify = FALSE)) {
    g <- findInterval(seq_len(m), cs + 1) + 1
    best <- max(best, merge_ref_iv(tapply(pos, g, sum), tapply(neg, g, sum)))
  }
  best
}

# Six groups of 200 observations (x = 1..6) with the given event counts.
merge_groups <- function(ev, n = 200) {
  list(x = rep(seq_along(ev), each = n),
       y = unlist(lapply(ev, function(e) c(rep(1, e), rep(0, n - e)))))
}

# ---- ob_numerical_jedi_mwoe: monotonicity --------------------------------------
test_that("ob_numerical_jedi_mwoe does not force K = 3 WoE curves to be monotone", {
  # Three classes centered at 0, 1.5 and 3 (deterministic normal quantiles).
  # The one-vs-rest WoE of the middle class is unimodal; forcing it monotone
  # would merge bins until one held most of the data.
  z <- qnorm(ppoints(2000))
  x <- c(z, z + 1.5, z + 3)
  y <- rep(0:2, each = 2000)
  r <- ob_numerical_jedi_mwoe(x, y, min_bins = 3, max_bins = 8, max_n_prebins = 30)
  expect_equal(length(r$count), 8L)
  expect_true(max(r$count) / sum(r$count) <= 0.4)
  # the middle class is genuinely unimodal: its WoE rises and then falls
  w1 <- r$woe[, 2]
  expect_true(is.unsorted(w1) && is.unsorted(rev(w1)))
})

test_that("ob_numerical_jedi_mwoe keeps monotone WoE for a binary target", {
  z <- qnorm(ppoints(3000))
  x <- c(z, z + 1)
  y <- rep(0:1, each = 3000)
  r <- ob_numerical_jedi_mwoe(x, y, min_bins = 3, max_bins = 5)
  w <- r$woe[, 2]
  expect_true(!is.unsorted(w) || !is.unsorted(rev(w)))
})

# ---- ob_numerical_bb: merge criterion ------------------------------------------
test_that("ob_numerical_bb merges the adjacent pair with the smallest IV loss", {
  # Events per group 20, 100, 40, 180, 100, 30 (of 200), reduced to 3 bins.
  # The optimum is {1,2,3} {4} {5,6}; {1,2,3} {4,5} {6} has ref IV 0.918.
  ev <- c(20, 100, 40, 180, 100, 30)
  d <- merge_groups(ev)
  r <- ob_numerical_bb(d$x, d$y, min_bins = 2, max_bins = 3, max_n_prebins = 6,
                       is_monotonic = FALSE, bin_cutoff = 0.01)
  expect_equal(r$count_pos, c(160, 180, 130))
  expect_equal(merge_ref_iv(r$count_pos, r$count_neg), merge_brute_iv(ev, 200 - ev, 3),
               tolerance = 1e-10)
})

test_that("ob_numerical_bb keeps a near-separable split at the class boundary", {
  # y = 1[x > 1000] with three flipped labels: the first cut stays at the
  # class boundary, so bin 1 holds 1 event and 999 non-events.
  x <- 1:2000
  y <- as.integer(x > 1000)
  y[c(150, 1700, 1900)] <- 1L - y[c(150, 1700, 1900)]
  r <- ob_numerical_bb(x, y)
  expect_true(r$cutpoints[1] >= 1000 && r$cutpoints[1] < 1001)
  expect_equal(r$count_pos[1], 1)
  expect_equal(r$count_neg[1], 999)
  expect_false(is.unsorted(r$woe))
})

# ---- ob_numerical_jedi: merge criterion ----------------------------------------
test_that("ob_numerical_jedi does not swallow the informative range in one bin", {
  # x = 1..1000, event rate k/10 in the k-th block of 100 (no events below
  # 100). Merging by the smallest sum of bin IVs would keep the pure leading
  # bins apart and pool x in (100, 950] into one bin of 850.
  x <- 1:1000
  y <- as.integer((x %% 10) < (x %/% 100))
  r <- ob_numerical_jedi(x, y, max_bins = 4)
  # Merges are decided by the empirical-Bayes IV: a 50-row pure bin is worth
  # little, so the blocks are cut evenly (300/200/200/300, ref IV 1.548).
  expect_equal(r$count, c(300, 200, 200, 300))
  expect_equal(r$cutpoints, c(300, 500, 700))
  expect_true(max(r$count) <= 400)
  expect_gt(merge_ref_iv(r$count_pos, r$count_neg), 1.5)
})

# ---- ob_numerical_mob: rare-bin neighbor ---------------------------------------
test_that("ob_numerical_mob merges a rare bin with the neighbor that loses less IV", {
  # 30% missing values, 70% training split, min_bins = 2, max_bins = 3. A rare
  # bin joins the neighbor whose merge loses less IV (IV_a + IV_b - IV_ab).
  set.seed(1001)
  x <- rnorm(3000)
  y <- rbinom(3000, 1, plogis(x))
  x[runif(3000) < .3] <- NA
  idx <- sample.int(3000, 2100)
  out <- ob_numerical_mob(x[idx], y[idx], min_bins = 2, max_bins = 3)
  # The missing values form a trailing bin; the engine bins the other rows.
  expect_equal(out$count[length(out$bin)], sum(is.na(x[idx])))
  r <- na_engine_part(out)
  expect_equal(length(r$count), 3L)
  # The direction uses the empirical-Bayes IV: bins 432 / 576 / 447
  # (ref IV 0.679).
  expect_equal(r$count, c(432, 576, 447))
  expect_gt(merge_ref_iv(r$count_pos, r$count_neg), 0.65)
})

# ---- ob_numerical_oslp: merge criterion ----------------------------------------
test_that("ob_numerical_oslp merges two pure neighbors before informative bins", {
  # Events 0, 0, 30, 60, 100, 200 (of 200). The two groups without events have
  # the largest IV each, but merging them loses nothing: the result is the
  # 3-bin optimum (6.37).
  ev <- c(0, 0, 30, 60, 100, 200)
  d <- merge_groups(ev)
  r <- ob_numerical_oslp(d$x, d$y, min_bins = 2, max_bins = 3, max_n_prebins = 6,
                         bin_cutoff = 0.01)
  expect_equal(r$count_pos, c(0, 190, 200))
  expect_equal(r$count_neg, c(400, 410, 0))
  expect_equal(merge_ref_iv(r$count_pos, r$count_neg), merge_brute_iv(ev, 200 - ev, 3),
               tolerance = 1e-10)
})

# ---- ob_numerical_mrblp: merge criterion ---------------------------------------
test_that("ob_numerical_mrblp merges by the IV lost, not by the smallest |IV_i - IV_i+1|", {
  # Events 10, 30, 90, 110, 170, 190 (of 200): |dIV| would merge the bins
  # around the average rate into one block {2..5} (ref IV 1.73). The greedy
  # step on the reported IV reaches the 3-bin optimum {1,2} {3,4} {5,6} (2.33).
  ev <- c(10, 30, 90, 110, 170, 190)
  d <- merge_groups(ev)
  r <- ob_numerical_mrblp(d$x, d$y, min_bins = 2, max_bins = 3, max_n_prebins = 6,
                          bin_cutoff = 0.01)
  expect_equal(r$count_pos, c(40, 200, 360))
  expect_equal(merge_ref_iv(r$count_pos, r$count_neg), merge_brute_iv(ev, 200 - ev, 3),
               tolerance = 1e-10)
})

# ---- oslp and mrblp: evidence for pure bins -------------------------------------
# A pure bin of n rows may stay alone only if the exact binomial test of zero
# occurrences under the global rate r0 rejects chance: (1 - r0)^n <= 0.01
# (r0^n without non-events). Adjacent same-class pure bins are always merged.
merge_pure_p <- function(r) {
  tp <- sum(r$count_pos); tn <- sum(r$count_neg); r0 <- tp / (tp + tn)
  ifelse(r$count_pos == 0, (1 - r0)^r$count,
         ifelse(r$count_neg == 0, r0^r$count, 0))
}

test_that("a block without events by chance is not kept as a bin", {
  # 2000 rows, 6 events (r0 = 0.003). The first 100-row pre-bin has no event,
  # which happens by chance with probability 0.997^100 = 0.74; its smoothed IV
  # is large, so the IV-loss criterion alone would keep it apart
  # (0/100 1/299 5/1595).
  x <- 1:2000
  y <- integer(2000)
  y[c(130, 520, 1210, 1650, 1880, 1990)] <- 1L
  for (fn in list(ob_numerical_oslp, ob_numerical_mrblp)) {
    r <- fn(x, y)
    expect_equal(r$count_pos, c(2, 2, 1, 1))
    expect_equal(r$count_neg, c(1198, 598, 99, 99))
    expect_true(all(merge_pure_p(r) <= 0.01))
    r <- fn(x, y, min_bins = 2, max_bins = 3)
    expect_equal(r$count_pos, c(4, 1, 1))
    expect_true(all(r$count_pos > 0))
  }
})

test_that("runs of pure bins of one class are merged under a wide max_bins", {
  # Perfect separator with one mixed pre-bin. The IV-loss criterion acts only
  # above max_bins = 8 and would leave six pure bins without events side by
  # side; merging them keeps the binomial likelihood (G^2 = 0) and the
  # separation.
  z <- qnorm(ppoints(2100))
  y <- as.integer(z > 0.1)
  for (fn in list(ob_numerical_oslp, ob_numerical_mrblp)) {
    r <- fn(z, y, min_bins = 3, max_bins = 8)
    expect_equal(r$count_pos, c(0, 21, 945))
    expect_equal(r$count_neg, c(1050, 84, 0))
  }
  # A significant pure bin survives (perfect separation is not merged away).
  for (fn in list(ob_numerical_oslp, ob_numerical_mrblp)) {
    r <- fn(z, as.integer(z > 0), min_bins = 2, max_bins = 8)
    expect_equal(r$count_pos, c(0, 1050))
    expect_equal(r$count_neg, c(1050, 0))
  }
})

# ---- ob_numerical_dmiv: merge criterion ----------------------------------------
test_that("ob_numerical_dmiv merges by the loss of the selected divergence", {
  # N = 20000, x ~ U(0, 10), logit(p) = -3 + 0.5 x, 3-5 bins. Merging by the
  # loss of the selected divergence keeps most of the MOB IV.
  set.seed(2013)
  x <- runif(20000, 0, 10)
  y <- rbinom(20000, 1, plogis(-3 + 0.5 * x))
  mob_iv <- ob_numerical_mob(x, y, min_bins = 3, max_bins = 5)$total_iv
  fit <- function(d) ob_numerical_dmiv(x, y, min_bins = 3, max_bins = 5,
                                       bin_method = "woe", divergence_method = d)
  for (d in c("he", "kl", "tr", "klj", "sc", "js")) {
    expect_gte(fit(d)$total_iv, 0.95 * mob_iv)
  }
  for (d in c("l1", "l2", "ln")) {
    expect_gte(fit(d)$total_iv, 0.80 * mob_iv)
  }
  # the selected measure matters: Hellinger and L-infinity cut differently
  expect_false(identical(fit("he")$cutpoints, fit("ln")$cutpoints))
})

# ---- ob_numerical_dmiv: minimum evidence ---------------------------------------
test_that("ob_numerical_dmiv keeps a pure bin only if its purity is significant", {
  # 40 rows, x ~ N(0, 1), logit(p) = x. The f-divergences reward a pure bin
  # whatever its size, so a bin without events (non-events) may stay only if
  # (1 - r0)^n <= 0.05 (r0^n <= 0.05), unless min_bins blocks the merge.
  for (s in 1:20) {
    set.seed(1000 + s)
    x <- rnorm(40)
    y <- rbinom(40, 1, plogis(x))
    r0 <- mean(y)
    for (d in c("he", "kl", "js", "klj", "l2")) {
      for (mm in list(c(2, 3), c(3, 5), c(3, 8))) {
        r <- ob_numerical_dmiv(x, y, min_bins = mm[1], max_bins = mm[2],
                               divergence_method = d)
        n <- r$count
        p_pure <- ifelse(r$count_pos == 0, (1 - r0)^n,
                         ifelse(r$count_neg == 0, r0^n, 0))
        if (length(n) > mm[1]) {
          expect_true(all(p_pure <= 0.05),
                      info = sprintf("seed %d, %s, %d-%d bins", s, d, mm[1], mm[2]))
        }
      }
    }
  }
})

test_that("l1/l2/ln merge same-side bins by the smallest chi-square", {
  # Merging two bins on the same side of p = q never lowers an L1/L2/L-infinity
  # distance, so maximizing it would merge the largest same-side bins first.
  # Same-side pairs go by the smallest Pearson chi-square instead.
  set.seed(2013)
  x <- runif(20000, 0, 10)
  y <- rbinom(20000, 1, plogis(-3 + 0.5 * x))
  mob_iv <- ob_numerical_mob(x, y, min_bins = 3, max_bins = 5)$total_iv
  for (d in c("l1", "l2", "ln")) {
    r <- ob_numerical_dmiv(x, y, min_bins = 3, max_bins = 5,
                           bin_method = "woe", divergence_method = d)
    expect_length(r$count, 5)
    expect_gte(r$total_iv, 0.95 * mob_iv)
    expect_gte(min(r$count), 0.1 * length(x))
  }
})
