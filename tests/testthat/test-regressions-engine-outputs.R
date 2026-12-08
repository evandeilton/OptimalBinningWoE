# Engine outputs that the R layer relies on: WoE and IV definitions,
# `converged`, total_iv, max_bins, multiclass handling in obwoe_apply(), NA
# handling in the scorecard helpers, numerical/categorical parity, scaling in
# n, and conservation of observations. Each test pins a behavior with values,
# not by merely exercising the code.

# ---------------------------------------------------------------------------
# ob_categorical_sketch: WoE uses the class totals in (total_pos, total_neg)
# order; on a random category the WoE is close to the reference and IV ~ 0.
# ---------------------------------------------------------------------------
test_that("sketch categorical WoE matches the reference definition", {
  set.seed(9)
  n <- 20000
  y <- rbinom(n, 1, 0.2)
  cc <- sample(letters[1:8], n, TRUE)

  r <- suppressWarnings(suppressMessages(
    obwoe(data.frame(target = y, cc = cc, stringsAsFactors = FALSE),
      target = "target", feature = "cc", algorithm = "sketch"
    )
  ))$results$cc

  tp <- sum(r$count_pos)
  tn <- sum(r$count_neg)
  ref <- log((r$count_pos / tp) / (r$count_neg / tn))

  # Smoothing alone accounts for < 0.01.
  expect_lt(max(abs(r$woe - ref)), 0.05)
  # The true IV of a random category is ~0.004.
  expect_lt(sum(r$iv), 0.05)
})

# ---------------------------------------------------------------------------
# ob_categorical_sab: a category with zero events is a valid input and must
# not abort the fit.
# ---------------------------------------------------------------------------
test_that("sab categorical handles a category with zero events", {
  set.seed(1)
  n <- 3000
  f <- rep(c("a", "b", "c"), length.out = n)
  y <- integer(n)
  y[f == "a"] <- rbinom(sum(f == "a"), 1, .30)
  y[f == "b"] <- rbinom(sum(f == "b"), 1, .10)
  y[f == "c"] <- 0L

  r <- suppressWarnings(suppressMessages(
    obwoe(data.frame(target = y, f = f, stringsAsFactors = FALSE),
      target = "target", feature = "f", algorithm = "sab"
    )
  ))

  expect_null(r$results$f$error)
  expect_false(is.na(r$summary$total_iv))
})

# ---------------------------------------------------------------------------
# dmiv: both engines report `iv` and `total_iv` besides `divergence`, so
# obwoe()'s summary has a total_iv for every dmiv feature.
# ---------------------------------------------------------------------------
test_that("dmiv reports iv and total_iv, consistent with an independent algorithm", {
  set.seed(31)
  n <- 10000
  y <- rbinom(n, 1, 0.2)
  d <- data.frame(target = y, a = rnorm(n) + y, b = rnorm(n) + 0.5 * y)

  f <- suppressWarnings(suppressMessages(
    obwoe(d, target = "target", feature = c("a", "b"), algorithm = "dmiv")
  ))
  expect_false(any(is.na(f$summary$total_iv)))
  expect_true(all(is.finite(f$results$a$iv)))
  expect_equal(length(f$results$a$iv), length(f$results$a$bin))
  expect_equal(sum(f$results$a$iv), f$results$a$total_iv, tolerance = 1e-8)

  # Cross-check against an independent algorithm on the same data: standard IV
  # is a property of the partition, so two sensible partitions must agree to
  # within an order of magnitude.
  g <- suppressWarnings(suppressMessages(
    obwoe(d, target = "target", feature = c("a", "b"), algorithm = "jedi")
  ))
  expect_equal(f$summary$total_iv, g$summary$total_iv, tolerance = 0.5)

  # The engine IV comes from the smoothed class shares, not from its WoE,
  # whose "woe1" variant is a log odds offset from WoE by log(TP/TN).
  res <- f$results$a
  k <- length(res$count_pos)
  dp <- (res$count_pos + 0.5) / (sum(res$count_pos) + 0.5 * k)
  dn <- (res$count_neg + 0.5) / (sum(res$count_neg) + 0.5 * k)
  expect_equal(res$iv_engine, (dp - dn) * log(dp / dn), tolerance = 1e-8)
})

test_that("categorical dmiv also reports total_iv", {
  set.seed(7)
  n <- 10000
  cc <- sample(letters[1:6], n, TRUE)
  y <- rbinom(n, 1, plogis(-1 + 0.6 * (cc %in% c("a", "b"))))

  f <- suppressWarnings(suppressMessages(
    obwoe(data.frame(target = y, cc = cc, stringsAsFactors = FALSE),
      target = "target", feature = "cc", algorithm = "dmiv"
    )
  ))
  expect_false(is.na(f$summary$total_iv))
  expect_gt(f$summary$total_iv, 0)
})

# ---------------------------------------------------------------------------
# `converged` is TRUE for ordinary, well-binned features in every numerical
# engine.
# ---------------------------------------------------------------------------
test_that("numerical engines report converged for successful binnings", {
  set.seed(21)
  n <- 20000
  y <- rbinom(n, 1, 0.2)
  d <- data.frame(
    target = y,
    bin01 = rbinom(n, 1, plogis(-.5 + .8 * y)),
    tri = sample(0:2, n, TRUE),
    cont = rnorm(n) + 1.1 * y,
    noisy = rnorm(n) + 0.05 * y
  )
  feats <- c("bin01", "tri", "cont", "noisy")

  for (a in c("dmiv", "bb", "ir", "jedi")) {
    s <- suppressWarnings(suppressMessages(
      obwoe(d, target = "target", feature = feats, algorithm = a)
    ))$summary
    expect_true(all(s$converged),
      info = sprintf(
        "%s reported converged = FALSE for: %s", a,
        paste(s$feature[!s$converged], collapse = ", ")
      )
    )
  }
})

# ---------------------------------------------------------------------------
# The same holds for the categorical engines, including their early exits
# and fast paths.
# ---------------------------------------------------------------------------
test_that("categorical engines report converged for successful binnings", {
  set.seed(5)
  n <- 20000
  y <- rbinom(n, 1, 0.2)
  d <- data.frame(
    target = y,
    cc = sample(letters[1:12], n, TRUE),
    cc2 = sample(letters[1:3], n, TRUE),
    stringsAsFactors = FALSE
  )

  for (a in c("dp", "gmb", "mba", "sketch", "cm", "dmiv")) {
    s <- suppressWarnings(suppressMessages(
      obwoe(d, target = "target", feature = c("cc", "cc2"), algorithm = a)
    ))$summary
    expect_true(all(s$converged),
      info = sprintf(
        "%s reported converged = FALSE for: %s", a,
        paste(s$feature[!s$converged], collapse = ", ")
      )
    )
  }
})

# ---------------------------------------------------------------------------
# obwoe_apply() refuses a multiclass model instead of applying one class's
# WoE silently.
# ---------------------------------------------------------------------------
test_that("obwoe_apply refuses a multiclass model instead of returning class 1", {
  set.seed(31)
  n <- 10000
  y3 <- sample(0:2, n, TRUE)
  d3 <- data.frame(target = y3, a = rnorm(n) + y3 * 0.4)

  m <- suppressWarnings(suppressMessages(
    obwoe(d3, target = "target", feature = "a", algorithm = "auto")
  ))
  expect_identical(m$target_type, "multinomial")
  expect_true(is.matrix(m$results$a$woe))

  expect_error(obwoe_apply(d3, m), "[Mm]ulticlass")
})

test_that("obwoe_apply still works for binary models", {
  set.seed(3)
  n <- 5000
  y <- rbinom(n, 1, 0.3)
  d <- data.frame(target = y, a = rnorm(n) + y)
  m <- suppressWarnings(suppressMessages(
    obwoe(d, target = "target", feature = "a", algorithm = "jedi")
  ))
  out <- obwoe_apply(d, m)
  expect_true(all(c("a_bin", "a_woe") %in% names(out)))
  expect_true(all(is.finite(out$a_woe)))
})

# ---------------------------------------------------------------------------
# An all-NA total_iv means "never measured": consumers report NA or fail
# informatively instead of treating it as 0.
# ---------------------------------------------------------------------------
test_that("an all-NA total_iv is reported as NA, not as an IV of zero", {
  set.seed(31)
  n <- 5000
  y <- rbinom(n, 1, 0.2)
  d <- data.frame(target = y, a = rnorm(n) + y, b = rnorm(n) + 0.5 * y)
  f <- suppressWarnings(suppressMessages(
    obwoe(d, target = "target", feature = c("a", "b"), algorithm = "jedi")
  ))
  f$summary$total_iv <- NA_real_

  s <- summary(f)
  expect_true(is.na(s$aggregate$total_iv_sum))
  expect_true(is.na(s$aggregate$mean_iv))
  expect_true(all(is.na(s$aggregate$iv_range)))

  txt <- paste(utils::capture.output(print(s)), collapse = "\n")
  expect_false(grepl("Total IV: 0.0000", txt, fixed = TRUE))
  expect_false(grepl("[Inf, -Inf]", txt, fixed = TRUE))
  expect_true(grepl("Total IV: NA", txt, fixed = TRUE))
})

test_that("obwoe_gains and plot(type = 'iv') fail informatively on an all-NA IV", {
  set.seed(31)
  n <- 5000
  y <- rbinom(n, 1, 0.2)
  d <- data.frame(target = y, a = rnorm(n) + y, b = rnorm(n) + 0.5 * y)
  f <- suppressWarnings(suppressMessages(
    obwoe(d, target = "target", feature = c("a", "b"), algorithm = "jedi")
  ))
  f$summary$total_iv <- NA_real_

  # Informative error, not "attempt to select less than one element"
  expect_error(obwoe_gains(f), "finite Information Value")

  # Informative error, not "need finite 'xlim' values"
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off(), add = TRUE)
  expect_message(plot(f, type = "iv"), "No finite Information Value")
})

test_that("dmiv models are usable end to end", {
  set.seed(31)
  n <- 5000
  y <- rbinom(n, 1, 0.2)
  d <- data.frame(target = y, a = rnorm(n) + y, b = rnorm(n) + 0.5 * y)
  f <- suppressWarnings(suppressMessages(
    obwoe(d, target = "target", feature = c("a", "b"), algorithm = "dmiv")
  ))

  expect_no_error(obwoe_gains(f))
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off(), add = TRUE)
  expect_no_error(plot(f, type = "iv"))
})

# ---------------------------------------------------------------------------
# obwoe_scorecard() checks every sample's target for NA and names the sample,
# instead of failing deep inside .ob_score_metrics().
# ---------------------------------------------------------------------------
test_that("obwoe_scorecard names the sample whose target contains NA", {
  set.seed(41)
  mk <- function(nn) {
    yy <- rbinom(nn, 1, 0.25)
    data.frame(
      target = yy, v1 = rnorm(nn) + yy,
      v2 = rnorm(nn) + 0.7 * yy, v3 = rnorm(nn) + 0.4 * yy
    )
  }
  dev <- mk(4000)
  val <- mk(1500)
  val$target[sample(nrow(val), 25)] <- NA_integer_

  expect_error(
    suppressWarnings(suppressMessages(
      obwoe_scorecard(dev, target = "target", validation = list(oot = val), split = NULL)
    )),
    "oot"
  )
})

# ---------------------------------------------------------------------------
# .ob_cutoff_table() rejects an NA in score or target with a clear message.
# ---------------------------------------------------------------------------
test_that(".ob_cutoff_table rejects NA score or target with a clear message", {
  ct <- .ob_cutoff_table
  set.seed(2)
  n <- 500
  sc <- rnorm(n, 600, 50)
  y <- rbinom(n, 1, 0.2)

  expect_equal(nrow(ct(sc, y)), 20L)

  y2 <- y
  y2[c(3, 9)] <- NA_integer_
  expect_error(ct(sc, y2), "target value\\(s\\) are missing")

  sc2 <- sc
  sc2[c(1, 5, 7)] <- NA_real_
  expect_error(ct(sc2, y), "score\\(s\\) are missing")
})

# ---------------------------------------------------------------------------
# Every algorithm returns at most max_bins bins.
# ---------------------------------------------------------------------------
test_that("every algorithm honors max_bins", {
  set.seed(21)
  n <- 20000
  y <- rbinom(n, 1, 0.2)
  d <- data.frame(
    target = y, cont = rnorm(n) + 1.1 * y,
    cc = sample(letters[1:12], n, TRUE), stringsAsFactors = FALSE
  )

  alg <- obwoe_algorithms()
  violations <- character()

  for (i in seq_len(nrow(alg))) {
    a <- alg$algorithm[i]
    for (tp in c("numerical", "categorical")) {
      if (!alg[[tp]][i]) next
      f <- if (tp == "numerical") "cont" else "cc"
      r <- try(suppressWarnings(suppressMessages(
        obwoe(d,
          target = "target", feature = f, algorithm = a,
          min_bins = 2, max_bins = 5
        )
      )), silent = TRUE)
      if (inherits(r, "try-error")) next
      nb <- r$summary$n_bins
      if (!is.na(nb) && nb > 5) {
        violations <- c(violations, sprintf("%s/%s=%d", a, tp, nb))
      }
    }
  }

  expect_equal(violations, character(0),
    info = paste("max_bins violated by:", paste(violations, collapse = " "))
  )
})

# ---------------------------------------------------------------------------
# Degenerate inputs and reported totals
# ---------------------------------------------------------------------------
test_that("sketch numerical returns a bin label for a constant feature", {
  set.seed(1)
  n <- 2000
  y <- rbinom(n, 1, .3)
  r <- suppressWarnings(suppressMessages(
    obwoe(data.frame(target = y, k = rep(1, n)),
      target = "target", feature = "k", algorithm = "sketch"
    )
  ))
  expect_equal(r$summary$n_bins, 1L)
  expect_equal(length(r$results$k$bin), 1L)
})

test_that("udt keeps WoE finite with laplace_smoothing = 0", {
  set.seed(4)
  x <- c(rnorm(1000, -3), rnorm(1000, 3))
  y <- c(rep(0L, 1000), rbinom(1000, 1, 0.5))

  r <- suppressWarnings(suppressMessages(
    ob_numerical_udt(target = y, feature = x, laplace_smoothing = 0)
  ))
  expect_true(all(is.finite(r$woe)))
  expect_true(all(is.finite(r$iv)))
})

test_that("cm categorical exposes total_iv at top level", {
  set.seed(6)
  n <- 2000
  y <- rbinom(n, 1, .3)
  cc <- sample(letters[1:8], n, TRUE)
  r <- suppressWarnings(suppressMessages(
    obwoe(data.frame(target = y, cc = cc, stringsAsFactors = FALSE),
      target = "target", feature = "cc", algorithm = "cm"
    )
  ))$results$cc

  expect_true(is.numeric(r$total_iv))
  expect_equal(length(r$total_iv), 1L)
  expect_equal(r$total_iv, sum(r$iv), tolerance = 1e-12)
  # The engine's own total, also kept in its metadata.
  expect_equal(r$total_iv_engine, r$metadata$total_iv)
})

# ---------------------------------------------------------------------------
# Numerical vs categorical parity.
#
# For every algorithm with both variants, the engine WoE must match the
# reference log((pos_i/TP)/(neg_i/TN)) within a smoothing tolerance, on BOTH
# sides, so a property of one variant cannot drift from its twin.
#
# dmiv is excluded: its "woe1" variant, Zeng's log-odds ln((pos+0.5)/(neg+0.5)),
# is standard WoE offset by the constant ln(TP/TN). It is checked against its
# own definitions instead.
# jedi_mwoe is excluded because it returns a bins x classes matrix, not a
# vector, so there is no single WoE column to compare.
# ---------------------------------------------------------------------------
test_that("numerical and categorical variants agree on the WoE definition", {
  set.seed(101)
  n <- 20000
  y <- rbinom(n, 1, 0.25)
  xc <- rnorm(n) + 0.9 * y
  cc <- sample(letters[1:8], n, TRUE)
  yc <- rbinom(n, 1, plogis(-1 + 0.9 * (cc %in% c("a", "b", "c"))))

  max_dev <- function(a, tp) {
    d <- if (tp == "numerical") {
      data.frame(target = y, v = xc)
    } else {
      data.frame(target = yc, v = cc, stringsAsFactors = FALSE)
    }
    res <- suppressWarnings(suppressMessages(
      obwoe(d, target = "target", feature = "v", algorithm = a)
    ))$results$v

    k <- length(res$count_pos)
    # Reference with the 0.5 pseudo-counts the engines use, so the tolerance
    # only has to absorb differences between smoothing schemes, not smoothing
    # itself.
    ref <- log(
      ((res$count_pos + 0.5) / (sum(res$count_pos) + 0.5 * k)) /
        ((res$count_neg + 0.5) / (sum(res$count_neg) + 0.5 * k))
    )
    max(abs(res$woe_engine - ref))
  }

  both <- obwoe_algorithms()
  both <- both$algorithm[both$numerical & both$categorical]
  both <- setdiff(both, c("dmiv", "jedi_mwoe"))

  for (a in both) {
    for (tp in c("numerical", "categorical")) {
      # Every engine is below 0.02, while swapped class totals give about
      # 2.8, so 0.05 separates the two while tolerating differing smoothing.
      expect_lt(max_dev(a, tp), 0.05)
    }
  }
})

test_that("dmiv matches its own woe1 definition on both variants", {
  set.seed(101)
  n <- 20000
  y <- rbinom(n, 1, 0.25)
  xc <- rnorm(n) + 0.9 * y
  cc <- sample(letters[1:8], n, TRUE)
  yc <- rbinom(n, 1, plogis(-1 + 0.9 * (cc %in% c("a", "b", "c"))))

  num_res <- ob_numerical_dmiv(xc, y, bin_method = "woe1")
  cat_res <- ob_categorical_dmiv(cc, yc, bin_method = "woe1")
  for (res in list(num_res, cat_res)) {
    # bin_method = "woe1": ln((pos + 0.5) / (neg + 0.5))
    expect_equal(
      res$woe,
      log((res$count_pos + 0.5) / (res$count_neg + 0.5)),
      tolerance = 1e-12
    )
  }
})

test_that("lpdb, ldb and udt scale linearly rather than quadratically", {
  # LDB and LPDB estimate the density on a grid and UDT sweeps prefix totals,
  # so all three are linear in n; a quadratic method would put a 10^6-row
  # variable at over an hour.
  #
  # A wall-clock budget is the only way to pin this: the property is
  # asymptotic, not a value. At n = 50,000 each algorithm takes 0.01-0.02 s,
  # while a quadratic method takes several seconds, so a two-second budget
  # separates the two by a wide margin. Skipped on CRAN, whose machines are
  # deliberately slow and heavily shared.
  skip_on_cran()

  set.seed(11)
  n <- 50000L
  y <- rbinom(n, 1, 0.2)
  d <- data.frame(target = y, x = rnorm(n) + y)

  for (a in c("lpdb", "ldb", "udt")) {
    elapsed <- system.time(
      res <- suppressWarnings(suppressMessages(
        obwoe(d, target = "target", feature = "x", algorithm = a,
              min_bins = 2, max_bins = 5)
      ))
    )[["elapsed"]]

    expect_lt(elapsed, 2)
    expect_false(res$summary$error)
    expect_true(is.finite(res$summary$total_iv))
    expect_lte(res$summary$n_bins, 5L)
  }
})

test_that("the shared KDE and prefix sweeps pin the ldb and udt results", {
  # Information gain depends only on integer counts, so udt's prefix sweep is
  # exact; ldb's density feeds a local-minimum search that the grid estimator
  # resolves exactly at this size. These values pin both so a change to the
  # shared estimator cannot move them silently.
  #
  # Unlike the scaling guard above this asserts values, not wall-clock time,
  # so it runs everywhere, CRAN included.

  set.seed(5)
  n <- 25000L
  y <- rbinom(n, 1, 0.2)
  d <- data.frame(target = y, x = rnorm(n) + y)

  udt <- suppressWarnings(suppressMessages(
    obwoe(d, target = "target", feature = "x", algorithm = "udt")))$results$x
  # udt pre-bins grow as a best-first tree (gain recomputed in each leaf,
  # min_leaf = ceil(bin_cutoff * n)) and K is chosen by BIC in
  # [min_bins, max_bins]: 7 bins, all >= 5% of the rows.
  expect_equal(length(udt$bin), 7L)
  expect_equal(sum(udt$iv), 0.9614803417, tolerance = 1e-8)

  ldb <- suppressWarnings(suppressMessages(
    obwoe(d, target = "target", feature = "x", algorithm = "ldb")))$results$x
  expect_equal(length(ldb$bin), 2L)
  # ldb's IV uses the same smoothed shares as its WoE.
  expect_equal(sum(ldb$iv), 0.6265942896, tolerance = 1e-8)
})

test_that("categorical engines represent every observation in their bins", {
  # Reducing an over-large category set to max_n_prebins pools the excess
  # categories, so every observation stays in the binning and WoE and IV
  # describe the whole sample.
  #
  # Default settings rarely reach that path, because bin_cutoff = 0.05 lets at
  # most 20 categories survive the rare-category merge and max_n_prebins is
  # 20; 60 levels at bin_cutoff = 0.005 do reach it.
  #
  # The invariant is checked for every categorical engine, because "the bins
  # account for the sample" is a property the whole family has to satisfy.
  set.seed(4)
  n <- 60000L
  d <- data.frame(
    target = rbinom(n, 1, 0.2),
    f = sample(paste0("L", seq_len(60)), n, TRUE),
    stringsAsFactors = FALSE
  )

  ids <- obwoe_algorithms()
  ids <- ids$algorithm[ids$categorical]

  for (a in ids) {
    for (cutoff in c(0.05, 0.005)) {
      set.seed(20260822)  # sab and mba are stochastic
      fit <- try(suppressWarnings(suppressMessages(
        obwoe(d, target = "target", feature = "f", algorithm = a,
              min_bins = 2, max_bins = 5,
              control = control.obwoe(bin_cutoff = cutoff, max_n_prebins = 20))
      )), silent = TRUE)

      if (inherits(fit, "try-error") || isTRUE(fit$summary$error)) next

      counts <- fit$results$f$count
      expect_equal(sum(counts), n,
        info = sprintf("%s at bin_cutoff = %s dropped %d of %d observations",
                       a, format(cutoff), n - sum(counts), n))
    }
  }
})

test_that("categorical engines honor max_bins on a high-cardinality feature", {
  # With many similarly sized categories, successive merges cost exactly the
  # same, so a convergence test on the change in merge cost fires early; the
  # max_bins cap must hold regardless (60 levels, max_bins = 3 and 5).
  #
  # "every algorithm honors max_bins" above guards the same invariant on a
  # 12-level feature, where the merge costs are far apart; the cardinality
  # here makes exact ties between successive merge costs common.
  #
  # The invariant is checked for every categorical engine and at two values of
  # max_bins, because "the fit returns at most max_bins bins" is a property
  # the whole family has to satisfy.
  set.seed(4)
  n <- 60000L
  d <- data.frame(
    target = rbinom(n, 1, 0.2),
    f = sample(paste0("L", seq_len(60)), n, TRUE),
    stringsAsFactors = FALSE
  )

  ids <- obwoe_algorithms()
  ids <- ids$algorithm[ids$categorical]

  violations <- character()

  for (a in ids) {
    for (cutoff in c(0.05, 0.005)) {
      for (mb in c(3L, 5L)) {
        set.seed(20260822)  # sab and mba are stochastic
        fit <- try(suppressWarnings(suppressMessages(
          obwoe(d, target = "target", feature = "f", algorithm = a,
                min_bins = 2, max_bins = mb,
                control = control.obwoe(bin_cutoff = cutoff, max_n_prebins = 20))
        )), silent = TRUE)

        if (inherits(fit, "try-error") || isTRUE(fit$summary$error)) next

        nb <- fit$summary$n_bins
        if (!is.na(nb) && nb > mb) {
          violations <- c(violations, sprintf(
            "%s at bin_cutoff = %s, max_bins = %d returned %d bins",
            a, format(cutoff), mb, nb))
        }
      }
    }
  }

  expect_equal(violations, character(0),
    info = paste("max_bins violated by:", paste(violations, collapse = "; ")))
})
