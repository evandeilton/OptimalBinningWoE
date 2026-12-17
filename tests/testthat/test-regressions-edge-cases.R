# Arquivo pesado: roda no CI e localmente (NOT_CRAN=true), mas não no CRAN,
# para manter o check do CRAN abaixo de 10 minutos no Windows.
skip_on_cran()

# Edge cases of the engines and the R layer: few categories, min_bins above
# the number of distinct values, reproducibility, the (a, b] interval
# convention, thread-independent obcorr(), whitespace in categories, isotonic
# pooling, gains-table columns, dispatch checks, input validation and custom
# bin separators. Each test pins a behavior with values, not by merely
# exercising the code.

# ---------------------------------------------------------------------------
# ob_categorical_ivb: the "few categories" path
#
# Features with <= max_bins distinct categories (sex, marital status, region:
# the most ordinary categorical predictors) take a fast path that must return
# a complete result.
# ---------------------------------------------------------------------------
test_that("ob_categorical_ivb handles features with <= max_bins categories", {
  for (k in 2:5) {
    set.seed(100 + k)
    n <- 400
    feature <- sample(LETTERS[seq_len(k)], n, replace = TRUE)
    target <- rbinom(n, 1, 0.3)

    res <- ob_categorical_ivb(feature = feature, target = target)

    expect_equal(sum(res$count), n)
    expect_equal(res$count_pos + res$count_neg, res$count)
    expect_true(all(is.finite(res$woe)))
    expect_true(all(is.finite(res$iv)))
    expect_lte(length(res$count), k)
  }
})

test_that("ob_categorical_ivb handles a perfectly separating 2-level feature", {
  # The fixture is deliberately tiny (4 rows per class) so that the separation
  # is perfect, which is the point of the test. The binner rightly warns that
  # a class holds fewer than 5 samples; asserting on that warning documents it
  # as intended and keeps the suite free of unexplained noise, while still
  # failing if the binner ever stops flagging an unstable fit.
  # Note the assignment inside expect_warning(): it returns the condition, not
  # the value of the expression, so res has to be bound in the inner call.
  res <- NULL
  expect_warning(
    res <- ob_categorical_ivb(
      feature  = c("A", "A", "A", "A", "B", "B", "B", "B"),
      target   = c(1L, 1L, 1L, 1L, 0L, 0L, 0L, 0L),
      min_bins = 2, max_bins = 2
    ),
    regexp = "fewer than 5 samples"
  )

  expect_equal(sum(res$count), 8)
  expect_true(all(is.finite(res$woe)))
  # a perfect separator must carry information, never IV == 0
  expect_gt(sum(res$iv), 1)
})

# ---------------------------------------------------------------------------
# Termination when min_bins exceeds the number of distinct feature values.
#
# The "ensure at least min_bins" loops of jedi, jedi_mwoe and ir stop once no
# bin can be split, instead of spinning. This is a routine situation in
# pipelines that apply one min_bins across every feature.
# ---------------------------------------------------------------------------
test_that("numerical algorithms terminate when min_bins exceeds distinct values", {
  algos <- c("ob_numerical_ir", "ob_numerical_jedi", "ob_numerical_jedi_mwoe")

  for (fn in algos) {
    res <- do.call(fn, list(
      target = c(0L, 1L, 0L, 1L), feature = c(1, 2, 3, 4),
      min_bins = 6, max_bins = 10
    ))
    expect_equal(sum(res$count), 4, info = fn)
    expect_true(all(is.finite(res$woe)), info = fn)
  }
})

test_that("low-cardinality features terminate across the min_bins grid", {
  algos <- c("ob_numerical_ir", "ob_numerical_jedi", "ob_numerical_jedi_mwoe")
  grid <- list(c(u = 3, mb = 5), c(u = 4, mb = 5), c(u = 4, mb = 6), c(u = 2, mb = 3))

  for (fn in algos) {
    for (g in grid) {
      set.seed(11)
      n <- 300
      feature <- as.numeric(sample(seq_len(g[["u"]]), n, replace = TRUE))
      target <- rbinom(n, 1, 0.4)

      res <- do.call(fn, list(
        target = target, feature = feature,
        min_bins = g[["mb"]], max_bins = max(g[["mb"]], 5)
      ))
      expect_equal(sum(res$count), n,
                   info = sprintf("%s u=%d min_bins=%d", fn, g[["u"]], g[["mb"]]))
    }
  }
})

# ---------------------------------------------------------------------------
# ob_categorical_sab is reproducible: identical input gives the identical
# binning, so a model built with it can be reproduced.
# ---------------------------------------------------------------------------
test_that("ob_categorical_sab is reproducible under set.seed()", {
  set.seed(42)
  feature <- sample(paste0("L", 1:5), 1000, replace = TRUE)
  target <- rbinom(1000, 1, 0.3)

  runs <- replicate(4, {
    set.seed(123)
    res <- ob_categorical_sab(feature = feature, target = target)
    paste(length(res$count), format(sum(res$iv), digits = 14))
  })
  expect_length(unique(runs), 1)

  # The search is an exact DP in event-rate order, so the result does not
  # depend on the seed at all.
  varied <- vapply(1:4, function(s) {
    set.seed(s)
    res <- ob_categorical_sab(feature = feature, target = target)
    sum(res$iv)
  }, numeric(1))
  expect_length(unique(varied), 1)
})

# ---------------------------------------------------------------------------
# Interval convention: every numerical algorithm bins right-closed (a, b], the
# convention its labels advertise and that ob_apply_woe_num(include_upper_bound
# = TRUE) implements.
#
# Labels, assignment and ob_apply_woe_num() must agree, and pre-binners must
# not split runs of tied values: a value landing exactly on a cutpoint --
# routine for integer or rounded features -- is scored into the bin it was
# trained in.
#
# The check below is self-validating: it recomputes the counts from the raw
# feature under both conventions and requires the right-closed one to match.
# ---------------------------------------------------------------------------
test_that("numerical algorithms bin right-closed (a, b], matching their labels", {
  make_case <- function(kind, n, seed) {
    set.seed(seed)
    feature <- switch(kind,
      integers = sample(1:20, n, replace = TRUE),
      coarse   = sample(seq(0, 100, by = 10), n, replace = TRUE),
      cont     = rnorm(n)
    )
    list(feature = as.numeric(feature), target = rbinom(n, 1, 0.35))
  }

  algos <- grep("^ob_numerical_", getNamespaceExports("OptimalBinningWoE"), value = TRUE)

  for (fn in algos) {
    for (kind in c("integers", "coarse", "cont")) {
      d <- make_case(kind, 2000, 7)
      res <- try(suppressWarnings(
        do.call(fn, list(feature = d$feature, target = d$target))), silent = TRUE)
      if (inherits(res, "try-error") || is.null(res$count) || is.null(res$cutpoints)) next

      k <- length(res$count)
      cuts <- as.numeric(res$cutpoints)
      if (length(cuts) != k - 1L) next

      trained <- as.integer(res$count)
      lbl <- sprintf("%s / %s", fn, kind)

      # no observation may be lost
      expect_equal(sum(trained), length(d$feature), info = lbl)

      # counts must be reproducible from the reported cutpoints under (a, b]
      right_closed <- as.integer(table(factor(
        findInterval(d$feature, cuts, left.open = TRUE) + 1L, levels = seq_len(k))))
      expect_equal(right_closed, trained, info = lbl)
    }
  }
})

test_that("ob_apply_woe_num reproduces the training bins it was given", {
  set.seed(7)
  feature <- as.numeric(sample(1:20, 2000, replace = TRUE))
  target <- rbinom(2000, 1, 0.35)

  algos <- grep("^ob_numerical_", getNamespaceExports("OptimalBinningWoE"), value = TRUE)

  for (fn in algos) {
    res <- try(suppressWarnings(
      do.call(fn, list(feature = feature, target = target))), silent = TRUE)
    if (inherits(res, "try-error") || is.null(res$count)) next

    applied <- try(suppressWarnings(
      ob_apply_woe_num(obresults = res, feature = feature)), silent = TRUE)
    # multinomial variants are out of scope for the binary apply helper
    if (inherits(applied, "try-error")) next

    k <- length(res$count)
    got <- as.integer(table(factor(applied$idbin, levels = seq_len(k))))
    expect_equal(got, as.integer(res$count), info = fn)
  }
})

# ---------------------------------------------------------------------------
# obcorr() writes each pair's result to a pre-sized vector by index, so the
# row order is deterministic and independent of thread scheduling and count.
# ---------------------------------------------------------------------------
test_that("obcorr returns a deterministic row order regardless of threads", {
  set.seed(1)
  df <- as.data.frame(matrix(rnorm(60 * 20), ncol = 20))

  key <- function(th) {
    res <- obcorr(df, method = "pearson", threads = th)
    paste(res$x, res$y, sep = ":")
  }

  k_default <- key(0)
  expect_identical(key(0), k_default)   # repeated run, default threads
  expect_identical(key(1), k_default)
  expect_identical(key(2), k_default)
  expect_identical(key(4), k_default)

  # values must not depend on the thread count either
  v1 <- obcorr(df, method = "pearson", threads = 1)$pearson
  v4 <- obcorr(df, method = "pearson", threads = 4)$pearson
  expect_equal(v1, v4)

  # every unordered pair appears exactly once
  expect_equal(length(k_default), choose(ncol(df), 2))
  expect_equal(anyDuplicated(k_default), 0L)
})

# ---------------------------------------------------------------------------
# Package-wide invariants that must hold for every exported algorithm.
# ---------------------------------------------------------------------------
test_that("every algorithm conserves observations and returns finite WoE/IV", {
  set.seed(4242)
  n <- 600
  num_feature <- rnorm(n)
  cat_feature <- sample(paste0("L", 1:6), n, replace = TRUE)
  target <- rbinom(n, 1, 0.35)

  num_algos <- grep("^ob_numerical_", getNamespaceExports("OptimalBinningWoE"), value = TRUE)
  cat_algos <- grep("^ob_categorical_", getNamespaceExports("OptimalBinningWoE"), value = TRUE)

  # count_pos/count_neg only exist for binary-target algorithms; the multinomial
  # *_jedi_mwoe variants report per-class counts instead.
  check_common <- function(res, fn) {
    expect_equal(sum(res$count), n, info = fn)
    if (length(res$count_pos) == length(res$count) && length(res$count_neg) == length(res$count)) {
      expect_equal(res$count_pos + res$count_neg, res$count, info = fn)
    }
    expect_true(all(is.finite(res$woe)), info = fn)
    expect_true(all(is.finite(res$iv)), info = fn)
  }

  # The target here is pure noise (rbinom, independent of the feature), so
  # there is no monotone relationship for a monotonicity-enforcing algorithm
  # to find, and ob_numerical_mob / ob_numerical_ubsd correctly say so. That
  # warning is expected and orthogonal to what this test pins. Rather than
  # suppressing every warning -- which would also hide a genuinely new one --
  # collect them and assert each is the known-benign kind.
  benign <- "monotonic"
  seen <- list()

  run_algo <- function(fn, feature) {
    ws <- character(0)
    res <- withCallingHandlers(
      try(do.call(fn, list(feature = feature, target = target)), silent = TRUE),
      warning = function(w) {
        ws <<- c(ws, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    )
    if (length(ws)) seen[[fn]] <<- ws
    res
  }

  for (fn in num_algos) {
    res <- run_algo(fn, num_feature)
    if (inherits(res, "try-error")) next
    check_common(res, fn)
  }

  for (fn in cat_algos) {
    res <- run_algo(fn, cat_feature)
    if (inherits(res, "try-error")) next
    check_common(res, fn)
  }

  unexpected <- Filter(
    function(ws) any(!grepl(benign, ws, ignore.case = TRUE)),
    seen
  )
  # A length test, not names(): when no algorithm warns at all, `seen` is an
  # empty list and Filter() returns an unnamed list whose names() is NULL.
  expect_true(
    length(unexpected) == 0L,
    info = paste(
      "unexpected warning(s) from:",
      paste(names(unexpected), collapse = ", ")
    )
  )
})

# ---------------------------------------------------------------------------
# obwoe_apply() / bake.step_obwoe(): category names are matched untrimmed
#
# The binning engines join the original category strings with the separator and
# add no padding, so the split pieces are already the categories byte for byte.
# Categories carrying leading or trailing whitespace -- a routine artifact of
# CHAR columns and of hand-maintained code tables -- must match their bin, not
# fall to bin = NA and woe = na_woe.
# ---------------------------------------------------------------------------
# Engine invariant behind untrimmed matching: no categorical algorithm pads
# around the separator, so the split pieces need no cleaning.
test_that("splitting a bin label recovers the categories byte for byte", {
  set.seed(4021)
  n <- 1200
  cats <- c("  padded  ", "plain", " lead", "trail ", "A B")
  feature <- sample(cats, n, replace = TRUE)
  target <- rbinom(n, 1, plogis(-0.4 + 0.9 * (feature %in% cats[1:2])))

  cat_algos <- grep("^ob_categorical_", getNamespaceExports("OptimalBinningWoE"),
    value = TRUE
  )
  cat_algos <- setdiff(cat_algos, "ob_categorical_jedi_mwoe")

  for (fn in cat_algos) {
    res <- try(
      do.call(fn, list(feature = feature, target = target, min_bins = 2, max_bins = 5)),
      silent = TRUE
    )
    if (inherits(res, "try-error")) next
    parts <- unlist(strsplit(res$bin, "%;%", fixed = TRUE))
    expect_setequal(parts, cats)
    expect_equal(length(parts), length(cats), info = fn)
  }
})

test_that("obwoe_apply() matches categories carrying whitespace", {
  set.seed(4022)
  n <- 1500
  cats <- c("  padded  ", "plain", " lead", "trail ", "\tTAB\t")
  df <- data.frame(
    g = sample(cats, n, replace = TRUE),
    stringsAsFactors = FALSE
  )
  df$target <- rbinom(n, 1, plogis(-0.4 + 0.9 * (df$g %in% cats[1:2])))

  model <- obwoe(df, target = "target", max_bins = 5)
  res <- model$results$g
  skip_if(!is.null(res$error), "binning failed on the constructed case")

  scored <- obwoe_apply(df, model)

  # No observation may be left unassigned ...
  expect_false(anyNA(scored$g_bin))
  # ... and the assignment must reproduce the fitted bin counts exactly
  expect_equal(
    as.integer(table(factor(scored$g_bin, levels = res$bin))),
    as.integer(res$count)
  )
  # ... with the WoE of the bin each row landed in
  expect_equal(scored$g_woe, res$woe[match(scored$g_bin, res$bin)], tolerance = 0)
})

test_that("bake.step_obwoe() matches categories carrying whitespace", {
  skip_if_not_installed("recipes")
  set.seed(4023)
  n <- 1500
  cats <- c("  padded  ", "plain", " lead", "trail ")
  df <- data.frame(
    g = sample(cats, n, replace = TRUE),
    stringsAsFactors = FALSE
  )
  df$target <- factor(rbinom(n, 1, plogis(-0.4 + 0.9 * (df$g %in% cats[1:2]))),
    levels = c(0, 1)
  )

  rec <- recipes::prep(
    step_obwoe(
      recipes::recipe(target ~ g, data = df),
      recipes::all_predictors(),
      outcome = "target", max_bins = 5, output = "both"
    ),
    training = df
  )
  fitted <- rec$steps[[1L]]$binning_results$g
  skip_if(is.null(fitted), "step produced no binning for the constructed case")

  baked <- recipes::bake(rec, new_data = df)

  # No observation may be left unassigned ...
  expect_false(anyNA(baked$g_bin))
  expect_true(all(baked$g_bin %in% fitted$bin))

  # ... and the bin each row landed in must actually contain that row's
  # category. The step stores a compact model without counts, so this is
  # checked directly against the bin labels.
  members <- strsplit(as.character(baked$g_bin), "%;%", fixed = TRUE)
  expect_true(all(mapply(function(cat, m) cat %in% m, df$g, members)))

  # The WoE must be the one attached to that bin
  expect_equal(
    baked$g_woe, fitted$woe[match(baked$g_bin, fitted$bin)],
    tolerance = 0
  )
})

# ---------------------------------------------------------------------------
# ob_numerical_ir: PAVA pools bins, not only fitted rates
#
# Pooling adjacent violators means those bins form ONE block, so the blocks are
# merged. This reproduces the isotonic fit exactly (the pooled rate of a block
# IS sum(count_pos)/sum(count) over it) while keeping count_pos/count_neg equal
# to the observations between the reported cutpoints, and the reported bins
# monotonic.
# ---------------------------------------------------------------------------
test_that("ob_numerical_ir reports the counts that fall between its cutpoints", {
  scenarios <- list(
    increasing = function(x) plogis(-0.5 + 1.0 * x),
    decreasing = function(x) plogis(-0.5 - 1.0 * x),
    u_shaped   = function(x) plogis(-1.0 + 1.2 * x^2),
    flat       = function(x) rep(0.3, length(x))
  )

  for (nm in names(scenarios)) {
    for (mb in c(2L, 3L, 5L)) {
      set.seed(4031)
      n <- 3000
      x <- rnorm(n)
      y <- rbinom(n, 1, scenarios[[nm]](x))

      res <- ob_numerical_ir(
        feature = x, target = y,
        min_bins = mb, max_bins = max(mb, 8L)
      )
      tag <- sprintf("%s/min_bins=%d", nm, mb)
      k <- length(res$bin)

      idx <- cut(x,
        breaks = c(-Inf, res$cutpoints, Inf), labels = FALSE,
        right = TRUE, include.lowest = TRUE
      )
      obs_count <- as.integer(table(factor(idx, levels = seq_len(k))))
      obs_pos <- as.integer(table(factor(idx[y == 1], levels = seq_len(k))))
      obs_neg <- as.integer(table(factor(idx[y == 0], levels = seq_len(k))))

      expect_equal(as.integer(res$count), obs_count, info = tag)
      expect_equal(as.integer(res$count_pos), obs_pos, info = tag)
      expect_equal(as.integer(res$count_neg), obs_neg, info = tag)

      # Totals are conserved: no event is lost or invented by rounding
      expect_equal(sum(res$count_pos), sum(y == 1L), info = tag)
      expect_equal(sum(res$count_neg), sum(y == 0L), info = tag)
    }
  }
})

test_that("ob_numerical_ir returns bins that are monotonic in the observed rate", {
  # An isotonic binner must deliver monotonicity in the data it reports, not
  # only in a fitted vector that never reaches the caller.
  for (seed in c(11L, 22L, 33L, 44L)) {
    set.seed(seed)
    n <- 2500
    x <- rnorm(n)
    # A deliberately non-monotone relationship: PAVA has real work to do
    y <- rbinom(n, 1, plogis(-1 + 0.8 * x + 0.7 * x^2))

    res <- ob_numerical_ir(feature = x, target = y, min_bins = 2, max_bins = 8)
    rate <- res$count_pos / res$count
    d <- diff(rate)

    expect_true(
      length(d) == 0L || all(d >= -1e-12) || all(d <= 1e-12),
      info = sprintf("seed=%d rates=%s", seed, paste(round(rate, 4), collapse = ", "))
    )
    # The WoE the caller receives must order the same way as those rates
    expect_equal(order(res$woe), order(rate), info = sprintf("seed=%d", seed))
  }
})

test_that("ob_numerical_ir leaves an already monotone feature untouched", {
  # Pooling is a no-op wherever PAVA has nothing to pool, so a well-behaved
  # feature keeps exactly its bins.
  set.seed(4032)
  n <- 4000
  x <- rnorm(n)
  y <- rbinom(n, 1, plogis(-0.5 + 1.2 * x))

  res <- ob_numerical_ir(feature = x, target = y, min_bins = 3, max_bins = 6)
  rate <- res$count_pos / res$count

  expect_gte(length(res$bin), 3L)
  expect_true(all(diff(rate) >= -1e-12) || all(diff(rate) <= 1e-12))
  expect_equal(as.integer(res$count), as.integer(res$count_pos + res$count_neg))
})

# ---------------------------------------------------------------------------
# obwoe_gains(): lift is computed per bin
#
# Each bin's lift is its event rate over the overall rate; a scalar ifelse()
# test would recycle the first bin's lift to every bin, in the gains table and
# in plot(type = "lift").
# ---------------------------------------------------------------------------
test_that("obwoe_gains() reports lift per bin, not the first bin's lift", {
  set.seed(5)
  n <- 5000
  score <- rnorm(n)
  target <- rbinom(n, 1, plogis(-1.5 + 1.2 * score))
  df <- data.frame(score = score, target = target)

  gains <- obwoe_gains(df,
    target = "target", feature = "score",
    use_column = "direct", n_groups = 5, sort_by = "bin"
  )
  tbl <- gains$table

  expect_equal(tbl$lift, tbl$pos_rate / mean(target))
  expect_gt(length(unique(round(tbl$lift, 6))), 1L)
  # lift is a ratio to the base rate, so the population-weighted mean is 1
  expect_equal(sum(tbl$lift * tbl$count) / sum(tbl$count), 1)
})

test_that("obwoe_gains() agrees with the C++ gains engine", {
  skip_if_no_german()
  df <- german_credit()
  # Unsmoothed WoE, the definition of the C++ gains engine.
  model <- obwoe(df,
    target = "target", feature = "duration", max_bins = 6,
    control = control.obwoe(woe_smoothing = 0)
  )
  res <- model$results$duration

  r_side <- obwoe_gains(model, feature = "duration", sort_by = "id")$table
  cpp_side <- obwoe_gains_score(list(
    id = res$id, bin = res$bin, count = res$count,
    count_pos = res$count_pos, count_neg = res$count_neg
  ))

  expect_equal(r_side$lift, cpp_side$lift, tolerance = 1e-12)
  expect_equal(r_side$woe, cpp_side$woe, tolerance = 1e-12)
  expect_equal(r_side$iv, cpp_side$iv, tolerance = 1e-12)
  expect_equal(r_side$ks, cpp_side$ks, tolerance = 1e-12)
})

# ---------------------------------------------------------------------------
# obwoe_gains(use_column = "woe", n_groups = k) keeps the IV
#
# When n_groups regroups the numeric WoE into quantile labels ("G01", "G02",
# ...), the WoE of each group comes from the data, not from as.numeric() on
# the labels, so it stays numeric and the total IV is positive.
# ---------------------------------------------------------------------------
test_that("obwoe_gains(use_column = 'woe', n_groups = k) keeps WoE numeric and IV > 0", {
  skip_if_no_german()
  df <- german_credit()
  model <- obwoe(df, target = "target", feature = "duration", max_bins = 6)
  scored <- obwoe_apply(df, model)

  gains <- suppressWarnings(obwoe_gains(scored,
    target = df$target, feature = "duration",
    use_column = "woe", n_groups = 5
  ))

  expect_false(anyNA(gains$table$woe))
  expect_true(is.numeric(gains$table$woe))
  expect_gt(gains$metrics$total_iv, 0)
})

# ---------------------------------------------------------------------------
# .dispatch_algorithm() checks registry$multinomial
#
# The registry carries a $multinomial flag (only "jedi"/"jedi_mwoe" support a
# multiclass target). A binary-only algorithm explicitly requested against a
# multinomial target is rejected up front by the R-level dispatcher, with a
# specific message and before any engine runs.
# ---------------------------------------------------------------------------
test_that("obwoe() rejects a binary-only algorithm against a multinomial target", {
  set.seed(1)
  n <- 500
  df <- data.frame(x = rnorm(n), y = sample(0:2, n, replace = TRUE))

  expect_warning(
    res <- obwoe(df, target = "y", feature = "x", algorithm = "mob"),
    "Binning failed for 1 feature\\(s\\): x \\(Algorithm 'mob' does not support a multinomial target\\)\\.",
    class = "obwoe_binning_failed"
  )
  expect_true(res$summary$error)
  expect_match(res$results$x$error, "does not support a multinomial target")

  # jedi_mwoe is the multinomial-capable universal algorithm and must still
  # work.
  res2 <- obwoe(df, target = "y", feature = "x", algorithm = "jedi_mwoe")
  expect_false(res2$summary$error)
})

# ---------------------------------------------------------------------------
# ob_categorical_mob()'s converged/iterations on the "few categories" path
#
# With ncat <= max_bins (one bin per category, sorted by WoE) `converged`
# comes from isMonotonic(bins). The bins are sorted by WoE ascending, so they
# are monotonic by construction: converged = TRUE, iterations = 0, and the
# woe column is monotonic.
# ---------------------------------------------------------------------------
test_that("ob_categorical_mob() with few categories reports converged honestly", {
  set.seed(1)
  n <- 500
  feature <- sample(letters[1:4], n, replace = TRUE)
  target <- rbinom(n, 1, 0.3)

  res <- ob_categorical_mob(feature = feature, target = target, min_bins = 2, max_bins = 6)

  expect_true(length(res$count) <= 4L) # fewer categories than max_bins
  expect_true(res$converged)
  expect_equal(res$iterations, 0L)
  expect_true(all(diff(res$woe) >= -1e-9)) # sorted ascending by construction
})

# ---------------------------------------------------------------------------
# .build_gains_table(): neg_rate has the same 0/0 guard as pos_rate
# ---------------------------------------------------------------------------
test_that(".build_gains_table()'s neg_rate is 0, not NaN, for an empty bin", {
  gt <- OptimalBinningWoE:::.build_gains_table(
    bins = c("a", "b", "c"),
    counts = c(10, 0, 5),
    pos_counts = c(4, 0, 2),
    neg_counts = c(6, 0, 3),
    woe = c(0.1, 0, -0.2),
    sort_by = "bin",
    id = 1:3
  )

  expect_false(any(is.nan(gt$neg_rate)))
  expect_equal(gt$neg_rate[gt$bin == "b"], 0)
})

# ---------------------------------------------------------------------------
# obwoe(): a missing target value is an error, not dropped silently.
# ---------------------------------------------------------------------------
test_that("obwoe() rejects a target with missing values", {
  set.seed(1)
  n <- 200
  df <- data.frame(x = rnorm(n), y = rbinom(n, 1, 0.3))
  df$y[c(3, 17)] <- NA

  expect_error(
    obwoe(df, target = "y", feature = "x"),
    "missing values"
  )
})

# ---------------------------------------------------------------------------
# min_bins / bin_cutoff bounds are the same in every numerical wrapper
# ---------------------------------------------------------------------------
test_that("min_bins and bin_cutoff bounds are uniform across numerical wrappers", {
  set.seed(1)
  n <- 300
  feature <- rnorm(n)
  target <- rbinom(n, 1, 0.3)

  # min_bins = 1 is rejected by mdlp and mrblp, as by every sibling
  # (ldb, mblp, mob, oslp, ubsd, udt).
  expect_error(
    ob_numerical_mdlp(feature = feature, target = target, min_bins = 1),
    "at least 2"
  )
  expect_error(
    ob_numerical_mrblp(feature = feature, target = target, min_bins = 1),
    "at least 2"
  )

  # bin_cutoff = 0 or 1 is rejected by ldb, as by every sibling.
  expect_error(
    ob_numerical_ldb(feature = feature, target = target, bin_cutoff = 0),
    "\\(0, 1\\)"
  )
  expect_error(
    ob_numerical_ldb(feature = feature, target = target, bin_cutoff = 1),
    "\\(0, 1\\)"
  )
})

# ---------------------------------------------------------------------------
# The missing-value token is "NA" in every categorical wrapper
#
# For identical data with missing values, every categorical wrapper, sketch
# and jedi_mwoe included, labels the missing category "NA".
# ---------------------------------------------------------------------------
test_that("the missing-value token is 'NA' for every categorical wrapper", {
  set.seed(1)
  n <- 500
  feature <- sample(c("a", "b", "c"), n, replace = TRUE)
  feature[1:20] <- NA
  target <- rbinom(n, 1, 0.3)

  res_sketch <- ob_categorical_sketch(feature = feature, target = target)
  expect_true(any(grepl("(^|%;%)NA($|%;%)", res_sketch$bin)))
  expect_false(any(grepl("N/A", res_sketch$bin, fixed = TRUE)))

  target2 <- as.integer(rbinom(n, 1, 0.3))
  res_jedi_mwoe <- ob_categorical_jedi_mwoe(feature = feature, target = target2)
  expect_true(any(grepl("(^|%;%)NA($|%;%)", res_jedi_mwoe$bin)))
  expect_false(any(grepl("N/A", res_jedi_mwoe$bin, fixed = TRUE)))
})

# ---------------------------------------------------------------------------
# The fitted object records its own control, and everything that needs the
# bin separator reads it from there instead of assuming "%;%".
#
# With a custom separator, obwoe_apply() maps every row to its fitted bin and
# the SQL splits "a||e||c" into the categories 'a', 'e', 'c', not into
# single characters.
# ---------------------------------------------------------------------------

make_custom_sep_model <- function(sep = "||", n = 900, seed = 9) {
  set.seed(seed)
  d <- data.frame(
    g = sample(c("a", "b", "c", "d", "e", "f"), n, replace = TRUE),
    target = rbinom(n, 1, 0.3),
    stringsAsFactors = FALSE
  )
  list(
    data = d,
    model = obwoe(d, target = "target", max_bins = 3,
                  control = control.obwoe(bin_separator = sep))
  )
}

test_that("obwoe() records the configuration it was fitted with", {
  fit <- make_custom_sep_model()
  m <- fit$model

  expect_true("control" %in% names(m))
  expect_equal(m$control$bin_separator, "||")
  expect_equal(m$max_bins, 3L)
  expect_true(!is.null(m$min_bins))
  expect_true(is.character(m$algorithm) && nzchar(m$algorithm))
})

test_that(".ob_bin_separator falls back to the default when the object has no control element", {
  # An object without a control element yields the package default separator,
  # not NULL or an error.
  legacy <- structure(list(results = list(), summary = NULL), class = "obwoe")
  expect_equal(.ob_bin_separator(legacy), "%;%")

  # A malformed control must not silently produce a non-scalar separator.
  broken <- structure(list(control = list(bin_separator = c("a", "b"))),
                      class = "obwoe")
  expect_equal(.ob_bin_separator(broken), "%;%")
})

test_that("obwoe_apply() honors a custom bin separator", {
  fit <- make_custom_sep_model()

  # The engine really did join categories with the custom separator.
  expect_true(any(grepl("||", fit$model$results$g$bin, fixed = TRUE)))

  sentinel <- -999
  applied <- obwoe_apply(fit$data, fit$model, na_woe = sentinel)

  # Every row must map to a fitted bin: labels are split on the recorded
  # separator, not on "%;%".
  expect_equal(sum(applied$g_woe == sentinel), 0L)
  # results$g is a list of per-bin vectors, not a data.frame, so the bin count
  # comes from the length of one of them.
  expect_equal(length(unique(applied$g_woe)), length(fit$model$results$g$bin))
})

test_that("obwoe_sql() emits whole categories under a custom separator", {
  fit <- make_custom_sep_model()
  sql <- paste(
    unlist(obwoe_sql(fit$model, output = "woe", style = "case",
                     bin_separator = fit$model$control$bin_separator)),
    collapse = "\n"
  )

  # The separator itself must never survive as a category literal.
  expect_false(grepl("'|'", sql, fixed = TRUE))
  # And the real categories must be there in full.
  expect_true(grepl("'a'", sql, fixed = TRUE))
  expect_true(grepl("'e'", sql, fixed = TRUE))
})

test_that("the default separator keeps working unchanged", {
  set.seed(11)
  d <- data.frame(
    g = sample(c("p", "q", "r", "s"), 600, replace = TRUE),
    target = rbinom(600, 1, 0.3),
    stringsAsFactors = FALSE
  )
  m <- obwoe(d, target = "target", max_bins = 3)

  expect_equal(.ob_bin_separator(m), "%;%")
  applied <- obwoe_apply(d, m, na_woe = -999)
  expect_equal(sum(applied$g_woe == -999), 0L)
})
