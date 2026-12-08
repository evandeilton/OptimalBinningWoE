# Out-of-fold Information Value in obwoe_select().

# Held-out IV of one fold computed by hand for a feature whose bins are its
# levels plus a missing-value bin when the training fold has missing values;
# that bin has WoE 0 when it holds fewer than min_na rows.
hand_fold_iv <- function(x_tr, y_tr, x_te, y_te, a, min_na = 20) {
  key_tr <- ifelse(is.na(x_tr), "<NA>", as.character(x_tr))
  key_te <- ifelse(is.na(x_te), "<NA>", as.character(x_te))
  cells <- sort(unique(key_tr[key_tr != "<NA>"]))
  if (any(key_tr == "<NA>")) cells <- c(cells, "<NA>")
  J <- length(cells)
  b <- vapply(cells, function(k) sum(y_tr[key_tr == k] == 1), numeric(1))
  g <- vapply(cells, function(k) sum(y_tr[key_tr == k] == 0), numeric(1))
  woe_tr <- log(((b + a) / (sum(b) + a * J)) / ((g + a) / (sum(g) + a * J)))
  if (any(key_tr == "<NA>") && sum(key_tr == "<NA>") < min_na) woe_tr[J] <- 0
  # Held-out rows in no training bin: one extra cell with WoE 0.
  idx <- match(key_te, cells)
  if (anyNA(idx)) {
    idx[is.na(idx)] <- J + 1L
    woe_tr <- c(woe_tr, 0)
  }
  Jt <- length(woe_tr)
  bt <- tabulate(idx[y_te == 1], Jt)
  gt <- tabulate(idx[y_te == 0], Jt)
  p <- (bt + a) / (sum(bt) + a * Jt)
  q <- (gt + a) / (sum(gt) + a * Jt)
  sum((p - q) * woe_tr)
}

small_cat_data <- function() {
  set.seed(101)
  n <- 240
  x <- sample(c("a", "b"), n, replace = TRUE)
  y <- rbinom(n, 1, ifelse(x == "a", 0.15, 0.55))
  x[sample(n, 30)] <- NA
  # One missing value only: the fold holding it as held-out has no NA bin.
  z <- sample(c("u", "v"), n, replace = TRUE)
  y <- ifelse(z == "v" & runif(n) < 0.2, 1L, y)
  z[7] <- NA
  data.frame(x = x, z = z, y = as.integer(y), stringsAsFactors = FALSE)
}

test_that("iv_oof equals the held-out IV computed by hand", {
  d <- small_cat_data()
  for (a in c(0.5, 0.25)) {
    m <- obwoe(d, "y", c("x", "z"), control = control.obwoe(woe_smoothing = a))
    # Every fit keeps one bin per level, so the hand partition is the fitted one.
    expect_identical(m$results$x$bin, c("a", "b", "NA"))
    s <- obwoe_select(m, data = d, iv_folds = 3, seed = 7)
    crit <- attr(s, "obwoe_criteria")
    folds <- crit$fold_id
    expect_identical(sort(unique(folds)), 1:3)
    for (f in c("x", "z")) {
      by_hand <- vapply(1:3, function(i) {
        tr <- folds != i
        hand_fold_iv(d[[f]][tr], d$y[tr], d[[f]][!tr], d$y[!tr], a)
      }, numeric(1))
      expect_equal(unname(crit$iv_oof_by_fold[f, ]), by_hand, tolerance = 1e-12)
      expect_equal(s$iv_oof[s$feature == f], mean(by_hand), tolerance = 1e-12)
      expect_identical(s$iv_oof_folds[s$feature == f], 3L)
    }
    # z has one missing value: the fold holding it out has no NA bin.
    expect_identical(sum(is.na(d$z)), 1L)
    expect_equal(
      s$total_iv[s$feature == "x"], m$summary$total_iv[m$summary$feature == "x"],
      tolerance = 1e-15
    )
  }
  # iv_oof sits beside total_iv.
  nm <- names(s)
  expect_identical(nm[match("total_iv", nm) + 1:2], c("iv_oof", "iv_oof_folds"))
})

test_that("each fold refits with the stored settings and maps like obwoe_apply()", {
  skip_if_not_installed("modeldata")
  data(credit_data, package = "modeldata", envir = environment())
  cd <- credit_data[, c("Status", "Income", "Home", "Job", "Seniority")]
  ctrl <- control.obwoe(
    special_values = list(Income = c(100, 150)),
    woe_smoothing = 0.3, min_level_count = 30
  )
  m <- suppressMessages(suppressWarnings(obwoe(cd, "Status",
    c("Income", "Home", "Job", "Seniority"),
    algorithm = "mob", min_bins = 3, max_bins = 4, control = ctrl,
    event_level = "first"
  )))
  expect_identical(m$event_level, "bad")
  s <- suppressWarnings(obwoe_select(m, data = cd, iv_folds = 4, seed = 3))
  crit <- attr(s, "obwoe_criteria")
  folds <- crit$fold_id
  y <- as.integer(cd$Status == "bad")
  # Stratified folds: each fold holds floor or ceiling of n_c / 4 per class.
  for (cl in 0:1) {
    tab <- tabulate(folds[y == cl], 4)
    expect_true(max(tab) - min(tab) <= 1L)
  }
  feats <- c("Income", "Home", "Job", "Seniority")
  manual <- matrix(NA_real_, length(feats), 4, dimnames = list(feats, NULL))
  for (i in 1:4) {
    tr <- folds != i
    train <- cd[tr, feats]
    train$Status <- y[tr]
    mk <- suppressWarnings(obwoe(train, "Status", feats,
      algorithm = "mob", min_bins = 3, max_bins = 4, control = ctrl
    ))
    ap <- suppressWarnings(obwoe_apply(cd[!tr, feats], mk, keep_original = FALSE))
    for (f in feats) {
      r <- mk$results[[f]]
      idx <- match(ap[[paste0(f, "_bin")]], r$bin)
      w <- r$woe
      if (anyNA(idx)) {
        idx[is.na(idx)] <- length(w) + 1L
        w <- c(w, 0)
      }
      J <- length(w)
      yt <- y[!tr]
      p <- (tabulate(idx[yt == 1], J) + 0.3) / (sum(yt == 1) + 0.3 * J)
      q <- (tabulate(idx[yt == 0], J) + 0.3) / (sum(yt == 0) + 0.3 * J)
      manual[f, i] <- sum((p - q) * w)
    }
  }
  expect_equal(unname(crit$iv_oof_by_fold[feats, ]), unname(manual), tolerance = 1e-12)
  expect_equal(s$iv_oof[match(feats, s$feature)], unname(rowMeans(manual)),
    tolerance = 1e-12
  )
})

test_that("iv_oof is near zero for a pure-noise high-cardinality feature", {
  set.seed(5)
  hn <- data.frame(
    x = factor(sample(sprintf("L%04d", 1:2000), 5000, TRUE)),
    y = rbinom(5000, 1, 0.3)
  )
  m <- suppressWarnings(obwoe(hn, "y", "x",
    algorithm = "cm",
    control = control.obwoe(min_level_count = 0)
  ))
  s <- obwoe_select(m, data = hn, iv_folds = 5, seed = 1)
  expect_gt(s$total_iv, 1)
  expect_lt(s$iv_oof, 0.05)
  expect_identical(s$iv_oof_folds, 5L)
  # Screening on the held-out IV rejects it as unpredictive, in-sample as
  # suspicious.
  expect_identical(s$reason, "IV_SUSPICIOUS")
  so <- obwoe_select(m, data = hn, iv_folds = 5, seed = 1, iv_use = "oof")
  expect_identical(so$reason, "IV_BELOW_MIN")
  expect_match(so$reason_desc, "Out-of-fold Information Value below")
  expect_identical(so$iv_oof, s$iv_oof)
})

test_that("iv_oof on German credit duration is positive and below total_iv", {
  skip_if_no_german()
  gc <- german_credit()
  m <- suppressWarnings(obwoe(gc, "target", c("duration", "age")))
  s <- obwoe_select(m, data = gc, iv_folds = 5, seed = 1)
  dur <- s[s$feature == "duration", ]
  expect_gt(dur$iv_oof, 0)
  expect_lt(dur$iv_oof, dur$total_iv)

  # Screening with iv_use = "oof": the thresholds apply to iv_oof.
  thr <- (dur$iv_oof + dur$total_iv) / 2
  si <- obwoe_select(m, data = gc, iv_folds = 5, seed = 1, iv_min = thr)
  so <- obwoe_select(m,
    data = gc, iv_folds = 5, seed = 1, iv_min = thr,
    iv_use = "oof"
  )
  expect_true(si$selected[si$feature == "duration"])
  expect_false(so$selected[so$feature == "duration"])
  expect_identical(so$reason[so$feature == "duration"], "IV_BELOW_MIN")
  # The "iv" ranking follows the IV in use.
  sr <- obwoe_select(m,
    data = gc, iv_folds = 5, seed = 1, iv_use = "oof",
    iv_min = 0, iv_max = Inf, require_monotonic = "none",
    allow_degenerate = TRUE
  )
  expect_identical(
    sr$rank[order(sr$feature)],
    as.integer(rank(-sr$iv_oof[order(sr$feature)]))
  )
  expect_identical(attr(sr, "obwoe_criteria")$iv_use, "oof")

  # Bin-level detail repeats the feature's iv_oof on every bin.
  full <- obwoe_select(m, detail = "full", data = gc, iv_folds = 5, seed = 1)
  for (f in c("duration", "age")) {
    expect_true(all(full$iv_oof[full$feature == f] == s$iv_oof[s$feature == f]))
  }
})

test_that("the seed makes iv_oof reproducible and leaves the RNG state alone", {
  skip_if_no_german()
  gc <- german_credit()
  m <- suppressWarnings(obwoe(gc, "target", c("duration", "purpose")))
  set.seed(2024)
  before <- .Random.seed
  s1 <- obwoe_select(m, data = gc, iv_folds = 4, seed = 9)
  expect_identical(.Random.seed, before)
  s2 <- obwoe_select(m, data = gc, iv_folds = 4, seed = 9)
  expect_identical(s1$iv_oof, s2$iv_oof)
  expect_identical(
    attr(s1, "obwoe_criteria")$fold_id,
    attr(s2, "obwoe_criteria")$fold_id
  )
  s3 <- obwoe_select(m, data = gc, iv_folds = 4, seed = 10)
  expect_false(identical(
    attr(s1, "obwoe_criteria")$fold_id,
    attr(s3, "obwoe_criteria")$fold_id
  ))
  # Without a seed the folds come from the session stream.
  set.seed(9)
  s4 <- obwoe_select(m, data = gc, iv_folds = 4)
  expect_identical(s4$iv_oof, s1$iv_oof)
  # Without iv_folds the output has no out-of-fold columns.
  expect_false("iv_oof" %in% names(obwoe_select(m)))
})

test_that("a fold where the binning fails is left out with a warning", {
  set.seed(31)
  n <- 300
  d <- data.frame(w = rnorm(n), y = rbinom(n, 1, 0.3))
  d$w <- d$w + d$y
  # The folds depend only on the target and the seed.
  m0 <- obwoe(d, "y", "w")
  folds <- attr(obwoe_select(m0, data = d, iv_folds = 3, seed = 4),
    "obwoe_criteria")$fold_id
  # x is observed only in fold 1: the refit without fold 1 has no values.
  d$x <- ifelse(folds == 1L, d$w, NA_real_)
  m <- suppressWarnings(obwoe(d, "y", c("w", "x")))
  expect_false(m$summary$error[m$summary$feature == "x"])
  expect_warning(
    s <- obwoe_select(m, data = d, iv_folds = 3, seed = 4),
    "failed in some of the 3 folds for: x \\(1\\)"
  )
  crit <- attr(s, "obwoe_criteria")
  expect_identical(crit$fold_id, folds)
  expect_true(is.na(crit$iv_oof_by_fold["x", 1]))
  expect_identical(s$iv_oof_folds[s$feature == "x"], 2L)
  expect_equal(s$iv_oof[s$feature == "x"],
    mean(crit$iv_oof_by_fold["x", 2:3]),
    tolerance = 1e-15
  )
  expect_identical(s$iv_oof_folds[s$feature == "w"], 3L)
})

test_that("out-of-fold IV arguments are validated", {
  set.seed(3)
  d <- data.frame(x = rnorm(60), y = c(rep(1L, 3), rep(0L, 57)))
  m <- suppressWarnings(obwoe(d, "y", "x"))
  expect_error(obwoe_select(m, iv_folds = 3), "'data' is required")
  for (bad in list(1, 2.5, Inf, NA_real_, 1e10, c(2, 3), "3")) {
    expect_error(
      obwoe_select(m, data = d, iv_folds = bad),
      "'iv_folds' must be NULL or a single whole number >= 2"
    )
  }
  for (bad in list(1.5, Inf, NA_real_, 1e10, c(1, 2), "a")) {
    expect_error(
      obwoe_select(m, data = d, iv_folds = 2, seed = bad),
      "'seed' must be NULL or a single whole number"
    )
  }
  expect_error(obwoe_select(m, data = as.list(d), iv_folds = 2), "data.frame")
  expect_error(obwoe_select(m, data = d["x"], iv_folds = 2), "not found in 'data': y")
  expect_error(obwoe_select(m, iv_use = "oof"), "requires 'iv_folds'")
  # Three events: at most three folds.
  expect_error(
    obwoe_select(m, data = d, iv_folds = 4, seed = 1),
    "'iv_folds' \\(4\\) exceeds the number of rows of the minority class \\(3\\)"
  )
  s <- suppressWarnings(obwoe_select(m, data = d, iv_folds = 3, seed = 1))
  expect_identical(s$iv_oof_folds, 3L)
  d_na <- d
  d_na$y[2] <- NA
  expect_error(obwoe_select(m, data = d_na, iv_folds = 2), "missing value")
  # Multinomial models are not supported.
  ir <- iris
  ir$cls <- as.integer(ir$Species) - 1L
  mm <- suppressWarnings(obwoe(ir, "cls", "Sepal.Length", algorithm = "jedi_mwoe"))
  expect_error(
    obwoe_select(mm, data = ir, iv_folds = 3),
    "supports binary targets only"
  )
})

test_that("special codes of a feature that failed in the full fit do not stop the refits", {
  skip_if_no_german()
  gc <- german_credit()
  gc$allna <- NA_real_
  gc$sp <- ifelse(gc$age > 60, -1, gc$age)
  ctrl <- control.obwoe(special_values = list(sp = -1, allna = -1))
  m <- suppressWarnings(obwoe(gc, "target", c("duration", "sp", "allna"),
    control = ctrl
  ))
  expect_identical(m$summary$error, c(FALSE, FALSE, TRUE))
  expect_silent(s <- obwoe_select(m, data = gc, iv_folds = 3, seed = 1))
  s <- s[match(c("duration", "sp", "allna"), s$feature), ]
  expect_identical(s$iv_oof_folds, c(3L, 3L, 0L))
  expect_true(all(is.finite(s$iv_oof[1:2])))
  expect_true(is.na(s$iv_oof[3]))
  # Each fold refit uses sp's special code, as a refit by hand does.
  crit <- attr(s, "obwoe_criteria")
  folds <- crit$fold_id
  tr <- folds != 1L
  train <- gc[tr, c("duration", "sp")]
  train$target <- gc$target[tr]
  mk <- obwoe(train, "target", c("duration", "sp"),
    control = control.obwoe(special_values = list(sp = -1))
  )
  expect_true(any(mk$results$sp$is_special_bin))
  ap <- obwoe_apply(gc[!tr, c("duration", "sp")], mk, keep_original = FALSE)
  r <- mk$results$sp
  idx <- match(ap$sp_bin, r$bin)
  expect_false(anyNA(idx))
  yt <- gc$target[!tr]
  J <- length(r$woe)
  p <- (tabulate(idx[yt == 1], J) + 0.5) / (sum(yt == 1) + 0.5 * J)
  q <- (tabulate(idx[yt == 0], J) + 0.5) / (sum(yt == 0) + 0.5 * J)
  expect_equal(crit$iv_oof_by_fold["sp", 1], sum((p - q) * r$woe),
    tolerance = 1e-12
  )
})

test_that("a refit that stops is named in the warning", {
  skip_if_no_german()
  gc <- german_credit()
  m <- suppressWarnings(obwoe(gc, "target", c("duration", "age")))
  testthat::local_mocked_bindings(
    obwoe = function(...) stop("engine unavailable."),
    .package = "OptimalBinningWoE"
  )
  expect_warning(
    s <- obwoe_select(m, data = gc, iv_folds = 2, seed = 1),
    paste0(
      "failed in some of the 2 folds for: duration \\(2\\), age \\(2\\)\\. ",
      ".*Fold 1 stopped: engine unavailable\\. Fold 2 stopped: engine unavailable\\."
    )
  )
  expect_identical(s$iv_oof_folds, c(0L, 0L))
  expect_true(all(is.na(s$iv_oof)))
})
