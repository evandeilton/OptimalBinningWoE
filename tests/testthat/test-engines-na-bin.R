# Arquivo pesado: roda no CI e localmente (NOT_CRAN=true), mas não no CRAN,
# para manter o check do CRAN abaixo de 10 minutos no Windows.
skip_on_cran()

# The exported ob_numerical_*() and ob_categorical_*() functions give missing
# values a trailing bin labeled "NA": the engine bins the other rows, WoE and
# IV are recomputed with the package formula over all bins, and the engine's
# values move to woe_engine, iv_engine and total_iv_engine.

# credit_data: Income (381 NA) and Home (6 NA); event = "good". The
# multinomial engines get a three-class target built from Status and Records.
engna_data <- function() {
  data(credit_data, package = "modeldata", envir = environment())
  d <- credit_data
  list(
    income = d$Income,
    home = as.character(d$Home),
    y = as.integer(d$Status == "good"),
    y3 = ifelse(d$Status == "bad", 2L, ifelse(d$Records == "yes", 1L, 0L))
  )
}

engna_functions <- function() {
  sort(grep("^ob_(numerical|categorical)_",
    getNamespaceExports("OptimalBinningWoE"),
    value = TRUE
  ))
}

engna_fn <- function(name) get(name, envir = asNamespace("OptimalBinningWoE"))

# Run quietly; the engines' monotonicity notes are not under test.
engna_run <- function(name, x, y) {
  set.seed(1)
  suppressWarnings(engna_fn(name)(feature = x, target = y))
}

# Every per-bin field has one entry per bin, the missing-value bin included.
engna_expect_lengths <- function(res, info) {
  J <- length(res$bin)
  per_bin <- c(
    "id", "bin", "count", "count_pos", "count_neg", "event_rate", "divergence",
    "rate", "woe_se", "woe_lower", "woe_upper", "centroids", "bin_lower",
    "bin_upper", "woe_engine", "iv_engine", "is_na_bin"
  )
  for (f in intersect(per_bin, names(res))) {
    if (!is.matrix(res[[f]])) expect_length(res[[f]], J)
  }
  for (f in intersect(c("woe", "iv"), names(res))) {
    if (is.matrix(res[[f]])) expect_identical(nrow(res[[f]]), J) else expect_length(res[[f]], J)
  }
  for (f in intersect(c("class_counts", "class_rates", "woe_engine", "iv_engine"), names(res))) {
    if (is.matrix(res[[f]])) expect_identical(nrow(res[[f]]), J)
  }
  expect_identical(res$id, seq_len(J) + (res$id[1] - 1L), info = info)
  # Engine fields have no value for the missing rows.
  engine_fields <- c(
    "divergence", "rate", "woe_se", "woe_lower", "woe_upper", "centroids",
    "bin_lower", "bin_upper"
  )
  for (f in intersect(engine_fields, names(res))) {
    expect_true(is.na(res[[f]][J]), info = paste(info, f))
  }
  if (is.matrix(res$woe_engine)) {
    expect_true(all(is.na(res$woe_engine[J, ])), info = info)
  } else {
    expect_true(is.na(res$woe_engine[J]), info = info)
  }
}

engna_levels <- function(bins) {
  lapply(strsplit(as.character(bins), "%;%", fixed = TRUE), sort)
}

test_that("every exported engine appends an estimated NA bin on credit_data", {
  skip_if_not_installed("modeldata")
  d <- engna_data()
  fns <- engna_functions()
  expect_length(fns, 39L)
  for (fn in fns) {
    num <- grepl("^ob_numerical_", fn)
    x <- if (num) d$income else d$home
    y <- if (grepl("mwoe", fn)) d$y3 else d$y
    miss <- is.na(x)
    res <- engna_run(fn, x, y)
    ref <- engna_run(fn, x[!miss], y[!miss])
    part <- expect_na_bin(res, miss, y, info = fn)
    expect_equal(res$count[length(res$bin)], if (num) 381 else 6, info = fn)
    engna_expect_lengths(res, fn)
    # The engine part is the engine's run on the non-missing rows.
    expect_engine_part(res, ref, info = fn)
    if (is.matrix(ref$woe)) {
      expect_identical(res$woe_engine[seq_len(nrow(ref$woe)), , drop = FALSE], ref$woe, info = fn)
    } else {
      expect_identical(res$woe_engine[seq_along(ref$woe)], ref$woe, info = fn)
    }
    if (num) {
      expect_identical(res$cutpoints, ref$cutpoints, info = fn)
    } else {
      J <- length(res$bin)
      expect_identical(engna_levels(res$bin[-J]), engna_levels(ref$bin), info = fn)
      expect_false(any(vapply(engna_levels(res$bin[-J]), function(l) "NA" %in% l, TRUE)),
        info = fn
      )
    }
    # Without missing values the output carries no missing-value fields.
    expect_null(ref$is_na_bin, info = fn)
    expect_null(ref$woe_engine, info = fn)
  }
})

test_that("NaN is missing for numerical engines, and the level \"NA\" for categorical ones", {
  skip_if_not_installed("modeldata")
  d <- engna_data()
  x_num <- d$income
  x_num[which(!is.na(x_num))[1:7]] <- NaN
  x_cat <- d$home
  x_cat[which(!is.na(x_cat))[1:9]] <- "NA"
  for (fn in engna_functions()) {
    num <- grepl("^ob_numerical_", fn)
    y <- if (grepl("mwoe", fn)) d$y3 else d$y
    if (num) {
      res <- engna_run(fn, x_num, y)
      miss <- is.na(x_num)
      expect_equal(res$count[length(res$bin)], 388, info = fn)
    } else {
      expect_warning(
        res <- engna_fn(fn)(feature = x_cat, target = y),
        class = "obwoe_literal_na"
      )
      miss <- is.na(x_cat) | x_cat %in% "NA"
      expect_equal(res$count[length(res$bin)], 15, info = fn)
    }
    expect_na_bin(res, miss, y, info = fn)
    engna_expect_lengths(res, fn)
    expect_engine_part(res, engna_run(fn, (if (num) x_num else x_cat)[!miss], y[!miss]),
      info = fn
    )
  }
})

test_that("NA bins of one or two rows are estimated, never merged", {
  skip_if_not_installed("modeldata")
  d <- engna_data()
  ok <- !is.na(d$income) & !is.na(d$home)
  for (n_na in 1:2) {
    x_num <- d$income[ok]
    x_cat <- d$home[ok]
    y <- d$y[ok]
    y3 <- d$y3[ok]
    x_num[seq_len(n_na)] <- NA
    x_cat[seq_len(n_na)] <- NA
    for (fn in engna_functions()) {
      num <- grepl("^ob_numerical_", fn)
      x <- if (num) x_num else x_cat
      yy <- if (grepl("mwoe", fn)) y3 else y
      res <- engna_run(fn, x, yy)
      expect_equal(res$count[length(res$bin)], n_na, info = fn)
      expect_na_bin(res, is.na(x), yy, info = fn)
      expect_true(all(is.finite(res$woe)), info = fn)
    }
  }
})

test_that("the multinomial engines give the NA bin one-vs-rest WoE per class", {
  skip_if_not_installed("modeldata")
  d <- engna_data()
  for (fn in c("ob_numerical_jedi_mwoe", "ob_categorical_jedi_mwoe")) {
    x <- if (grepl("numerical", fn)) d$income else d$home
    miss <- is.na(x)
    res <- engna_run(fn, x, d$y3)
    J <- length(res$bin)
    expect_identical(dim(res$woe), c(J, 3L))
    expect_equal(unname(res$class_counts[J, ]), tabulate(d$y3[miss] + 1L, 3))
    B <- tabulate(d$y3 + 1L, 3)
    for (k in 1:3) {
      b <- res$class_counts[J, k]
      g <- sum(miss) - b
      woe <- log(((b + 0.5) / (B[k] + 0.5 * J)) / ((g + 0.5) / (length(d$y3) - B[k] + 0.5 * J)))
      expect_equal(unname(res$woe[J, k]), woe, tolerance = 1e-12, info = paste(fn, k))
    }
    expect_equal(unname(res$total_iv), unname(colSums(res$iv)), tolerance = 1e-12)
    expect_length(res$total_iv_engine, 3L)
  }
})

test_that("ob_numerical_udt bins missing values through the shared path", {
  skip_if_not_installed("modeldata")
  d <- engna_data()
  miss <- is.na(d$income)
  res <- ob_numerical_udt(d$income, d$y)
  ref <- ob_numerical_udt(d$income[!miss], d$y[!miss])
  expect_identical(res$cutpoints, ref$cutpoints)
  expect_identical(res$bin, c(ref$bin, "NA"))
  expect_identical(res$count, c(ref$count, 381L))
  expect_identical(res$woe_engine, c(ref$woe, NA_real_))
  expect_identical(c(res$gini, res$ks), c(ref$gini, ref$ks))
  expect_equal(res$woe[length(res$bin)], -1.21489, tolerance = 1e-5)
  expect_equal(res$total_iv, 0.3950846, tolerance = 1e-7)
})

test_that("scoring a fitted engine routes missing values to the NA bin", {
  skip_if_not_installed("modeldata")
  d <- engna_data()
  num <- ob_numerical_jedi(d$income, d$y)
  sc <- ob_apply_woe_num(num, c(NA, NaN, 50))
  expect_equal(sc$woe[1:2], rep(num$woe[length(num$bin)], 2), tolerance = 0)
  cat_fit <- ob_categorical_jedi(d$home, d$y)
  sc <- ob_apply_woe_cat(cat_fit, c(NA, "owner"))
  expect_equal(sc$woe[1], cat_fit$woe[length(cat_fit$bin)], tolerance = 0)
})

test_that("missing_values tokens and the trailing NA bin of ob_apply_woe_*()", {
  # Numerical: -999 is an ordinary value to the engine, in a bin of its own.
  set.seed(3)
  x <- c(runif(300, 0, 100), rep(-999, 30), rep(NA, 20))
  y <- c(rbinom(300, 1, 0.3), rbinom(30, 1, 0.8), rbinom(20, 1, 0.5))
  num <- suppressWarnings(ob_numerical_mob(x, y))
  J <- length(num$bin)
  expect_identical(num$bin[J], "NA")
  expect_equal(num$cutpoints[1], -999)
  # The default code sends -999 to the NA bin.
  dflt <- ob_apply_woe_num(num, c(-999, NA, 50))
  expect_equal(dflt$woe[1:2], rep(num$woe[J], 2), tolerance = 0)
  expect_identical(dflt$ismissing, c(1L, 1L, 0L))
  # No codes: -999 is scored in its interval, NA in the NA bin.
  none <- ob_apply_woe_num(num, c(-999, NA, 50), missing_values = numeric(0))
  expect_equal(none$woe[1], num$woe[1], tolerance = 0)
  expect_equal(none$woe[2], num$woe[J], tolerance = 0)
  expect_identical(none$idbin[1:2], c(num$id[1], num$id[J]))
  expect_identical(none$ismissing, c(0L, 1L, 0L))

  # Categorical: real levels "" and "Missing" next to true missing values.
  set.seed(4)
  g <- c(
    sample(c("A", "B", "C"), 300, TRUE), rep("", 40), rep("Missing", 40),
    rep(NA, 20)
  )
  y <- c(
    rbinom(300, 1, 0.3), rbinom(40, 1, 0.9), rbinom(40, 1, 0.1),
    rbinom(20, 1, 0.5)
  )
  ct <- suppressWarnings(ob_categorical_cm(g, y))
  J <- length(ct$bin)
  expect_identical(ct$bin[J], "NA")
  expect_true(ct$is_na_bin[J])
  first_token <- which(ct$bin %in% c("Missing", ""))[1]
  expect_lt(first_token, J)
  # The default tokens: NA takes the WoE of the first bin holding a token.
  dflt <- ob_apply_woe_cat(ct, c(NA, "", "Missing", "A"))
  expect_equal(dflt$woe[1], ct$woe[first_token], tolerance = 0)
  expect_false(isTRUE(all.equal(dflt$woe[1], ct$woe[J])))
  # missing_values = "NA": NA takes the NA bin, each real level its own bin.
  only_na <- ob_apply_woe_cat(ct, c(NA, "", "Missing", "A"), missing_values = "NA")
  expect_equal(only_na$woe[1], ct$woe[J], tolerance = 0)
  expect_equal(only_na$woe[2], ct$woe[ct$bin == ""], tolerance = 0)
  expect_equal(only_na$woe[3], ct$woe[ct$bin == "Missing"], tolerance = 0)
  expect_identical(only_na$ismissing, c(1L, 0L, 0L, 0L))
})

test_that("a whitespace-only input counts as the token \"\" in ob_apply_woe_cat()", {
  set.seed(1)
  x <- sample(c("A", "B", "C", "D"), 600, TRUE)
  x[1:40] <- NA
  y <- rbinom(600, 1, ifelse(x %in% c("A", "B"), 0.2, 0.5))
  # "" is not a fitted level: "  " goes to the NA bin, flagged as missing.
  fa <- ob_categorical_cm(x, y)
  J <- length(fa$bin)
  expect_false("" %in% unlist(.ob_split_categories(fa$bin, "%;%")))
  sa <- ob_apply_woe_cat(fa, c("  ", "", NA, " A "))
  expect_identical(sa$bin, c("NA", "NA", "NA", "A"))
  expect_equal(sa$woe[1:3], rep(fa$woe[J], 3), tolerance = 0)
  expect_identical(sa$ismissing, c(1L, 1L, 1L, 0L))
  # "" is a fitted level: "  " and "" go to the bin of "", still flagged.
  x2 <- x
  x2[41:120] <- ""
  fb <- ob_categorical_cm(x2, y)
  b_empty <- which(vapply(
    .ob_split_categories(fb$bin, "%;%"), function(p) "" %in% p, logical(1)
  ))
  expect_length(b_empty, 1L)
  sb <- ob_apply_woe_cat(fb, c("  ", ""))
  expect_equal(sb$woe, rep(fb$woe[b_empty], 2), tolerance = 0)
  expect_equal(sb$idbin, rep(fb$id[b_empty], 2), tolerance = 0)
  expect_identical(sb$ismissing, c(1L, 1L))
  # Without "" among the tokens the same inputs are a regular level.
  sn <- ob_apply_woe_cat(fb, c("  ", ""), missing_values = "NA")
  expect_equal(sn$woe, rep(fb$woe[b_empty], 2), tolerance = 0)
  expect_identical(sn$ismissing, c(0L, 0L))
})

test_that("conditions raised on the non-missing rows name the engine", {
  # Warnings of every engine called on data with NA, by the call they carry.
  set.seed(2)
  calls <- list()
  for (fn in engna_functions()) {
    num <- grepl("^ob_numerical_", fn)
    y <- if (grepl("mwoe", fn)) sample(0:2, 60, TRUE) else rbinom(60, 1, 0.4)
    x <- if (num) c(rnorm(58), NA, NA) else c(sample(letters[1:8], 58, TRUE), NA, NA)
    withCallingHandlers(engna_fn(fn)(feature = x, target = y),
      warning = function(w) {
        calls[[length(calls) + 1L]] <<- list(fn = fn, call = conditionCall(w))
        invokeRestart("muffleWarning")
      }
    )
  }
  fns <- vapply(calls, `[[`, character(1), "fn")
  expect_true(all(c("ob_numerical_ldb", "ob_numerical_mblp") %in% fns))
  for (k in seq_along(calls)) {
    expect_identical(calls[[k]]$call[[1]], as.name(calls[[k]]$fn), info = calls[[k]]$fn)
  }
})

test_that("engines without a total_iv gain one over all rows when NA is present", {
  set.seed(2)
  y2 <- rbinom(300, 1, 0.4)
  y3 <- sample(0:2, 300, TRUE)
  xn <- c(rnorm(290), rep(NA, 10))
  xc <- c(sample(letters[1:8], 290, TRUE), rep(NA, 10))
  bare <- c(
    "ob_categorical_fetb", "ob_numerical_fast_mdlp", "ob_numerical_fetb",
    "ob_numerical_jedi", "ob_numerical_jedi_mwoe"
  )
  for (fn in engna_functions()) {
    y <- if (grepl("mwoe", fn)) y3 else y2
    x <- if (grepl("^ob_numerical_", fn)) xn else xc
    obs <- engna_run(fn, x[1:290], y[1:290])
    expect_identical(is.null(obs$total_iv), fn %in% bare, info = fn)
    if (!fn %in% bare) next
    res <- engna_run(fn, x, y)
    if (is.matrix(res$iv)) {
      expect_equal(res$total_iv, colSums(res$iv), tolerance = 1e-14, info = fn)
      expect_equal(res$total_iv_engine, colSums(res$iv_engine, na.rm = TRUE),
        tolerance = 1e-14, info = fn
      )
    } else {
      expect_equal(res$total_iv, sum(res$iv), tolerance = 1e-14, info = fn)
      expect_equal(res$total_iv_engine, sum(res$iv_engine, na.rm = TRUE),
        tolerance = 1e-14, info = fn
      )
    }
  }
})

test_that("one observed level plus NA: one bin and the NA bin, or a clear error", {
  f <- c(rep("a", 20), rep(NA, 6))
  y <- c(rep(0:1, 10), 1, 0, 1, 1, 0, 1)
  # Engines that bin a single level return it and the NA bin.
  for (fn in c("ob_categorical_dp", "ob_categorical_jedi", "ob_categorical_orbe")) {
    r <- engna_run(fn, f, y)
    expect_identical(r$bin, c("a", "NA"), info = fn)
    expect_equal(r$count, c(20, 6), info = fn)
    expect_equal(r$count_pos, c(10, 4), info = fn)
  }
  # Engines that need two levels name the cause; NA is not a level.
  for (fn in c("ob_categorical_cm", "ob_categorical_dmiv", "ob_categorical_ivb")) {
    expect_error(engna_fn(fn)(feature = f, target = y),
      paste0(fn, " needs at least 2 distinct categories among the non-missing rows of 'feature'; found 1"),
      fixed = TRUE, info = fn
    )
    # The literal level "NA" is a missing value too.
    expect_error(
      suppressWarnings(engna_fn(fn)(feature = c(rep("a", 20), rep("NA", 6)), target = y)),
      "found 1. Missing values form a bin of their own",
      fixed = TRUE, info = fn
    )
  }
  # Two observed levels plus NA bin normally.
  f2 <- c(rep(c("a", "b"), 10), rep(NA, 6))
  r <- engna_run("ob_categorical_cm", f2, y)
  expect_identical(r$bin[length(r$bin)], "NA")
  expect_equal(sum(r$count), 26)
})

test_that("all-missing input, or non-missing rows of one class, is an error", {
  skip_if_not_installed("modeldata")
  for (fn in engna_functions()) {
    num <- grepl("^ob_numerical_", fn)
    y <- if (grepl("mwoe", fn)) rep(0:2, 10) else rep(0:1, 15)
    x_all <- if (num) rep(NA_real_, 30) else rep(NA_character_, 30)
    expect_error(engna_fn(fn)(feature = x_all, target = y),
      "Every value of 'feature' is missing",
      info = fn
    )
    # Every class-1 row is missing: the non-missing rows lack a class.
    x <- if (num) as.numeric(seq_along(y)) else rep(c("a", "b", "c"), 10)
    x[y == 1L] <- NA
    expect_error(engna_fn(fn)(feature = x, target = y), "target classes", info = fn)
  }
})
