# Exported engines called with missing feature values warn once (class
# "obwoe_engine_na"), stating the count and what the engine does with them;
# the warning never changes the output.

engine_functions <- function() {
  ns <- getNamespaceExports("OptimalBinningWoE")
  sort(grep("^ob_(numerical|categorical)_", ns, value = TRUE))
}

engine_na_data <- function() {
  set.seed(31)
  n <- 600
  x <- rnorm(n)
  y <- rbinom(n, 1, plogis(x))
  v <- sample(c("a", "b", "c", "d"), n, TRUE)
  x_na <- x
  x_na[c(3, 50, 77)] <- c(NA, NaN, NA)
  v_na <- v
  v_na[c(5, 9)] <- NA
  list(x = x, x_na = x_na, v = v, v_na = v_na, y = y)
}

# Run an engine, recording its obwoe_engine_na warnings and muffling every
# warning (engine diagnostics are not under test here).
engine_run <- function(fn, feature, target) {
  caught <- list()
  out <- withCallingHandlers(
    get(fn, asNamespace("OptimalBinningWoE"))(feature = feature, target = target),
    obwoe_engine_na = function(w) caught[[length(caught) + 1L]] <<- w,
    warning = function(w) invokeRestart("muffleWarning")
  )
  list(out = out, caught = caught)
}

test_that("every exported engine warns once about missing feature values", {
  d <- engine_na_data()
  fns <- engine_functions()
  expect_length(fns, 39L)
  expect_identical(sum(startsWith(fns, "ob_numerical_")), 22L)
  for (fn in fns) {
    num <- startsWith(fn, "ob_numerical_")
    feat <- if (num) d$x_na else d$v_na
    r <- engine_run(fn, feat, d$y)
    expect_length(r$caught, 1L)
    w <- r$caught[[1L]]
    expect_s3_class(w, "obwoe_engine_na")
    expect_s3_class(w, "warning")
    expect_identical(w$n_missing, if (num) 3L else 2L, info = fn)
    action <- if (fn == "ob_numerical_udt") "bin" else if (num) "drop" else "level"
    expect_identical(w$action, action, info = fn)
    msg <- conditionMessage(w)
    expect_true(startsWith(msg, paste0(fn, "(): 'feature' has ")), info = fn)
    expect_match(msg, if (num) "has 3 missing value\\(s\\) \\(NA or NaN\\)" else "has 2 missing value\\(s\\);",
      info = fn
    )
    expect_match(msg, switch(action,
      drop = "this engine drops them",
      bin = "places them in a bin of their own, labeled \"NA\"",
      level = "treats them as a level labeled \"NA\""
    ), fixed = TRUE, info = fn)
    expect_match(msg, "Use obwoe() for a dedicated missing-value bin.", fixed = TRUE, info = fn)
  }
})

test_that("engines stay silent without missing values", {
  d <- engine_na_data()
  for (fn in engine_functions()) {
    feat <- if (startsWith(fn, "ob_numerical_")) d$x else d$v
    expect_length(engine_run(fn, feat, d$y)$caught, 0L)
  }
  # A factor without missing values is silent too.
  expect_length(engine_run("ob_categorical_jedi", factor(d$v), d$y)$caught, 0L)
})

test_that("the warning does not change the output and states what the engine does", {
  d <- engine_na_data()
  for (fn in engine_functions()) {
    num <- startsWith(fn, "ob_numerical_")
    feat <- if (num) d$x_na else d$v_na
    f <- get(fn, asNamespace("OptimalBinningWoE"))
    muffled <- withCallingHandlers(f(feature = feat, target = d$y),
      warning = function(w) invokeRestart("muffleWarning")
    )
    seen <- engine_run(fn, feat, d$y)
    expect_identical(muffled, seen$out, info = fn)
    if (fn == "ob_numerical_udt") {
      # Missing rows form the last bin, labeled "NA".
      k <- length(seen$out$bin)
      expect_identical(seen$out$bin[k], "NA")
      expect_equal(seen$out$count[k], 3)
      expect_equal(sum(seen$out$count), length(d$y))
    } else if (num) {
      # Dropped: the output equals the fit on the non-missing rows.
      ok <- !is.na(d$x_na)
      expect_identical(seen$out, engine_run(fn, d$x_na[ok], d$y[ok])$out, info = fn)
      expect_equal(sum(seen$out$count), sum(ok), info = fn)
    } else {
      # Treated as the level "NA": the output equals the fit with "NA" typed in.
      typed <- d$v_na
      typed[is.na(typed)] <- "NA"
      expect_identical(seen$out, engine_run(fn, typed, d$y)$out, info = fn)
      expect_equal(sum(seen$out$count), length(d$y), info = fn)
    }
  }
})

test_that("obwoe() never raises the engine warning", {
  d <- engine_na_data()
  df <- data.frame(x = d$x_na, v = d$v_na, y = d$y)
  # jedi_mwoe needs three classes.
  df3 <- df
  df3$y <- ifelse(df$y == 1L, 2L, rbinom(nrow(df), 1, 0.5))
  for (a in obwoe_algorithms(type = "all")$algorithm) {
    seen <- 0L
    withCallingHandlers(
      suppressMessages(obwoe(if (a == "jedi_mwoe") df3 else df, "y", algorithm = a)),
      obwoe_engine_na = function(w) seen <<- seen + 1L,
      warning = function(w) invokeRestart("muffleWarning")
    )
    expect_identical(seen, 0L, info = a)
  }
})
