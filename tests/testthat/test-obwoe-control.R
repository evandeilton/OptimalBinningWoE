# Arquivo pesado: roda no CI e localmente (NOT_CRAN=true), mas não no CRAN,
# para manter o check do CRAN abaixo de 10 minutos no Windows.
skip_on_cran()

# control.obwoe() validation, monotonic_trend and algorithm_args.

# The fits below are not about bin sizes: obwoe() runs without the
# binning-constraints warning, every other warning stays visible.
obwoe <- function(...) quiet_constraints(OptimalBinningWoE::obwoe(...))

# U-shaped event rate: no monotone partition describes it.
u_shaped <- function() {
  set.seed(11)
  x <- rnorm(5000)
  y <- rbinom(5000, 1, plogis(-1.5 + 1.2 * x^2))
  data.frame(x = x, y = y)
}

# Direct engine call with the arguments obwoe() passes at its defaults
# (min_bins = 2, max_bins = 7, control.obwoe()), plus `extra`.
direct_engine <- function(algo, type, x, y, extra = list(), max_bins = 7L) {
  fn <- get(paste0(
    if (type == "numerical") "ob_numerical_" else "ob_categorical_", algo
  ), envir = asNamespace("OptimalBinningWoE"))
  args <- list(
    target = y,
    feature = if (type == "numerical") as.numeric(x) else as.character(x),
    min_bins = 2L, max_bins = max_bins, bin_cutoff = 0.05,
    max_n_prebins = 20L, convergence_threshold = 1e-6,
    max_iterations = 1000L, bin_separator = "%;%"
  )
  args <- args[names(args) %in% names(formals(fn))]
  args[names(extra)] <- extra
  do.call(fn, args)
}

# ---------------------------------------------------------------------------
# control.obwoe()
# ---------------------------------------------------------------------------

test_that("control.obwoe() rejects unknown arguments", {
  expect_error(control.obwoe(foo_bar = 3), "foo_bar")
  expect_error(
    control.obwoe(foo_bar = 3),
    "Unknown control.obwoe\\(\\) argument\\(s\\): foo_bar\\. Pass engine-specific arguments through obwoe\\(algorithm_args = list\\(\\.\\.\\.\\)\\)\\."
  )
  expect_error(control.obwoe(foo = 1, bar = 2), "foo, bar")
  # An unknown argument next to a valid one is an error too.
  expect_error(
    names(control.obwoe(monotonic_trend = "none", foo_bar = 3)),
    "foo_bar"
  )
  expect_error(
    control.obwoe(0.05, 20, 1e-6, 1000, "%;%", FALSE, "engine", 0.5, 20L, FALSE, NULL, 99),
    "<unnamed>"
  )
})

test_that("control.obwoe() matches argument names exactly", {
  msg <- "Unknown control.obwoe\\(\\) argument\\(s\\): %s\\."
  expect_error(control.obwoe(bin_cut = 0.1), sprintf(msg, "bin_cut"))
  expect_error(control.obwoe(mono = "none"), sprintf(msg, "mono"))
  expect_error(control.obwoe(woe = 0, min_level = 5), sprintf(msg, "woe, min_level"))
  expect_error(do.call(control.obwoe, list(bin_cut = 0.1)), sprintf(msg, "bin_cut"))
  expect_error(control.obwoe(foo = 1, 0.1), sprintf(msg, "foo"))

  # Plain-list control in obwoe().
  u <- u_shaped()
  expect_error(obwoe(u, "y", "x", control = list(bin_cut = 0.1)), sprintf(msg, "bin_cut"))
  expect_error(obwoe(u, "y", "x", control = list(mono = "none")), sprintf(msg, "mono"))

  # Positional and exact names keep working.
  ct <- control.obwoe(0.1, 30)
  expect_identical(ct$bin_cutoff, 0.1)
  expect_identical(ct$max_n_prebins, 30L)
  ct2 <- do.call(control.obwoe, list(0.1, max_n_prebins = 30, monotonic_trend = "none"))
  expect_identical(ct2$max_n_prebins, 30L)
  expect_identical(ct2$monotonic_trend, "none")
})

test_that("control.obwoe() defaults and stored values", {
  ct <- control.obwoe()
  expect_identical(
    names(ct),
    c(
      "bin_cutoff", "max_n_prebins", "convergence_threshold",
      "max_iterations", "bin_separator", "verbose", "monotonic_trend",
      "woe_smoothing", "min_level_count", "enforce_constraints",
      "special_values"
    )
  )
  expect_identical(ct$bin_cutoff, 0.05)
  expect_identical(ct$max_n_prebins, 20L)
  expect_identical(ct$convergence_threshold, 1e-6)
  expect_identical(ct$max_iterations, 1000L)
  expect_identical(ct$bin_separator, "%;%")
  expect_identical(ct$verbose, FALSE)
  expect_identical(ct$monotonic_trend, "engine")
  expect_identical(ct$woe_smoothing, 0.5)
  expect_identical(ct$min_level_count, 20L)
  expect_identical(ct$enforce_constraints, FALSE)
  expect_null(ct$special_values)

  ct2 <- control.obwoe(
    max_n_prebins = 30, max_iterations = 50, min_level_count = 0,
    woe_smoothing = 0, enforce_constraints = TRUE, monotonic_trend = "valley"
  )
  expect_identical(ct2$max_n_prebins, 30L)
  expect_identical(ct2$max_iterations, 50L)
  expect_identical(ct2$min_level_count, 0L)
  expect_identical(ct2$woe_smoothing, 0)
  expect_identical(ct2$enforce_constraints, TRUE)
  expect_identical(ct2$monotonic_trend, "valley")
  for (tr in c("engine", "auto", "ascending", "descending", "none", "peak", "valley")) {
    expect_identical(control.obwoe(monotonic_trend = tr)$monotonic_trend, tr)
  }
})

test_that("control.obwoe() validates every argument", {
  bad <- list(
    bin_cutoff = list(0, 1, -0.1, NA_real_, Inf, "0.05", c(0.05, 0.1), NULL),
    max_n_prebins = list(1, 2.5, NA_real_, Inf, "20", c(10, 20), -5),
    convergence_threshold = list(0, -1e-6, NA_real_, Inf, "1e-6", c(1e-6, 1e-7)),
    max_iterations = list(0, 1.5, NA_real_, Inf, "1000", c(10, 20)),
    bin_separator = list("", NA_character_, 1, c("a", "b"), character(0)),
    verbose = list(NA, "yes", 1, c(TRUE, FALSE)),
    monotonic_trend = list("up", NA_character_, c("auto", "none"), 1, "Auto", "auto_unimodal"),
    woe_smoothing = list(-0.1, -1, NA_real_, Inf, NaN, "0.5", c(0, 1)),
    min_level_count = list(-1, 2.5, NA_real_, Inf, "20", c(5, 10)),
    enforce_constraints = list(NA, 1, "TRUE", c(TRUE, FALSE))
  )
  for (arg in names(bad)) {
    for (val in bad[[arg]]) {
      args <- stats::setNames(list(val), arg)
      expect_error(do.call(control.obwoe, args), arg,
        info = paste(arg, "=", deparse(val))
      )
    }
  }
  expect_error(control.obwoe(bin_cutoff = 1), "between 0 and 1")
  expect_error(control.obwoe(woe_smoothing = -0.5), "'woe_smoothing' must be >= 0")
  expect_error(control.obwoe(min_level_count = -1), "whole number >= 0")
  expect_error(control.obwoe(max_n_prebins = 1), "whole number >= 2")
  expect_error(control.obwoe(monotonic_trend = "up"), "\"peak\", \"valley\"")
})

test_that("obwoe() accepts a plain-list control and validates it", {
  gc <- german_credit()
  skip_if(is.null(gc))
  a <- obwoe(gc, "target", "duration", control = list(bin_cutoff = 0.03))
  b <- obwoe(gc, "target", "duration", control = control.obwoe(bin_cutoff = 0.03))
  expect_identical(a$results$duration$cutpoints, b$results$duration$cutpoints)
  expect_identical(a$control, b$control)
  expect_identical(a$control$monotonic_trend, "engine")
  expect_identical(a$control$woe_smoothing, 0.5)

  expect_error(obwoe(gc, "target", "duration", control = list(foo_bar = 1)), "foo_bar")
  expect_error(obwoe(gc, "target", "duration", control = list(bin_cutoff = 2)), "between 0 and 1")
  expect_error(obwoe(gc, "target", "duration", control = "x"), "control.obwoe")

  d1 <- obwoe(gc, "target", "amount", algorithm = "dp", control = list(monotonic_trend = "none"))
  d2 <- obwoe(gc, "target", "amount", algorithm = "dp", control = control.obwoe(monotonic_trend = "none"))
  expect_identical(d1$results$amount$cutpoints, d2$results$amount$cutpoints)
})

test_that("a control lacking the trend, smoothing, pooling and enforcement fields uses the defaults", {
  gc <- german_credit()
  skip_if(is.null(gc))
  old <- structure(list(
    bin_cutoff = 0.05, max_n_prebins = 20L, convergence_threshold = 1e-6,
    max_iterations = 1000L, bin_separator = "%;%", verbose = FALSE
  ), class = "obwoe_control")
  get_val <- OptimalBinningWoE:::.ob_control_value
  expect_identical(get_val(old, "monotonic_trend"), "engine")
  expect_identical(get_val(old, "woe_smoothing"), 0.5)
  expect_identical(get_val(old, "min_level_count"), 20L)
  expect_identical(get_val(old, "enforce_constraints"), FALSE)
  expect_identical(get_val(NULL, "monotonic_trend"), "engine")

  f_old <- obwoe(gc, "target", c("duration", "purpose"), control = old)
  f_new <- obwoe(gc, "target", c("duration", "purpose"))
  expect_identical(f_old$control, f_new$control)
  expect_identical(f_old$results$duration$cutpoints, f_new$results$duration$cutpoints)
  expect_identical(f_old$results$purpose$bin, f_new$results$purpose$bin)

  # A fitted object whose stored control lacks those fields applies the same.
  f_strip <- f_new
  f_strip$control <- old
  expect_identical(
    obwoe_apply(gc, f_strip, keep_original = FALSE),
    obwoe_apply(gc, f_new, keep_original = FALSE)
  )
})

# ---------------------------------------------------------------------------
# monotonic_trend
# ---------------------------------------------------------------------------

test_that("the monotonic map names real engine arguments and accepted values", {
  map <- OptimalBinningWoE:::.ob_monotonic_map()
  expect_identical(names(map$numerical), c(
    "bb", "dmiv", "dp", "ewb", "fast_mdlp", "ir", "kmb", "ldb", "lpdb",
    "mblp", "orbe", "sketch", "udt"
  ))
  expect_identical(names(map$categorical), "dp")

  expected <- list(
    bb = c(auto = TRUE, none = FALSE),
    dmiv = c(auto = TRUE, none = FALSE),
    ewb = c(auto = TRUE, none = FALSE),
    fast_mdlp = c(auto = TRUE, none = FALSE),
    kmb = c(auto = TRUE, none = FALSE),
    ldb = c(auto = TRUE, none = FALSE),
    lpdb = c(auto = TRUE, none = FALSE),
    sketch = c(auto = TRUE, none = FALSE),
    ir = c(auto = TRUE, ascending = FALSE)
  )
  for (a in names(expected)) {
    expect_identical(unlist(map$numerical[[a]]$values), expected[[a]], info = a)
  }
  expect_identical(
    unlist(map$numerical$mblp$values),
    c(auto = 0L, ascending = 1L, descending = -1L)
  )
  expect_identical(
    unlist(map$numerical$udt$values),
    c(auto = "auto", ascending = "increasing", descending = "decreasing", none = "none")
  )
  expect_identical(
    unlist(map$numerical$orbe$values),
    c(
      auto = "auto", ascending = "ascending", descending = "descending",
      none = "none", peak = "peak", valley = "valley"
    )
  )
  dp_vals <- c(auto = "auto", ascending = "ascending", descending = "descending", none = "none")
  expect_identical(unlist(map$numerical$dp$values), dp_vals)
  expect_identical(unlist(map$categorical$dp$values), dp_vals)

  # Every argument is a formal of its engine, and the engine default is the
  # value of "auto" for every engine except udt (whose default is "none").
  for (type in names(map)) {
    for (a in names(map[[type]])) {
      fn <- OptimalBinningWoE:::.ob_engine_function(a, type)
      arg <- map[[type]][[a]]$argument
      expect_true(arg %in% names(formals(fn)), info = paste(type, a))
      dflt <- eval(formals(fn)[[arg]])[1L]
      target_val <- if (a == "udt") "none" else "auto"
      expect_true(dflt == map[[type]][[a]]$values[[target_val]], info = paste(type, a))
    }
  }
  # dp numerical declares its choices in the formals.
  expect_setequal(
    eval(formals(ob_numerical_dp)$monotonic_trend),
    unname(dp_vals)
  )
})

test_that("an engine that cannot honor a trend is an error, never a substitute", {
  reg <- names(OptimalBinningWoE:::.get_algorithm_registry())
  map <- OptimalBinningWoE:::.ob_monotonic_map()
  mono_args <- OptimalBinningWoE:::.ob_monotonic_args
  trends <- c("auto", "ascending", "descending", "none", "peak", "valley")
  for (a in reg) {
    for (type in OptimalBinningWoE:::.ob_algorithm_types(a)) {
      expect_identical(mono_args(a, type, "engine"), list())
      for (tr in trends) {
        v <- map[[type]][[a]]$values[[tr]]
        if (is.null(v)) {
          expect_error(mono_args(a, type, tr), "cannot honor", info = paste(a, type, tr))
        } else {
          expect_identical(
            mono_args(a, type, tr),
            stats::setNames(list(v), map[[type]][[a]]$argument)
          )
        }
      }
    }
  }

  u <- u_shaped()
  expect_error(
    obwoe(u, "y", "x", algorithm = "jedi", control = control.obwoe(monotonic_trend = "none")),
    "cannot honor"
  )
  expect_error(
    obwoe(u, "y", "x", algorithm = "jedi", control = control.obwoe(monotonic_trend = "none")),
    paste0(
      "Algorithm 'jedi' \\(numerical\\) cannot honor monotonic_trend = 'none'\\. ",
      "Engines that can: bb \\(numerical\\), dmiv \\(numerical\\), ",
      "dp \\(numerical, categorical\\), ewb"
    )
  )
  expect_error(
    obwoe(u, "y", "x", algorithm = "dp", control = control.obwoe(monotonic_trend = "peak")),
    "Engines that can: orbe \\(numerical\\)\\.$"
  )
  expect_error(
    obwoe(u, "y", "x", algorithm = "ir", control = control.obwoe(monotonic_trend = "none")),
    "Algorithm 'ir' \\(numerical\\) cannot honor monotonic_trend = 'none'"
  )
  # The check runs per call, for every feature type present.
  mixed <- data.frame(x = u$x, g = ifelse(u$x > 0, "a", "b"), y = u$y)
  expect_error(
    obwoe(mixed, "y", algorithm = "orbe", control = control.obwoe(monotonic_trend = "none")),
    "'orbe' \\(categorical\\) cannot honor"
  )
  # Multinomial engine: only "engine".
  mn <- data.frame(x = u$x, y = rep(0:2, length.out = nrow(u)))
  expect_error(
    obwoe(mn, "y", "x", control = control.obwoe(monotonic_trend = "auto")),
    "'jedi_mwoe' \\(numerical\\) cannot honor"
  )
})

test_that("orbe through obwoe() honors 'none' and 'valley' like the direct call", {
  u <- u_shaped()
  for (tr in c("none", "valley")) {
    direct <- ob_numerical_orbe(u$x, u$y, monotonic_trend = tr, max_bins = 7)
    # The direct call keeps orbe's own max_n_prebins = 200.
    via <- obwoe(u, "y", "x",
      algorithm = "orbe", max_bins = 7,
      control = control.obwoe(monotonic_trend = tr, max_n_prebins = 200)
    )
    expect_identical(via$results$x$cutpoints, direct$cutpoints, info = tr)
    expect_identical(via$summary$n_bins, 7L, info = tr)
    expect_length(direct$woe, 7L)

    # At obwoe()'s default control (max_n_prebins = 20).
    direct20 <- ob_numerical_orbe(u$x, u$y,
      monotonic_trend = tr, max_bins = 7,
      max_n_prebins = 20
    )
    via20 <- obwoe(u, "y", "x",
      algorithm = "orbe",
      control = control.obwoe(monotonic_trend = tr)
    )
    expect_identical(via20$results$x$cutpoints, direct20$cutpoints, info = tr)
    expect_identical(via20$summary$n_bins, 7L, info = tr)
  }
  # The engine default is monotone and gives fewer bins on these data.
  dflt <- obwoe(u, "y", "x", algorithm = "orbe")
  expect_identical(dflt$summary$n_bins, 4L)
})

test_that("dp with 'none' equals the direct call, numerical and categorical", {
  gc <- german_credit()
  skip_if(is.null(gc))
  for (tr in c("none", "ascending", "descending")) {
    via <- obwoe(gc, "target", "amount",
      algorithm = "dp",
      control = control.obwoe(monotonic_trend = tr)
    )
    direct <- direct_engine("dp", "numerical", gc$amount, gc$target,
      extra = list(monotonic_trend = tr)
    )
    expect_identical(via$results$amount$cutpoints, direct$cutpoints, info = tr)
    expect_equal(via$results$amount$count, direct$count, tolerance = 0, info = tr)

    via_c <- obwoe(gc, "target", "purpose",
      algorithm = "dp",
      control = control.obwoe(monotonic_trend = tr, min_level_count = 0)
    )
    direct_c <- direct_engine("dp", "categorical", gc$purpose, gc$target,
      extra = list(monotonic_trend = tr)
    )
    expect_identical(via_c$results$purpose$bin, direct_c$bin, info = tr)
    expect_identical(via_c$results$purpose$count, direct_c$count, info = tr)
  }
})

test_that("every mapped trend reaches the engine as its own argument", {
  u <- u_shaped()
  map <- OptimalBinningWoE:::.ob_monotonic_map()$numerical
  for (a in names(map)) {
    for (tr in names(map[[a]]$values)) {
      via <- obwoe(u, "y", "x",
        algorithm = a,
        control = control.obwoe(monotonic_trend = tr)
      )
      direct <- direct_engine(a, "numerical", u$x, u$y,
        extra = stats::setNames(list(map[[a]]$values[[tr]]), map[[a]]$argument)
      )
      expect_identical(via$results$x$cutpoints, direct$cutpoints, info = paste(a, tr))
      expect_equal(via$results$x$count, direct$count, tolerance = 0, info = paste(a, tr))
    }
  }
  # "none" lifts the constraint on these U-shaped data: more bins than "auto".
  for (a in c("bb", "dmiv", "ewb", "fast_mdlp", "lpdb", "sketch", "orbe", "udt")) {
    n_auto <- obwoe(u, "y", "x", algorithm = a, control = control.obwoe(monotonic_trend = "auto"))$summary$n_bins
    n_none <- obwoe(u, "y", "x", algorithm = a, control = control.obwoe(monotonic_trend = "none"))$summary$n_bins
    expect_gt(n_none, n_auto)
  }
})

test_that("directional trends give event rates in the requested direction", {
  set.seed(1)
  x <- rnorm(5000)
  y <- rbinom(5000, 1, plogis(-1 + x))
  up <- data.frame(x = x, y = y) # event rate increases with x
  down <- data.frame(x = -x, y = y) # event rate decreases with x
  for (a in c("dp", "mblp", "orbe", "udt", "ir")) {
    r <- obwoe(up, "y", "x",
      algorithm = a,
      control = control.obwoe(monotonic_trend = "ascending")
    )$results$x
    rate <- r$count_pos / r$count
    expect_gte(length(rate), 3L)
    expect_true(all(diff(rate) >= 0), info = paste(a, "ascending"))
  }
  for (a in c("dp", "mblp", "orbe", "udt")) {
    r <- obwoe(down, "y", "x",
      algorithm = a,
      control = control.obwoe(monotonic_trend = "descending")
    )$results$x
    rate <- r$count_pos / r$count
    expect_gte(length(rate), 3L)
    expect_true(all(diff(rate) <= 0), info = paste(a, "descending"))
  }
})

test_that("the trend tables in ?obwoe and the algorithms vignette match the map", {
  tb <- OptimalBinningWoE:::.ob_monotonic_table()
  trends <- c("auto", "ascending", "descending", "none", "peak", "valley")
  expect_identical(nrow(tb), 14L)
  strip_l <- function(v) sub("L$", "", v)

  rd_file <- test_path("..", "..", "man", "obwoe.Rd")
  skip_if_not(file.exists(rd_file), "package sources not available")
  rd <- readLines(rd_file)
  rd_cell <- function(v) ifelse(is.na(v), "-", sprintf("\\code{%s}", strip_l(v)))
  rd_rows <- sprintf(
    "\\code{%s} (%s) \\tab \\code{%s} (\\code{%s}) \\tab %s \\cr",
    tb$algorithm, substr(tb$type, 1, 3), tb$argument, strip_l(tb$default),
    apply(as.matrix(tb[trends]), 1, function(r) paste(rd_cell(r), collapse = " \\tab "))
  )
  for (row in rd_rows) expect_true(row %in% trimws(rd), info = row)
  # No other engine rows in the table.
  expect_identical(sum(grepl("\\\\tab \\\\code\\{[a-z_]+\\} \\(\\\\code", rd)), nrow(tb))

  vig_file <- test_path("..", "..", "vignettes", "algorithms.Rmd")
  skip_if_not(file.exists(vig_file), "vignette sources not available")
  vig <- readLines(vig_file)
  md_cell <- function(v) ifelse(is.na(v), "-", sprintf("`%s`", strip_l(v)))
  md_rows <- sprintf(
    "| `%s` (%s) | `%s` (`%s`) | %s |",
    tb$algorithm, tb$type, tb$argument, strip_l(tb$default),
    apply(as.matrix(tb[trends]), 1, function(r) paste(md_cell(r), collapse = " | "))
  )
  for (row in md_rows) expect_true(row %in% vig, info = row)
  expect_identical(sum(grepl("^\\| `[a-z_]+` \\((numerical|categorical)\\) \\| `", vig)), nrow(tb))
})

test_that("the default 'engine' passes nothing to the engine", {
  gc <- german_credit()
  skip_if(is.null(gc))
  for (a in c("jedi", "udt", "orbe", "dp", "ir", "mblp")) {
    f1 <- obwoe(gc, "target", "amount", algorithm = a)
    f2 <- obwoe(gc, "target", "amount",
      algorithm = a,
      control = control.obwoe(monotonic_trend = "engine")
    )
    direct <- direct_engine(a, "numerical", gc$amount, gc$target)
    expect_identical(f1$results$amount$cutpoints, f2$results$amount$cutpoints, info = a)
    expect_identical(f1$results$amount$cutpoints, direct$cutpoints, info = a)
  }
})

# ---------------------------------------------------------------------------
# algorithm_args
# ---------------------------------------------------------------------------

test_that("algorithm_args reaches the engine (dmiv divergence_method)", {
  gc <- german_credit()
  skip_if(is.null(gc))
  via <- obwoe(gc, "target", "duration",
    algorithm = "dmiv",
    algorithm_args = list(divergence_method = "kl")
  )
  direct <- direct_engine("dmiv", "numerical", gc$duration, gc$target,
    extra = list(divergence_method = "kl")
  )
  r <- via$results$duration
  expect_identical(r$divergence_method, "kl")
  expect_identical(r$cutpoints, direct$cutpoints)
  expect_identical(r$count, direct$count)
  expect_identical(r$count_pos, direct$count_pos)
  expect_identical(via$algorithm_args, list(divergence_method = "kl"))

  via_c <- obwoe(gc, "target", "purpose",
    algorithm = "dmiv",
    control = control.obwoe(min_level_count = 0),
    algorithm_args = list(divergence_method = "kl")
  )
  direct_c <- direct_engine("dmiv", "categorical", gc$purpose, gc$target,
    extra = list(divergence_method = "kl")
  )
  expect_identical(via_c$results$purpose$bin, direct_c$bin)
  expect_identical(via_c$results$purpose$count, direct_c$count)
})

test_that("algorithm_args rejects unknown, reserved and unnamed entries", {
  u <- u_shaped()
  expect_error(
    obwoe(u, "y", "x", algorithm = "dmiv", algorithm_args = list(not_an_arg = 1)),
    "Argument\\(s\\) not_an_arg are not arguments of ob_numerical_dmiv\\(\\) or ob_categorical_dmiv\\(\\)"
  )
  expect_error(
    obwoe(u, "y", "x", algorithm = "bb", algorithm_args = list(not_an_arg = 1, foo = 2)),
    "Argument\\(s\\) not_an_arg, foo are not arguments of ob_numerical_bb\\(\\)\\.$"
  )
  expect_error(
    obwoe(u, "y", "x", algorithm = "gmb", algorithm_args = list(not_an_arg = 1)),
    "not arguments of ob_categorical_gmb\\(\\)"
  )
  where <- c(
    feature = "obwoe\\(feature = \\)", target = "obwoe\\(target = \\)",
    min_bins = "obwoe\\(min_bins = \\)", max_bins = "obwoe\\(max_bins = \\)",
    bin_cutoff = "control.obwoe\\(bin_cutoff = \\)",
    max_n_prebins = "control.obwoe\\(max_n_prebins = \\)",
    convergence_threshold = "control.obwoe\\(convergence_threshold = \\)",
    max_iterations = "control.obwoe\\(max_iterations = \\)",
    bin_separator = "control.obwoe\\(bin_separator = \\)"
  )
  for (nm in names(where)) {
    expect_error(
      obwoe(u, "y", "x", algorithm = "dp", algorithm_args = stats::setNames(list(1), nm)),
      paste0("'algorithm_args' cannot set '", nm, "'\\. Use ", where[[nm]], " instead"),
      info = nm
    )
  }
  expect_error(obwoe(u, "y", "x", algorithm_args = list(1)), "must be named")
  expect_error(
    obwoe(u, "y", "x", algorithm = "dmiv", algorithm_args = list(divergence_method = "kl", 2)),
    "must be named"
  )
  expect_error(
    obwoe(u, "y", "x", algorithm = "dmiv", algorithm_args = list(divergence_method = "kl", divergence_method = "l1")),
    "Duplicated name\\(s\\) in 'algorithm_args': divergence_method"
  )
  expect_error(obwoe(u, "y", "x", algorithm_args = "kl"), "must be a named list")
  expect_error(obwoe(u, "y", "x", algorithm_args = data.frame(a = 1)), "must be a named list")
  expect_identical(obwoe(u, "y", "x", algorithm_args = NULL)$algorithm_args, list())
})

test_that("an argument of the other feature type is dropped silently", {
  gc <- german_credit()
  skip_if(is.null(gc))
  d <- gc[, c("duration", "purpose", "target")]
  base <- obwoe(d, "target", algorithm = "sketch")

  # sketch_width exists only for the categorical engine.
  expect_silent(cat_only <- obwoe(d, "target",
    algorithm = "sketch",
    control = control.obwoe(min_level_count = 0),
    algorithm_args = list(sketch_width = 500L)
  ))
  expect_identical(cat_only$results$duration$cutpoints, base$results$duration$cutpoints)
  direct_c <- direct_engine("sketch", "categorical", d$purpose, d$target,
    extra = list(sketch_width = 500L)
  )
  expect_identical(cat_only$results$purpose$bin, direct_c$bin)
  expect_identical(cat_only$results$purpose$count, direct_c$count)

  # sketch_k exists only for the numerical engine.
  expect_silent(num_only <- obwoe(d, "target",
    algorithm = "sketch",
    algorithm_args = list(sketch_k = 50L)
  ))
  expect_identical(num_only$results$purpose$bin, base$results$purpose$bin)
  direct_n <- direct_engine("sketch", "numerical", d$duration, d$target,
    extra = list(sketch_k = 50L)
  )
  expect_identical(num_only$results$duration$cutpoints, direct_n$cutpoints)
  expect_identical(num_only$results$duration$count, direct_n$count)
})

test_that("algorithm_args and monotonic_trend cannot both set the shape", {
  gc <- german_credit()
  skip_if(is.null(gc))
  expect_error(
    obwoe(gc, "target", "amount",
      algorithm = "dp",
      control = control.obwoe(monotonic_trend = "auto"),
      algorithm_args = list(monotonic_trend = "none")
    ),
    "'algorithm_args' sets 'monotonic_trend' and control.obwoe\\(monotonic_trend = 'auto'\\) sets it too"
  )
  expect_error(
    obwoe(gc, "target", "amount",
      algorithm = "bb",
      control = control.obwoe(monotonic_trend = "none"),
      algorithm_args = list(is_monotonic = FALSE)
    ),
    "'is_monotonic'"
  )
  # With the default "engine", the engine's own argument is a plain argument.
  a <- obwoe(gc, "target", "amount", algorithm = "dp", algorithm_args = list(monotonic_trend = "none"))
  b <- obwoe(gc, "target", "amount", algorithm = "dp", control = control.obwoe(monotonic_trend = "none"))
  expect_identical(a$results$amount$cutpoints, b$results$amount$cutpoints)
})

# ---------------------------------------------------------------------------
# step_obwoe() and obwoe_scorecard()
# ---------------------------------------------------------------------------

test_that("step_obwoe() forwards monotonic_trend and algorithm_args", {
  skip_if_not_installed("recipes")
  u <- u_shaped()
  rec <- recipes::recipe(y ~ x, data = u)

  st <- recipes::prep(
    step_obwoe(rec, x,
      outcome = "y", algorithm = "orbe",
      max_bins = 7, monotonic_trend = "none"
    ),
    training = u
  )
  via <- obwoe(u, "y", "x",
    algorithm = "orbe", max_bins = 7,
    control = control.obwoe(monotonic_trend = "none")
  )
  expect_identical(st$steps[[1]]$binning_results$x$cutpoints, via$results$x$cutpoints)
  expect_length(via$results$x$cutpoints, 6L)
  expect_identical(st$steps[[1]]$monotonic_trend, "none")

  # The same trend given in `control`.
  st2 <- recipes::prep(
    step_obwoe(rec, x,
      outcome = "y", algorithm = "orbe",
      max_bins = 7, control = list(monotonic_trend = "none")
    ),
    training = u
  )
  expect_identical(st2$steps[[1]]$binning_results$x$cutpoints, via$results$x$cutpoints)

  st3 <- recipes::prep(
    step_obwoe(rec, x,
      outcome = "y", algorithm = "dmiv",
      algorithm_args = list(divergence_method = "kl")
    ),
    training = u
  )
  via3 <- obwoe(u, "y", "x",
    algorithm = "dmiv", max_bins = 10,
    algorithm_args = list(divergence_method = "kl")
  )
  expect_identical(st3$steps[[1]]$binning_results$x$cutpoints, via3$results$x$cutpoints)
  expect_identical(st3$steps[[1]]$algorithm_args, list(divergence_method = "kl"))

  # Configuration errors stop prep() instead of skipping the variable.
  expect_error(
    recipes::prep(step_obwoe(rec, x,
      outcome = "y", algorithm = "jedi",
      monotonic_trend = "none"
    ), training = u),
    "cannot honor"
  )
  expect_error(
    recipes::prep(step_obwoe(rec, x,
      outcome = "y", algorithm = "dmiv",
      algorithm_args = list(not_an_arg = 1)
    ), training = u),
    "not_an_arg"
  )
  expect_error(
    step_obwoe(rec, x, outcome = "y", monotonic_trend = "up"),
    "monotonic_trend"
  )
  expect_error(
    step_obwoe(rec, x,
      outcome = "y", monotonic_trend = "none",
      control = list(monotonic_trend = "auto")
    ),
    "conflicts"
  )
  expect_error(
    step_obwoe(rec, x, outcome = "y", algorithm_args = list(1)),
    "must be named"
  )
  expect_error(
    step_obwoe(rec, x, outcome = "y", control = list(foo_bar = 1)),
    "foo_bar"
  )
})

test_that("steps lacking monotonic_trend and algorithm_args bake, tidy, print and re-prep", {
  skip_if_not_installed("recipes")
  u <- u_shaped()
  rec <- recipes::recipe(y ~ x, data = u)
  fresh <- step_obwoe(rec, x, outcome = "y", algorithm = "dp")
  trained <- recipes::prep(fresh, training = u)

  old_trained <- trained
  old_trained$steps[[1]]$monotonic_trend <- NULL
  old_trained$steps[[1]]$algorithm_args <- NULL
  expect_identical(
    recipes::bake(old_trained, new_data = u),
    recipes::bake(trained, new_data = u)
  )
  expect_identical(
    recipes::tidy(old_trained, number = 1),
    recipes::tidy(trained, number = 1)
  )
  expect_output(print(old_trained$steps[[1]]), "total IV")

  old_fresh <- fresh
  old_fresh$steps[[1]]$monotonic_trend <- NULL
  old_fresh$steps[[1]]$algorithm_args <- NULL
  re <- recipes::prep(old_fresh, training = u)
  expect_identical(
    re$steps[[1]]$binning_results$x$cutpoints,
    trained$steps[[1]]$binning_results$x$cutpoints
  )
  expect_identical(re$steps[[1]]$monotonic_trend, "engine")
  expect_identical(re$steps[[1]]$algorithm_args, list())
})

test_that("obwoe_scorecard(binning = ) forwards algorithm_args", {
  gc <- german_credit()
  skip_if(is.null(gc))
  d <- gc[, c("duration", "amount", "age", "target")]
  idx <- seq(1, nrow(d), by = 2)
  sc <- suppressWarnings(obwoe_scorecard(d,
    target = "target", split = idx,
    binning = list(
      algorithm = "dmiv",
      algorithm_args = list(divergence_method = "kl")
    )
  ))
  r <- sc$binning$results$duration
  expect_identical(r$divergence_method, "kl")
  train <- d[idx, , drop = FALSE]
  direct <- direct_engine("dmiv", "numerical", train$duration, train$target,
    extra = list(divergence_method = "kl")
  )
  expect_identical(r$cutpoints, direct$cutpoints)

  expect_error(
    suppressWarnings(obwoe_scorecard(d,
      target = "target", seed = 1,
      binning = list(algorithm = "dmiv", algorithm_args = list(not_an_arg = 1))
    )),
    "not_an_arg"
  )
})
