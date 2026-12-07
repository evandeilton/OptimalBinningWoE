# Rare categorical levels are pooled into "(other)" before the engine runs;
# sample-size and cardinality warnings.

# The fits below are not about bin sizes: obwoe() runs without the
# binning-constraints warning, every other warning stays visible.
obwoe <- function(...) quiet_constraints(OptimalBinningWoE::obwoe(...))

# Categorical algorithms for a binary target.
pool_algorithms <- function() {
  al <- obwoe_algorithms()
  al$algorithm[al$categorical & !al$multinomial]
}

# Messages of the warnings raised by `expr`, and its value.
pool_capture <- function(expr) {
  msgs <- character(0)
  value <- withCallingHandlers(expr, warning = function(w) {
    msgs <<- c(msgs, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(value = value, warnings = msgs)
}

pool_lc <- function() {
  data(lending_club, package = "modeldata", envir = environment())
  lc <- lending_club
  lc$bad <- as.integer(lc$Class == "bad")
  lc[, c("addr_state", "bad")]
}

test_that("2000 random levels: every engine reports one bin with the warnings", {
  set.seed(5)
  hn <- data.frame(
    x = factor(sample(sprintf("L%04d", 1:2000), 5000, TRUE)),
    y = rbinom(5000, 1, 0.3)
  )
  tab <- table(hn$x)
  n_levels <- sum(tab > 0)
  n_rare <- sum(tab > 0 & tab < 20)
  for (a in pool_algorithms()) {
    out <- pool_capture(obwoe(hn, "y", "x", algorithm = a))
    fit <- out$value
    r <- fit$results$x
    expect_false(fit$summary$total_iv > 0.1, info = a)
    expect_length(r$pooled_levels, n_rare)
    expect_identical(r$pooled_levels, sort(names(tab)[tab > 0 & tab < 20], method = "radix"))
    expect_identical(r$other_label, "(other)")
    # All levels are rare, so the feature is degenerate: one bin, no IV.
    expect_identical(r$bin, "(other)", info = a)
    expect_equal(r$count, 5000, info = a)
    expect_equal(fit$summary$total_iv, 0, info = a)
    expect_true(any(grepl(
      "Fewer than two distinct non-missing levels remain after pooling levels with fewer than 20 rows; reported with a single bin: x.",
      out$warnings,
      fixed = TRUE
    )), info = a)
    expect_true(any(grepl(
      sprintf("Feature 'x' has %d levels; in-sample IV overstates its predictive value. Check it on held-out data.", n_levels),
      out$warnings,
      fixed = TRUE
    )), info = a)
  }
})

test_that("a small sample raises the few-events warning", {
  set.seed(3)
  tn <- data.frame(x = rnorm(10), y = rep(0:1, 5))
  expect_warning(
    obwoe(tn, "y", "x", algorithm = "jedi"),
    "Few events for the requested number of bins (events = 5, non-events = 5, max_bins = 7); information values will be unstable.",
    fixed = TRUE
  )
  # Enough events for the requested bins: no warning.
  set.seed(4)
  big <- data.frame(x = rnorm(2000), y = rbinom(2000, 1, 0.3))
  expect_no_warning(obwoe(big, "y", "x", algorithm = "jedi"))
})

test_that("several high-cardinality features share one warning", {
  set.seed(6)
  d <- data.frame(
    a = sample(sprintf("A%03d", 1:120), 2000, TRUE),
    b = sample(sprintf("B%03d", 1:150), 2000, TRUE),
    y = rbinom(2000, 1, 0.3)
  )
  la <- length(unique(d$a))
  lb <- length(unique(d$b))
  out <- pool_capture(obwoe(d, "y", algorithm = "jedi",
    control = control.obwoe(min_level_count = 0)
  ))
  hit <- grep("have many levels", out$warnings, value = TRUE)
  expect_identical(hit, sprintf(
    "Features 'a' (%d levels), 'b' (%d levels) have many levels; in-sample IV overstates their predictive value. Check them on held-out data.",
    la, lb
  ))
})

test_that("addr_state: the smallest states and unseen states score with the (other) bin", {
  skip_if_not_installed("modeldata")
  lc <- pool_lc()
  tab <- table(lc$addr_state)
  rare <- names(tab)[tab > 0 & tab < 20]
  expect_setequal(rare, c("VT", "SD", "WY", "DC"))
  fit <- obwoe(lc, "bad", "addr_state")
  r <- fit$results$addr_state
  expect_setequal(r$pooled_levels, rare)
  expect_identical(r$other_label, "(other)")
  holder <- which(vapply(
    strsplit(r$bin, "%;%", fixed = TRUE), function(p) "(other)" %in% p, TRUE
  ))
  expect_length(holder, 1L)
  # The bin holding "(other)" counts the rows of the pooled states.
  parts <- strsplit(r$bin[holder], "%;%", fixed = TRUE)[[1]]
  expect_equal(
    r$count[holder],
    sum(lc$addr_state %in% c(setdiff(parts, "(other)"), rare))
  )

  nd <- data.frame(addr_state = c(rare, "ZZ", "CA"), stringsAsFactors = FALSE)
  out <- obwoe_apply(nd, fit)
  expect_identical(out$addr_state_bin[1:5], rep(r$bin[holder], 5))
  expect_identical(out$addr_state_woe[1:5], rep(r$woe[holder], 5))
  expect_identical(out$addr_state_bin[6], "CA")

  # unseen_woe applies only when no bin holds the pooled levels.
  off <- obwoe(lc, "bad", "addr_state", control = control.obwoe(min_level_count = 0))
  expect_identical(off$results$addr_state$pooled_levels, character(0))
  expect_identical(off$results$addr_state$other_label, NA_character_)
  out0 <- obwoe_apply(data.frame(addr_state = "ZZ"), off, unseen_woe = 0.75)
  expect_identical(out0$addr_state_woe, 0.75)
  expect_true(is.na(out0$addr_state_bin))
  sql0 <- obwoe_sql(off, style = "case", comment = FALSE, unseen_value = 0.75)
  expect_equal(sql_eval_case_num(sql0[["addr_state_woe"]], "ZZ", "addr_state"), 0.75)
})

test_that("addr_state SQL in SQLite equals obwoe_apply(), unseen states included", {
  skip_if_not_installed("modeldata")
  skip_if_not_installed("RSQLite")
  skip_if_not_installed("DBI")
  lc <- pool_lc()
  lc$addr_state <- as.character(lc$addr_state)
  nd <- rbind(lc, data.frame(addr_state = c("ZZ", NA, "NA"), bad = 0L))
  con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
  on.exit(DBI::dbDisconnect(con), add = TRUE)
  DBI::dbWriteTable(con, "lc", nd)
  for (a in c("jedi", "sblp")) {
    fit <- obwoe(lc, "bad", "addr_state", algorithm = a)
    ref <- suppressWarnings(obwoe_apply(nd, fit))
    got <- DBI::dbGetQuery(con, as.character(obwoe_sql(fit,
      table = "lc", dialect = "sqlite", output = "both"
    )))
    expect_identical(max(abs(got$addr_state_woe - ref$addr_state_woe)), 0, info = a)
    expect_identical(got$addr_state_bin, ref$addr_state_bin, info = a)
  }
})

test_that("step_obwoe bake maps pooled and unseen levels like obwoe_apply", {
  skip_if_not_installed("modeldata")
  skip_if_not_installed("recipes")
  lc <- pool_lc()
  lc$addr_state <- as.character(lc$addr_state)
  rec <- quiet_constraints(recipes::prep(
    step_obwoe(recipes::recipe(bad ~ addr_state, data = lc), addr_state,
      outcome = "bad", algorithm = "jedi", max_bins = 7
    ),
    training = lc
  ))
  fit <- obwoe(lc, "bad", "addr_state", algorithm = "jedi", max_bins = 7)
  nd <- data.frame(addr_state = c("VT", "SD", "WY", "DC", "ZZ", "CA"), bad = 0L)
  baked <- recipes::bake(rec, new_data = nd)
  expect_identical(baked$addr_state, obwoe_apply(nd, fit)$addr_state_woe)
})

test_that("a real level named (other) gets a suffixed pooled label", {
  set.seed(9)
  big <- c("a", "b", "(other)", "(other).1")
  v <- c(sample(big, 1600, TRUE), rep(c("r1", "r2", "r3"), each = 10))
  y <- rbinom(length(v), 1, ifelse(v == "a", 0.2, 0.4))
  df <- data.frame(v = v, y = y, stringsAsFactors = FALSE)
  fit <- obwoe(df, "y", "v", algorithm = "cm")
  r <- fit$results$v
  expect_identical(r$other_label, "(other).2")
  expect_identical(r$pooled_levels, c("r1", "r2", "r3"))
  parts <- strsplit(r$bin, "%;%", fixed = TRUE)
  holder <- which(vapply(parts, function(p) "(other).2" %in% p, TRUE))
  real <- which(vapply(parts, function(p) "(other)" %in% p, TRUE))
  expect_length(holder, 1L)
  expect_length(real, 1L)
  expect_equal(sum(r$count), length(v))
  out <- obwoe_apply(data.frame(v = c("(other)", "r2", "unseen")), fit)
  expect_identical(out$v_bin, r$bin[c(real, holder, holder)])
  expect_identical(OptimalBinningWoE:::.ob_other_label(c("x", "y")), "(other)")
})

test_that("min_level_count = 0 passes every level to the engine", {
  skip_if_no_german()
  gc <- german_credit()
  tab <- table(gc$purpose)
  expect_true(any(tab < 20))
  for (a in c("jedi", "dp", "sblp")) {
    fit <- obwoe(gc, "target", "purpose",
      algorithm = a,
      control = control.obwoe(min_level_count = 0)
    )
    r <- fit$results$purpose
    expect_identical(r$pooled_levels, character(0))
    # The arguments obwoe() passes at its defaults.
    fn <- get(paste0("ob_categorical_", a))
    args <- list(
      feature = gc$purpose, target = gc$target, min_bins = 2L, max_bins = 7L,
      bin_cutoff = 0.05, max_n_prebins = 20L, convergence_threshold = 1e-6,
      max_iterations = 1000L, bin_separator = "%;%"
    )
    direct <- do.call(fn, args[names(args) %in% names(formals(fn))])
    expect_identical(r$bin, direct$bin, info = a)
    expect_identical(r$count, direct$count, info = a)
    # With pooling, the rare levels form "(other)" and no bin lists them.
    pooled <- obwoe(gc, "target", "purpose", algorithm = a)$results$purpose
    expect_setequal(pooled$pooled_levels, names(tab)[tab < 20])
    pieces <- unlist(strsplit(pooled$bin, "%;%", fixed = TRUE))
    expect_false(any(names(tab)[tab < 20] %in% pieces), info = a)
    expect_true("(other)" %in% pieces, info = a)
  }
})

test_that("all levels rare: one bin, with the NA bin when there are missing values", {
  set.seed(12)
  v <- sprintf("L%02d", sample(1:40, 300, TRUE))
  v[1:20] <- NA
  y <- rbinom(300, 1, ifelse(is.na(v), 0.7, 0.3))
  df <- data.frame(v = v, y = y, stringsAsFactors = FALSE)
  expect_warning(
    fit <- obwoe(df, "y", "v", algorithm = "dp"),
    "reported with a single bin: v."
  )
  r <- fit$results$v
  expect_identical(r$bin, c("(other)", "NA"))
  expect_identical(r$is_na_bin, c(FALSE, TRUE))
  expect_equal(r$count, c(280, 20))
  B <- sum(y)
  G <- 300 - B
  b <- c(sum(y[!is.na(v)]), sum(y[is.na(v)]))
  g <- c(280, 20) - b
  p <- (b + 0.5) / (B + 1)
  q <- (g + 0.5) / (G + 1)
  expect_equal(r$woe, log(p / q), tolerance = 1e-12)
  expect_equal(fit$summary$total_iv, sum((p - q) * log(p / q)), tolerance = 1e-12)
  expect_identical(fit$summary$n_bins, 2L)
  expect_identical(fit$summary$error, FALSE)

  # Without missing values the single bin has WoE 0 and IV 0.
  expect_warning(
    fit2 <- obwoe(df[!is.na(df$v), ], "y", "v", algorithm = "dp"),
    "reported with a single bin"
  )
  expect_identical(fit2$results$v$woe, 0)
  expect_identical(fit2$summary$total_iv, 0)
  out <- obwoe_apply(data.frame(v = c("L01", "new")), fit2)
  expect_identical(out$v_bin, c("(other)", "(other)"))
})

test_that("a single level in the data is named as the cause", {
  set.seed(15)
  d <- data.frame(v = rep("only", 400), w = sample(c("p", "q"), 400, TRUE),
                  y = rbinom(400, 1, 0.3))
  out <- pool_capture(obwoe(d, "y", c("v", "w"), algorithm = "jedi",
    control = control.obwoe(min_level_count = 0)
  ))
  expect_identical(
    out$warnings,
    "One distinct non-missing level; reported with a single bin: v."
  )
  expect_identical(out$value$results$v$bin, "only")
  expect_identical(out$value$summary$total_iv[1], 0)
})

test_that("step_obwoe prep raises each sample warning once", {
  skip_if_not_installed("recipes")
  set.seed(16)
  d <- data.frame(
    a = sample(sprintf("A%03d", 1:120), 2000, TRUE),
    b = sample(sprintf("B%03d", 1:150), 2000, TRUE),
    c = sample(rep_len(sprintf("C%03d", 1:300), 2000)),
    e = sample(rep_len(sprintf("E%03d", 1:400), 2000)),
    y = factor(rbinom(2000, 1, 0.3))
  )
  rec <- step_obwoe(recipes::recipe(y ~ ., data = d), recipes::all_predictors(),
    outcome = "y", algorithm = "jedi", control = list(min_level_count = 20)
  )
  out <- pool_capture(recipes::prep(rec, training = d))
  many <- grep("have many levels", out$warnings, value = TRUE)
  expect_length(many, 1L)
  expect_match(many, "Features 'a' \\(120 levels\\), 'b' \\(150 levels\\), 'c' \\(300 levels\\), 'e' \\(400 levels\\)")
  single <- grep("single bin", out$warnings, value = TRUE)
  expect_identical(single, paste(
    "Fewer than two distinct non-missing levels remain after pooling levels",
    "with fewer than 20 rows; reported with a single bin: c, e."
  ))
  unmet <- grep("binning constraints", out$warnings, value = TRUE)
  expect_identical(unmet, paste(
    "4 feature(s) do not meet the binning constraints (see summary columns",
    "min_bin_pct, n_bins_below_cutoff, monotonic, constraints_met;",
    "control.obwoe(enforce_constraints = TRUE) merges bins below",
    "bin_cutoff): a, b, c, e."
  ))
  expect_length(out$warnings, 3L)
})
