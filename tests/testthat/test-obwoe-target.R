# Target coding and event level of obwoe(), step_obwoe() and obwoe_scorecard().

credit_target_data <- function() {
  data(credit_data, package = "modeldata", envir = environment())
  cd <- credit_data
  cd$bad <- as.integer(cd$Status == "bad")
  cd$good <- as.integer(cd$Status == "good")
  cd
}

# Reported WoE of one feature, fitted quietly.
fit_woe <- function(data, target, feature, ...) {
  m <- suppressMessages(obwoe(data, target, feature, algorithm = "jedi", ...))
  m$results[[feature]]$woe
}

# Messages of class "obwoe_event_message" emitted while evaluating expr.
event_messages <- function(expr) {
  msgs <- character()
  withCallingHandlers(expr, obwoe_event_message = function(m) {
    msgs <<- c(msgs, conditionMessage(m))
    invokeRestart("muffleMessage")
  })
  msgs
}

# ---------------------------------------------------------------------------- #
# Factor targets and event_level
# ---------------------------------------------------------------------------- #

test_that("a factor target uses the second level as the event by default", {
  skip_if_not_installed("modeldata")
  cd <- credit_target_data()
  expect_identical(levels(cd$Status), c("bad", "good"))

  woe_factor <- fit_woe(cd, "Status", "Seniority")
  woe_good <- fit_woe(cd, "good", "Seniority")
  expect_equal(woe_factor, woe_good, tolerance = 1e-12)

  m <- suppressMessages(obwoe(cd, "Status", "Seniority", algorithm = "jedi"))
  expect_identical(m$event_level, "good")
  expect_identical(m$target_levels, c("bad", "good"))
  expect_identical(m$target_type, "binary")
})

test_that("event_level = 'first' gives the bad = 1 coding", {
  skip_if_not_installed("modeldata")
  cd <- credit_target_data()

  woe_first <- fit_woe(cd, "Status", "Seniority", event_level = "first")
  woe_bad <- fit_woe(cd, "bad", "Seniority")
  expect_equal(woe_first, woe_bad, tolerance = 1e-12)

  # First bin of Seniority holds the shortest tenure and the highest bad rate;
  # its WoE is the closed form with a = 0.5 over the J bins.
  r <- suppressMessages(obwoe(cd, "bad", "Seniority", algorithm = "jedi"))$results$Seniority
  b <- r$count_pos
  g <- r$count_neg
  J <- length(b)
  expected_first_bin_woe <- log(
    ((b[1] + 0.5) / (sum(b) + 0.5 * J)) / ((g[1] + 0.5) / (sum(g) + 0.5 * J))
  )
  expect_gt(woe_first[1], 0)
  expect_equal(woe_first[1], expected_first_bin_woe, tolerance = 1e-12)
  expect_equal(woe_first[1], 0.760, tolerance = 1e-3)

  m <- suppressMessages(obwoe(cd, "Status", "Seniority", event_level = "first"))
  expect_identical(m$event_level, "bad")
  expect_identical(m$target_levels, c("good", "bad"))
})

test_that("the credit_data example: factor, 0/1 and 1/2 codings", {
  skip_if_not_installed("modeldata")
  cd <- credit_target_data()

  f1 <- suppressMessages(
    obwoe(cd[, c("Status", "Seniority")], "Status", "Seniority", algorithm = "jedi")
  )
  f2 <- obwoe(cd[, c("bad", "Seniority")], "bad", "Seniority", algorithm = "jedi")
  w1 <- f1$results$Seniority$woe
  w2 <- f2$results$Seniority$woe

  expect_equal(round(w1, 3), c(-0.760, 0.019, 0.122, 0.414, 0.778, 1.289))
  expect_equal(round(w2, 3), c(0.760, -0.019, -0.122, -0.414, -0.778, -1.289))
  # Same partition; swapping the event flips the sign of every bin.
  expect_identical(f1$results$Seniority$cutpoints, f2$results$Seniority$cutpoints)
  expect_equal(w1, -w2, tolerance = 1e-12)

  cd$y12 <- cd$bad + 1L
  expect_error(
    obwoe(cd[, c("y12", "Seniority")], "y12", "Seniority"),
    "Target 'y12' must be coded 0/1 (binary) or 0, 1, ..., K-1 (multinomial); found values 1, 2.",
    fixed = TRUE
  )
})

test_that("event_level is validated", {
  skip_if_not_installed("modeldata")
  cd <- credit_target_data()
  expect_error(
    obwoe(cd, "Status", "Seniority", event_level = "third"),
    "should be one of"
  )
})

# ---------------------------------------------------------------------------- #
# The event-level message
# ---------------------------------------------------------------------------- #

test_that("a factor target announces its event level once per call", {
  skip_if_not_installed("modeldata")
  cd <- credit_target_data()

  expect_message(obwoe(cd, "Status", "Seniority"), "event level is 'good'")

  msgs <- event_messages(
    quiet_constraints(obwoe(cd, "Status", c("Seniority", "Age", "Home")))
  )
  expect_identical(
    msgs,
    "Target 'Status': event level is 'good' (event_level = \"second\").\n"
  )

  msgs <- event_messages(obwoe(cd, "Status", "Seniority", event_level = "first"))
  expect_identical(
    msgs,
    "Target 'Status': event level is 'bad' (event_level = \"first\").\n"
  )

  expect_silent(suppressMessages(obwoe(cd, "Status", "Seniority")))
})

test_that("numeric and logical targets are not announced", {
  skip_if_not_installed("modeldata")
  cd <- credit_target_data()
  expect_no_message(obwoe(cd, "bad", "Seniority"))
  cd$is_bad <- cd$Status == "bad"
  expect_no_message(obwoe(cd, "is_bad", "Seniority"))
})

# ---------------------------------------------------------------------------- #
# Other codings
# ---------------------------------------------------------------------------- #

test_that("a numeric 0/1 target ignores event_level and records '1'", {
  skip_if_not_installed("modeldata")
  cd <- credit_target_data()
  m2 <- obwoe(cd, "bad", "Seniority", algorithm = "jedi")
  m1 <- obwoe(cd, "bad", "Seniority", algorithm = "jedi", event_level = "first")
  expect_identical(m1$results$Seniority$woe, m2$results$Seniority$woe)
  expect_identical(m1$event_level, "1")
  expect_identical(m2$event_level, "1")

  # Doubles 0/1 and integers 0/1 are the same coding.
  cd$bad_dbl <- as.numeric(cd$bad)
  expect_equal(fit_woe(cd, "bad_dbl", "Seniority"), m2$results$Seniority$woe,
    tolerance = 1e-12
  )
})

test_that("a logical target orders FALSE before TRUE", {
  skip_if_not_installed("modeldata")
  cd <- credit_target_data()
  cd$is_bad <- cd$Status == "bad"

  m <- obwoe(cd, "is_bad", "Seniority", algorithm = "jedi")
  expect_identical(m$event_level, "TRUE")
  expect_equal(m$results$Seniority$woe, fit_woe(cd, "bad", "Seniority"),
    tolerance = 1e-12
  )

  m_first <- obwoe(cd, "is_bad", "Seniority", algorithm = "jedi", event_level = "first")
  expect_identical(m_first$event_level, "FALSE")
  expect_equal(m_first$results$Seniority$woe, fit_woe(cd, "good", "Seniority"),
    tolerance = 1e-12
  )
})

test_that("a character target uses sort(unique()) as level order", {
  skip_if_not_installed("modeldata")
  cd <- credit_target_data()
  # Values given in an order different from the sorted one.
  cd$status_chr <- ifelse(cd$Status == "bad", "y_bad", "x_good")

  expect_message(
    m <- obwoe(cd, "status_chr", "Seniority", algorithm = "jedi"),
    "event level is 'y_bad'"
  )
  expect_identical(m$event_level, "y_bad")
  expect_identical(m$target_levels, c("x_good", "y_bad"))
  expect_equal(m$results$Seniority$woe, fit_woe(cd, "bad", "Seniority"),
    tolerance = 1e-12
  )

  m_first <- suppressMessages(
    obwoe(cd, "status_chr", "Seniority", algorithm = "jedi", event_level = "first")
  )
  expect_identical(m_first$event_level, "x_good")
  expect_equal(m_first$results$Seniority$woe, fit_woe(cd, "good", "Seniority"),
    tolerance = 1e-12
  )
})

test_that("a factor with three or more levels is multinomial in level order", {
  set.seed(11)
  n <- 600
  x <- rnorm(n)
  codes <- as.integer(cut(x + rnorm(n), c(-Inf, -0.5, 0.5, Inf))) - 1L
  d <- data.frame(
    x = x,
    y_num = codes,
    y_fac = factor(c("low", "mid", "high")[codes + 1L],
      levels = c("low", "mid", "high")
    )
  )

  m_num <- obwoe(d, "y_num", "x")
  expect_no_message(m_fac <- obwoe(d, "y_fac", "x"))
  expect_identical(m_fac$target_type, "multinomial")
  expect_identical(m_fac$algorithm, "jedi_mwoe")
  expect_identical(m_fac$event_level, NA_character_)
  expect_identical(m_fac$target_levels, c("low", "mid", "high"))
  expect_equal(m_fac$results$x$woe, m_num$results$x$woe, tolerance = 1e-12)
  expect_identical(m_num$target_levels, c("0", "1", "2"))

  # A character target with three values is multinomial in sorted order.
  d$y_chr <- c("a", "b", "c")[codes + 1L]
  m_chr <- obwoe(d, "y_chr", "x")
  expect_identical(m_chr$target_type, "multinomial")
  expect_equal(m_chr$results$x$woe, m_num$results$x$woe, tolerance = 1e-12)

  # event_level has no effect on a multinomial target.
  m_first <- obwoe(d, "y_fac", "x", event_level = "first")
  expect_identical(m_first$results$x$woe, m_fac$results$x$woe)
})

test_that("unused factor levels are dropped before the target is coded", {
  set.seed(12)
  n <- 400
  x <- rnorm(n)
  y <- rbinom(n, 1, plogis(x))
  d <- data.frame(x = x, y01 = y)
  # Declared levels a, b, c; only a and c occur, so the target is binary.
  d$y_fac <- factor(c("a", "c")[y + 1L], levels = c("a", "b", "c"))

  m <- suppressMessages(obwoe(d, "y_fac", "x", algorithm = "jedi"))
  expect_identical(m$target_type, "binary")
  expect_identical(m$event_level, "c")
  expect_equal(m$results$x$woe, fit_woe(d, "y01", "x"), tolerance = 1e-12)
})

test_that("invalid numeric codings stop with the coding message", {
  set.seed(13)
  x <- rnorm(60)
  check <- function(y, shown) {
    expect_error(
      obwoe(data.frame(x = x, y = y), "y", "x"),
      sprintf(
        "Target 'y' must be coded 0/1 (binary) or 0, 1, ..., K-1 (multinomial); found values %s.",
        shown
      ),
      fixed = TRUE
    )
  }
  check(rep(c(1L, 2L), 30), "1, 2")
  check(rep(c(0, 2), 30), "0, 2")
  check(rep(c(0L, 1L, 3L), 20), "0, 1, 3")
  check(rep(c(0, 0.5, 1), 20), "0, 0.5, 1")
  check(rep(1L, 60), "1")
  check(rep(c(-1L, 0L, 1L), 20), "-1, 0, 1")
  # Only the first five distinct values are listed.
  check(rep(1:10, 6), "1, 2, 3, 4, 5")
})

test_that("missing and single-valued targets are errors", {
  set.seed(14)
  x <- rnorm(40)
  y <- rep(0:1, 20)
  y[3] <- NA
  expect_error(
    obwoe(data.frame(x = x, y = y), "y", "x"),
    "Target column 'y' contains missing values, which are not permitted."
  )
  expect_error(
    obwoe(data.frame(x = x, y = factor(rep("a", 40))), "y", "x"),
    "must have at least two distinct values"
  )
  expect_error(
    obwoe(data.frame(x = x, y = rep(TRUE, 40)), "y", "x"),
    "must have at least two distinct values"
  )
  expect_error(
    obwoe(data.frame(x = x, y = as.Date("2020-01-01") + rep(0:1, 20)), "y", "x"),
    "must be a factor, character, logical or numeric vector"
  )
})

# ---------------------------------------------------------------------------- #
# print()
# ---------------------------------------------------------------------------- #

test_that("print() shows the event of a binary target", {
  skip_if_not_installed("modeldata")
  cd <- credit_target_data()

  out <- capture.output(print(suppressMessages(obwoe(cd, "Status", "Seniority"))))
  expect_true("Event: good" %in% out)

  out <- capture.output(print(suppressMessages(
    obwoe(cd, "Status", "Seniority", event_level = "first")
  )))
  expect_true("Event: bad" %in% out)

  out <- capture.output(print(obwoe(cd, "bad", "Seniority")))
  expect_true("Event: 1" %in% out)

  # An object without a recorded event prints without the line.
  m <- obwoe(cd, "bad", "Seniority")
  m$event_level <- NULL
  out <- capture.output(print(m))
  expect_false(any(grepl("^Event:", out)))
})

# ---------------------------------------------------------------------------- #
# step_obwoe()
# ---------------------------------------------------------------------------- #

test_that("step_obwoe() honors event_level and records it in tidy()", {
  skip_if_not_installed("modeldata")
  skip_if_not_installed("recipes")
  cd <- credit_target_data()
  dat <- cd[, c("Status", "Seniority", "Home")]

  rec <- recipes::recipe(Status ~ ., data = dat)
  rec <- step_obwoe(rec, Seniority, Home,
    outcome = "Status", algorithm = "jedi",
    event_level = "first", max_bins = 7
  )
  # No event message during prep().
  msgs <- event_messages(
    prepped <- quiet_constraints(recipes::prep(rec, training = dat))
  )
  expect_length(msgs, 0L)
  baked <- recipes::bake(prepped, new_data = dat)

  ref <- suppressMessages(quiet_constraints(obwoe(dat, "Status", c("Seniority", "Home"),
    algorithm = "jedi", max_bins = 7, event_level = "first"
  )))
  applied <- obwoe_apply(dat, ref)
  expect_equal(baked$Seniority, applied$Seniority_woe, tolerance = 1e-12)
  # Missing Home values are scored by na_woe in bake(); compare observed levels.
  obs <- !is.na(dat$Home)
  expect_equal(baked$Home[obs], applied$Home_woe[obs], tolerance = 1e-12)
  # The event is bad: the shortest-tenure bin has positive WoE.
  expect_gt(baked$Seniority[which.min(dat$Seniority)], 0)

  td <- recipes::tidy(prepped, number = 1)
  expect_true(all(td$event_level == "bad"))

  # Default: the second level.
  rec2 <- step_obwoe(recipes::recipe(Status ~ ., data = dat), Seniority,
    outcome = "Status", algorithm = "jedi", max_bins = 7
  )
  prepped2 <- recipes::prep(rec2, training = dat)
  expect_true(all(recipes::tidy(prepped2, number = 1)$event_level == "good"))
  expect_equal(
    recipes::bake(prepped2, new_data = dat)$Seniority,
    -baked$Seniority,
    tolerance = 1e-12
  )
})

test_that("step_obwoe() rejects a 1/2 outcome and resolves 'auto' by target type", {
  set.seed(15)
  d <- data.frame(x = rnorm(300), y = rep(1:2, 150))
  rec <- step_obwoe(recipes::recipe(y ~ x, data = d), x, outcome = "y")
  expect_error(recipes::prep(rec, training = d), "must be coded 0/1")

  d3 <- data.frame(
    x = rnorm(300),
    y = factor(rep(c("a", "b", "c"), 100), levels = c("a", "b", "c", "d"))
  )
  # A multinomial outcome has no single WoE column to bake.
  rec3 <- step_obwoe(recipes::recipe(y ~ x, data = d3), x, outcome = "y")
  expect_error(
    recipes::prep(rec3, training = d3),
    "step_obwoe\\(\\) supports binary outcomes; 'y' has 3 classes"
  )
})

test_that("step objects without event fields still prep, bake, tidy and print", {
  skip_if_not_installed("modeldata")
  skip_if_not_installed("recipes")
  cd <- credit_target_data()
  dat <- cd[, c("Status", "Seniority")]
  rec <- step_obwoe(recipes::recipe(Status ~ ., data = dat), Seniority,
    outcome = "Status", algorithm = "jedi", max_bins = 7
  )
  prepped <- recipes::prep(rec, training = dat)
  ref <- recipes::bake(prepped, new_data = dat)$Seniority

  # A trained step saved without the event fields.
  old <- prepped
  old$steps[[1]]$event_level <- NULL
  old$steps[[1]]$event_label <- NULL
  expect_equal(recipes::bake(old, new_data = dat)$Seniority, ref, tolerance = 1e-12)
  td <- recipes::tidy(old, number = 1)
  expect_true(all(is.na(td$event_level)))
  expect_equal(td$woe, recipes::tidy(prepped, number = 1)$woe, tolerance = 1e-12)
  expect_true(any(grepl("trained", capture.output(print(old$steps[[1]])))))

  # An untrained step without the field preps with the second level.
  old_rec <- rec
  old_rec$steps[[1]]$event_level <- NULL
  reprepped <- recipes::prep(old_rec, training = dat)
  expect_equal(recipes::bake(reprepped, new_data = dat)$Seniority, ref,
    tolerance = 1e-12
  )
  expect_true(all(recipes::tidy(reprepped, number = 1)$event_level == "good"))
})

# ---------------------------------------------------------------------------- #
# obwoe_scorecard()
# ---------------------------------------------------------------------------- #

test_that("obwoe_scorecard() honors event_level", {
  skip_if_not_installed("modeldata")
  cd <- credit_target_data()
  dat <- cd[, c("Status", "Seniority", "Age", "Amount", "Expenses")]

  # A validation sample with the same labels stored as character.
  val_chr <- dat[1:500, ]
  val_chr$Status <- as.character(val_chr$Status)
  msgs <- event_messages(sc <- suppressWarnings(obwoe_scorecard(dat, "Status",
    seed = 3, event_level = "first", validation = list(chr = val_chr)
  )))
  expect_identical(sc$event_level, "bad")
  expect_identical(
    msgs,
    "Target 'Status': event level is 'bad' (event_level = \"first\").\n"
  )
  expect_identical(sc$binning$event_level, "bad")

  # Every sample is coded with the training event, bad = 1, and the score
  # ranks that event on the held-out rows too.
  expect_setequal(names(sc$samples), c("train", "holdout", "chr"))
  expect_equal(
    sum(vapply(sc$samples[c("train", "holdout")], function(s) sum(s$y), numeric(1))),
    sum(cd$bad)
  )
  expect_identical(sc$samples$chr$y, cd$bad[1:500])
  expect_equal(sc$samples$chr$metrics$events, sum(cd$bad[1:500]))
  expect_gt(sc$samples$chr$metrics$auc, 0.6)
  expect_equal(sc$samples$holdout$metrics$events, sum(sc$samples$holdout$y))
  expect_gt(sc$samples$holdout$metrics$auc, 0.6)

  # Default: the second level is the event.
  sc2 <- suppressMessages(suppressWarnings(
    obwoe_scorecard(dat, "Status", seed = 3)
  ))
  expect_identical(sc2$event_level, "good")
  expect_equal(
    sum(vapply(sc2$samples, function(s) sum(s$y), numeric(1))),
    sum(cd$good)
  )
  expect_gt(sc2$samples$holdout$metrics$auc, 0.6)

  expect_error(
    obwoe_scorecard(dat, "Status", binning = list(event_level = "first")),
    "not in 'binning'"
  )
})

test_that("scoring samples must use the training target labels", {
  enc <- OptimalBinningWoE:::.ob_encode_event
  lev <- c("good", "bad")

  y <- factor(c("bad", "good", NA, "bad"), levels = c("bad", "good"))
  expect_identical(enc(y, "Status", "bad", lev), c(1L, 0L, NA, 1L))
  expect_identical(enc(as.character(y), "Status", "bad", lev), c(1L, 0L, NA, 1L))

  # A relabeled sample stops instead of coding every row as a non-event.
  expect_error(
    enc(c("BAD", "good"), "Status", "bad", lev, sample = "v"),
    "Sample 'v': target 'Status' has value(s) 'BAD' not among the training levels 'good', 'bad'.",
    fixed = TRUE
  )
  # A numeric 0/1 sample for a factor-trained target stops.
  expect_error(
    enc(c(0, 1, 1), "Status", "bad", lev, sample = "v"),
    "has value(s) '0', '1' not among the training levels",
    fixed = TRUE
  )
  # Numeric 0/1 training accepts 0/1 samples, including one class only.
  expect_identical(enc(c(0, 1, 1), "bad", "1", c("0", "1")), c(0L, 1L, 1L))
  expect_identical(enc(c(0L, 0L), "bad", "1", c("0", "1")), c(0L, 0L))
  expect_error(enc(c(0, 2), "bad", "1", c("0", "1")), "'2' not among")
  expect_error(enc(c(0, 0.5), "bad", "1", c("0", "1")), "'0.5' not among")
  # Logical training labels.
  expect_identical(enc(c(TRUE, FALSE), "y", "FALSE", c("TRUE", "FALSE")), c(0L, 1L))
})

test_that("obwoe_scorecard() rejects a validation sample with other labels", {
  skip_if_not_installed("modeldata")
  cd <- credit_target_data()
  dat <- cd[, c("Status", "Seniority", "Age", "Amount")]
  relabeled <- dat[1:300, ]
  relabeled$Status <- ifelse(relabeled$Status == "bad", "BAD", "good")
  expect_error(
    suppressMessages(suppressWarnings(obwoe_scorecard(dat, "Status",
      seed = 3, event_level = "first", validation = list(v = relabeled)
    ))),
    "Sample 'v': target 'Status' has value(s) 'BAD' not among the training levels",
    fixed = TRUE
  )
  numeric01 <- dat[1:300, ]
  numeric01$Status <- as.integer(numeric01$Status == "bad")
  expect_error(
    suppressMessages(suppressWarnings(obwoe_scorecard(dat, "Status",
      seed = 3, validation = list(v = numeric01)
    ))),
    "Sample 'v': target 'Status' has value(s) '0', '1' not among the training levels",
    fixed = TRUE
  )
})
