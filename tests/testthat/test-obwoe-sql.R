# Arquivo pesado: roda no CI e localmente (NOT_CRAN=true), mas não no CRAN,
# para manter o check do CRAN abaixo de 10 minutos no Windows.
skip_on_cran()

# ===========================================================================#
# obwoe_sql(): SQL code generation
#
# The generated text is not compared against the code that produced it. It is
# parsed and executed by the small CASE interpreter in
# helper-germancredit.R, then the resulting bin assignment is checked against
# the counts the binning algorithm itself reported. A wrong boundary, a
# mis-escaped literal or a mishandled NULL therefore surfaces as a wrong bin
# assignment, not as a string diff.
# ===========================================================================#

# The fits below are not about bin sizes: obwoe() runs without the
# binning-constraints warning, every other warning stays visible.
obwoe <- function(...) quiet_constraints(OptimalBinningWoE::obwoe(...))

# German Credit with missing values in two numerical and two categorical
# features, so the fitted bins include missing-value bins.
german_with_na <- function() {
  df <- german_credit()
  set.seed(31)
  for (f in c("duration", "amount", "purpose", "savings")) {
    df[[f]][sample(nrow(df), 25)] <- NA
  }
  df
}

test_that("generated SQL reproduces the fitted bins on German Credit", {
  skip_if_no_german()
  df <- german_with_na()
  feats <- setdiff(names(df), "target")

  numeric_feats <- feats[vapply(feats, function(f) is.numeric(df[[f]]), logical(1))]

  # "ir" is numeric-only; the rest handle both feature types.
  cases <- list(
    jedi = feats, mob = feats, dp = feats, cm = feats, udt = feats,
    ir = numeric_feats
  )

  for (alg in names(cases)) {
    use <- cases[[alg]]
    model <- suppressWarnings(obwoe(df,
      target = "target", feature = use,
      algorithm = alg, max_bins = 6
    ))
    problems <- sql_reproduces_bin_counts(model, df, use)
    expect_equal(problems, character(0), info = alg)
  }
})


test_that("cascading and fully-bounded predicates agree exactly", {
  skip_if_no_german()
  df <- german_credit()
  feats <- setdiff(names(df), "target")
  model <- obwoe(df, target = "target", feature = feats, max_bins = 7)

  a <- obwoe_sql(model,
    output = "woe", style = "case", comment = FALSE,
    quote_identifiers = "never", explicit_bounds = TRUE
  )
  b <- obwoe_sql(model,
    output = "woe", style = "case", comment = FALSE,
    quote_identifiers = "never", explicit_bounds = FALSE
  )
  expect_setequal(names(a), names(b))

  for (f in feats) {
    alias <- paste0(f, "_woe")
    if (!alias %in% names(a)) next
    va <- sql_eval_case_num(a[[alias]], df[[f]], f)
    vb <- sql_eval_case_num(b[[alias]], df[[f]], f)
    expect_equal(va, vb, info = f)
  }

  # Fully-bounded form states both limits; the cascading form does not
  num <- feats[vapply(feats, function(f) is.numeric(df[[f]]), logical(1))][1]
  expect_match(a[[paste0(num, "_woe")]], " AND ")
  expect_false(grepl(" AND ", b[[paste0(num, "_woe")]]))
})


test_that("the WoE emitted by SQL equals the WoE applied in R", {
  skip_if_no_german()
  df <- german_with_na()
  feats <- setdiff(names(df), "target")
  model <- obwoe(df, target = "target", feature = feats, max_bins = 6)

  scored <- obwoe_apply(df, model)
  cases <- obwoe_sql(model,
    output = "woe", style = "case",
    comment = FALSE, quote_identifiers = "never"
  )

  for (f in feats) {
    alias <- paste0(f, "_woe")
    if (!alias %in% names(cases)) next
    got <- sql_eval_case_num(cases[[alias]], df[[f]], f)
    ref <- scored[[alias]]
    expect_equal(got, ref,
      tolerance = sql_read_tolerance(),
      info = sql_woe_mismatch(f, cases[[alias]], got, ref)
    )
  }
})


test_that("values sitting exactly on a cut point fall in the lower bin", {
  # (a, b] means the upper bound belongs to the bin: an observation equal to a
  # cut point must be scored by the bin that ends there.
  set.seed(13)
  n <- 3000
  x <- rep(c(1, 2, 3, 4, 5), length.out = n)
  df <- data.frame(
    x = x,
    target = rbinom(n, 1, c(0.1, 0.2, 0.35, 0.5, 0.7)[x])
  )
  model <- obwoe(df, target = "target", min_bins = 3, max_bins = 5)
  cp <- sort(unique(model$results$x$cutpoints))
  skip_if(length(cp) == 0, "no cut points produced")

  case <- obwoe_sql(model,
    output = "index", style = "case",
    comment = FALSE, quote_identifiers = "never"
  )[["x_idx"]]

  probe <- c(cp, cp - .Machine$double.eps^0.5, cp + .Machine$double.eps^0.5)
  got <- sql_eval_case_num(case, probe, "x")
  ref <- cut(probe,
    breaks = c(-Inf, cp, Inf), labels = FALSE,
    right = TRUE, include.lowest = TRUE
  )
  expect_equal(got, as.numeric(ref))

  # explicitly: a value equal to cp[1] belongs to bin 1, not bin 2
  expect_equal(sql_eval_case_num(case, cp[1], "x"), 1)
})


test_that("boundaries hold for cut points that need full double precision", {
  # The cut points above are small integers, which any literal writer renders
  # exactly. Cut points taken from continuous data need all 17 significant
  # digits, and a literal one bit short pushes the boundary observation into
  # the next bin.
  set.seed(37)
  n <- 900
  x <- rnorm(n)
  df <- data.frame(x = x, target = rbinom(n, 1, stats::plogis(x)))
  model <- obwoe(df, target = "target")
  skip_if(!is.null(model$results$x$error), "binning failed")
  cp <- sort(unique(model$results$x$cutpoints))
  skip_if(length(cp) == 0, "no cut points produced")
  skip_if(!any(x %in% cp), "no cut point coincides with an observation")

  cases <- obwoe_sql(model,
    output = "index", style = "case",
    comment = FALSE, quote_identifiers = "never"
  )
  skip_if(!"x_idx" %in% names(cases), "no SQL expression produced")
  case <- cases[["x_idx"]]

  expect_equal(sql_eval_case_num(case, cp, "x"), as.numeric(seq_along(cp)))
  expect_equal(
    sql_eval_case_num(case, x, "x"),
    as.numeric(cut(x,
      breaks = c(-Inf, cp, Inf), labels = FALSE,
      right = TRUE, include.lowest = TRUE
    ))
  )
})


test_that("cut points survive the decimal round trip exactly", {
  f <- OptimalBinningWoE:::.ob_sql_num

  tricky <- c(
    0.1, 0.3, 1 / 3, 2 / 3, 4049.5, 1e-9, 1e9, -1e-7,
    pi, exp(1), 0.1 + 0.2, 1234567.891, -0.0000001234,
    .Machine$double.eps, 1 - .Machine$double.eps
  )
  lit <- f(tricky)
  expect_equal(as.numeric(lit), tricky, tolerance = sql_read_tolerance())

  # No scientific notation: dialects disagree on how such literals are typed
  expect_false(any(grepl("e", lit, ignore.case = TRUE)))

  # A cut point that loses a single bit moves observations across a boundary,
  # so the round trip is checked in bulk rather than on hand-picked values,
  # including platforms whose long double is no wider than a double.
  set.seed(4049)
  bulk <- c(
    rnorm(2000), rnorm(500) / 1e6, runif(500, -1e6, 1e6),
    seq(-3, 3, length.out = 500), 0
  )
  lit_bulk <- f(bulk)
  expect_equal(as.numeric(lit_bulk), bulk, tolerance = sql_read_tolerance())
  expect_false(any(grepl("e", lit_bulk, ignore.case = TRUE)))

  # Negative zero is written as "0". SQL has no signed zero to write it into,
  # and the two compare equal as numbers, so this loses nothing -- but it is
  # not bit-identical, which is why it is asserted on the literal instead of
  # being folded into the round trip above.
  expect_equal(f(-0), "0")

  # NA and infinities degrade safely
  expect_equal(f(NA_real_), "NULL")
  expect_equal(f(c(-Inf, Inf)), c("-1e308", "1e308"))
  expect_equal(f(numeric(0)), character(0))
  expect_equal(f(c(NA, Inf, 0, 0.5)), c("NULL", "1e308", "0", "0.5"))

  # Rounding is opt-in and counts decimal places, including past the seven
  # significant digits R prints by default
  expect_equal(f(pi, digits = 3), "3.142")
  expect_equal(f(1234.5678901234, digits = 8), "1234.56789012")
  expect_equal(f(c(2.5, -0.0001), digits = 2), c("2.5", "0"))
})


test_that("the evaluator reads a literal back to the double a database would", {
  # The boundary tests above are only as trustworthy as the reader underneath
  # them. `as.numeric()` is not that reader: it accumulates decimal digits in
  # `LDOUBLE`, so where R is built without long double support it lands a few
  # ULP out on a seventeen-digit literal, and where `LDOUBLE` is 80 bits it can
  # double-round a shorter one. Either way an observation sitting exactly on a
  # cut point crosses into the next bin and the SQL takes the blame for it.
  f <- OptimalBinningWoE:::.ob_sql_num

  set.seed(2026)
  v <- c(
    rnorm(2000), runif(500, -1, 1), rnorm(300) * 1e6, rnorm(300) * 1e-8,
    seq(-3, 3, length.out = 200), (1:200) / 8, (1:200) / 100,
    0.1, 0.3, 1 / 3, pi, exp(1), 4049.5, 1e-9, 1e9, -1e-7,
    .Machine$double.eps, 1 - .Machine$double.eps
  )
  expect_identical(sql_read_number(f(v)), v)

  # Literals the writer never produces are left to as.numeric()
  expect_identical(sql_read_number(c("NULL", "abc")), c(NA_real_, NA_real_))
  expect_identical(sql_read_number(f(c(-Inf, Inf, 0, NA))), c(-1e308, 1e308, 0, NA))

  # A literal one digit short names a different double, and still says so
  short <- sub("[0-9]$", "", f(0.43675438268898403))
  expect_false(sql_read_number(short) == 0.43675438268898403)
})


test_that("string literals are escaped for the target dialect", {
  esc <- OptimalBinningWoE:::.ob_sql_str
  ansi <- OptimalBinningWoE:::.ob_sql_dialect("ansi")
  mysql <- OptimalBinningWoE:::.ob_sql_dialect("mysql")

  expect_equal(esc("O'Brien", ansi), "'O''Brien'")
  expect_equal(esc("a''b", ansi), "'a''''b'")
  expect_equal(esc('say "hi"', ansi), "'say \"hi\"'")

  # Backslash is literal under ANSI and an escape character under MySQL
  expect_equal(esc("a\\b", ansi), "'a\\b'")
  expect_equal(esc("a\\b", mysql), "'a\\\\b'")

  # Round trip through the reader
  expect_equal(sql_parse_strings(esc("O'Brien", ansi)), "O'Brien")
  expect_equal(sql_parse_strings(esc("a, b", ansi)), "a, b")
})


test_that("awkward category names are matched exactly", {
  set.seed(17)
  n <- 3000
  cats <- c(
    "O'Brien", "a\\b", "50% off", "say \"hi\"", "acentuacao",
    "  padded  ", "x;y", "tab\there", "UPPER", "upper"
  )
  g <- sample(cats, n, TRUE)
  df <- data.frame(
    g = g,
    target = rbinom(n, 1, plogis(-0.4 + 0.8 * (g %in% cats[1:3]))),
    stringsAsFactors = FALSE
  )

  model <- obwoe(df, target = "target", max_bins = 10)
  skip_if(!is.null(model$results$g$error), "binning failed on the constructed case")

  expect_equal(sql_reproduces_bin_counts(model, df, "g"), character(0))

  # Whitespace is significant: a padded category must not be trimmed away
  case <- obwoe_sql(model,
    output = "bin", style = "case", comment = FALSE,
    quote_identifiers = "never"
  )[["g_bin"]]
  expect_true(grepl("'  padded  '", case, fixed = TRUE))
  expect_equal(sql_eval_case_str(case, "  padded  ", "g"),
    grep("padded", model$results$g$bin, value = TRUE)[1],
    ignore_attr = TRUE
  )
  # Trimming is opt-in, for a database column that holds the unpadded form
  trimmed <- obwoe_sql(model,
    output = "bin", style = "case", comment = FALSE,
    quote_identifiers = "never", trim_categories = TRUE
  )[["g_bin"]]
  expect_true(grepl("'padded'", trimmed, fixed = TRUE))

  # Case is significant too
  expect_false(identical(
    sql_eval_case_str(case, "UPPER", "g"),
    sql_eval_case_str(case, "upper", "g")
  ))
})


test_that("NULL never leaks into a comparison branch", {
  skip_if_no_german()
  df <- german_credit()
  # Pooling off: no bin holds the pooled rare levels, so ELSE is unseen_value.
  model <- obwoe(df,
    target = "target", feature = c("duration", "purpose"),
    max_bins = 5, control = control.obwoe(min_level_count = 0)
  )

  cases <- obwoe_sql(model,
    output = "woe", style = "case", comment = FALSE,
    quote_identifiers = "never", na_value = -99, unseen_value = -99
  )

  # The IS NULL branch must be the first WHEN of every expression
  for (nm in names(cases)) {
    first_when <- grep("^\\s*WHEN ", strsplit(cases[[nm]], "\n")[[1L]],
      value = TRUE
    )[1L]
    expect_match(first_when, "IS NULL")
  }

  expect_equal(sql_eval_case_num(cases[["duration_woe"]], NA_real_, "duration"), -99)
  expect_equal(sql_eval_case_num(cases[["purpose_woe"]], NA_character_, "purpose"), -99)

  # Unseen categories fall through to ELSE, not to a neighboring bin
  expect_equal(
    sql_eval_case_num(cases[["purpose_woe"]], "never-seen", "purpose"), -99
  )
})


test_that("NULL is routed to the missing bin when the binner created one", {
  set.seed(23)
  n <- 2000
  g <- sample(c("lo", "mid", "hi"), n, TRUE)
  df <- data.frame(
    g = g,
    target = rbinom(n, 1, plogis(-0.4 + 0.8 * (g == "hi"))),
    stringsAsFactors = FALSE
  )
  df$g[1:300] <- NA

  model <- obwoe(df, target = "target", max_bins = 5)
  bins <- model$results$g$bin
  skip_if(!any(grepl("NA", bins, fixed = TRUE)), "no missing bin was created")

  na_woe <- model$results$g$woe[grep("NA", bins, fixed = TRUE)[1L]]

  on <- obwoe_sql(model,
    output = "woe", style = "case", comment = FALSE,
    quote_identifiers = "never", null_to_na_bin = TRUE
  )[["g_woe"]]
  expect_equal(sql_eval_case_num(on, NA_character_, "g"), na_woe)

  off <- obwoe_sql(model,
    output = "woe", style = "case", comment = FALSE,
    quote_identifiers = "never", null_to_na_bin = FALSE, na_value = 0
  )[["g_woe"]]
  expect_equal(sql_eval_case_num(off, NA_character_, "g"), 0)

  # With NULLs mapped to the missing bin, the SQL reproduces the fitted counts
  ref <- df
  ref$g[is.na(ref$g)] <- "NA"
  expect_equal(sql_reproduces_bin_counts(model, ref, "g"), character(0))
})


test_that("identifier quoting follows the dialect and the mode", {
  ident <- OptimalBinningWoE:::.ob_sql_ident
  ansi <- OptimalBinningWoE:::.ob_sql_dialect("ansi")
  ms <- OptimalBinningWoE:::.ob_sql_dialect("sqlserver")
  my <- OptimalBinningWoE:::.ob_sql_dialect("mysql")

  expect_equal(ident("plain_col", ansi, "auto"), "plain_col")
  expect_equal(ident("plain_col", ansi, "always"), "\"plain_col\"")
  expect_equal(ident("plain_col", ms, "always"), "[plain_col]")
  expect_equal(ident("plain_col", my, "always"), "`plain_col`")

  # Reserved words and awkward names are quoted even in auto mode
  expect_equal(ident("select", ansi, "auto"), "\"select\"")
  expect_equal(ident("ORDER", ansi, "auto"), "\"ORDER\"")
  expect_equal(ident("my col", ansi, "auto"), "\"my col\"")
  expect_equal(ident("2fast", ansi, "auto"), "\"2fast\"")
  expect_equal(ident("never quoted", ansi, "never"), "never quoted")

  # Qualified names are quoted part by part
  expect_equal(ident("schema.table", ansi, "always"), "\"schema\".\"table\"")
  expect_equal(ident("db.select", ansi, "auto"), "db.\"select\"")

  # An embedded delimiter is doubled
  expect_equal(ident("we\"ird", ansi, "auto"), "\"we\"\"ird\"")
})


test_that("reserved-word columns produce runnable predicates", {
  set.seed(29)
  n <- 1500
  df <- data.frame(order = rnorm(n))
  df$target <- rbinom(n, 1, plogis(df$order))

  model <- obwoe(df, target = "target", feature = "order", max_bins = 4)
  case <- obwoe_sql(model,
    output = "index", style = "case", comment = FALSE
  )[["order_idx"]]

  expect_true(grepl("\"order\"", case, fixed = TRUE))
  cp <- sort(unique(model$results$order$cutpoints))
  ref <- cut(df$order,
    breaks = c(-Inf, cp, Inf), labels = FALSE,
    right = TRUE, include.lowest = TRUE
  )
  expect_equal(sql_eval_case_num(case, df$order, "order"), as.numeric(ref))
})


test_that("assembly styles produce the expected statement shapes", {
  skip_if_no_german()
  df <- german_credit()
  model <- obwoe(df, target = "target", feature = c("duration", "purpose"))

  sel <- obwoe_sql(model, table = "credit.app", keep_columns = "target")
  expect_s3_class(sel, "obwoe_sql")
  expect_length(sel, 1L)
  expect_match(as.character(sel), "^--")
  expect_match(as.character(sel), "SELECT")
  expect_match(as.character(sel), "FROM credit\\.app")
  expect_match(as.character(sel), ";$")

  bare <- obwoe_sql(model, table = "t", comment = FALSE)
  expect_match(as.character(bare), "^SELECT")

  cte <- obwoe_sql(model, table = "t", style = "cte", view_name = "w", comment = FALSE)
  expect_match(as.character(cte), "^WITH w AS \\(")
  expect_match(as.character(cte), "SELECT \\* FROM w;$")

  vw <- obwoe_sql(model, table = "t", style = "view", view_name = "v", comment = FALSE)
  expect_match(as.character(vw), "^CREATE OR REPLACE VIEW v AS")

  # SQL Server has no CREATE OR REPLACE VIEW; it has CREATE OR ALTER VIEW.
  vsrv <- obwoe_sql(model,
    table = "t", style = "view", view_name = "v",
    dialect = "sqlserver", comment = FALSE
  )
  expect_match(as.character(vsrv), "^CREATE OR ALTER VIEW v AS")
  expect_false(grepl("OR REPLACE", as.character(vsrv)))

  cs <- obwoe_sql(model, style = "case", comment = FALSE)
  expect_length(cs, 2L)
  expect_setequal(names(cs), c("duration_woe", "purpose_woe"))
  # No column alias; the only AS left is the cast of the "NA" level.
  expect_false(any(grepl("END AS ", cs)))
  expect_identical(lengths(regmatches(cs, gregexpr(" AS ", cs))), c(duration_woe = 0L, purpose_woe = 1L))
  expect_false(any(grepl("SELECT", cs)))
})


test_that("output modes emit the requested columns", {
  skip_if_no_german()
  df <- german_credit()
  model <- obwoe(df, target = "target", feature = "duration", max_bins = 5)

  expect_equal(names(obwoe_sql(model, style = "case")), "duration_woe")
  expect_equal(
    names(obwoe_sql(model, style = "case", output = "bin")), "duration_bin"
  )
  expect_equal(
    names(obwoe_sql(model, style = "case", output = "index")), "duration_idx"
  )
  expect_equal(
    names(obwoe_sql(model, style = "case", output = "both")),
    c("duration_bin", "duration_woe")
  )

  # Custom suffixes
  expect_equal(
    names(obwoe_sql(model, style = "case", suffix_woe = "__W")), "duration__W"
  )

  # index output enumerates the bins in fitted order
  idx <- obwoe_sql(model,
    style = "case", output = "index", comment = FALSE,
    quote_identifiers = "never"
  )[["duration_idx"]]
  got <- sql_eval_case_num(idx, df$duration, "duration")
  expect_setequal(unique(got), seq_along(model$results$duration$bin))
})


test_that("feature filtering integrates with obwoe_select", {
  skip_if_no_german()
  df <- german_credit()
  model <- obwoe(df, target = "target", max_bins = 6)
  sel <- as.data.frame(obwoe_select(model))
  keep <- sel$feature[sel$selected]
  skip_if(length(keep) == 0, "nothing was selected")

  cases <- obwoe_sql(model, features = keep, style = "case", comment = FALSE)
  expect_setequal(names(cases), paste0(keep, "_woe"))

  expect_error(
    obwoe_sql(model, features = "not_a_variable"),
    "not present in the fitted binning"
  )
})


test_that("digits rounds the emitted literals", {
  skip_if_no_german()
  df <- german_credit()
  model <- obwoe(df, target = "target", feature = "duration", max_bins = 5)

  exact <- obwoe_sql(model, style = "case", comment = FALSE)[["duration_woe"]]
  short <- obwoe_sql(model,
    style = "case", comment = FALSE, digits = 4
  )[["duration_woe"]]

  expect_gt(nchar(exact), nchar(short))
  decimals <- regmatches(short, gregexpr("\\.[0-9]+", short))[[1L]]
  expect_true(all(nchar(decimals) - 1L <= 4L))
})


test_that("the header comment records the provenance of the code", {
  skip_if_no_german()
  df <- german_credit()
  model <- obwoe(df, target = "target", feature = "age", algorithm = "mob")

  sql <- as.character(obwoe_sql(model, table = "t"))
  expect_match(sql, "OptimalBinningWoE")
  expect_match(sql, as.character(utils::packageVersion("OptimalBinningWoE")),
    fixed = TRUE
  )
  expect_match(sql, "mob")
  expect_match(sql, "(lower, upper]", fixed = TRUE)

  expect_false(grepl("^--", as.character(
    obwoe_sql(model, table = "t", comment = FALSE)
  )))
})


test_that("SQL can be written to a file", {
  skip_if_no_german()
  df <- german_credit()
  model <- obwoe(df, target = "target", feature = "age")
  path <- tempfile(fileext = ".sql")
  on.exit(unlink(path), add = TRUE)

  sql <- obwoe_sql(model, table = "t", file = path)
  expect_true(file.exists(path))
  expect_equal(
    paste(readLines(path), collapse = "\n"),
    as.character(sql)
  )
})


test_that("the print method echoes the statement verbatim", {
  skip_if_no_german()
  df <- german_credit()
  model <- obwoe(df, target = "target", feature = "age")

  sql <- obwoe_sql(model, table = "t", comment = FALSE)
  expect_output(print(sql), "SELECT")
  expect_output(res <- print(sql))
  expect_identical(res, sql)

  cases <- obwoe_sql(model, style = "case", comment = FALSE)
  expect_output(print(cases), "age_woe")
  expect_output(print(cases), "CASE")
})


test_that("input validation rejects malformed arguments", {
  df <- data.frame(x = rnorm(400))
  df$target <- rbinom(400, 1, plogis(df$x))
  model <- obwoe(df, target = "target")

  expect_error(obwoe_sql(list()), "must be an 'obwoe' object")
  expect_error(obwoe_sql(model, table = c("a", "b")), "single character")
  expect_error(obwoe_sql(model, na_value = NA), "non-missing number")
  expect_error(obwoe_sql(model, digits = -1), "non-negative integer")
  expect_error(obwoe_sql(model, explicit_bounds = "yes"), "logical")
  expect_error(obwoe_sql(model, null_to_na_bin = 1), "logical")
  expect_error(obwoe_sql(model, trim_categories = "no"), "logical")
  expect_error(obwoe_sql(model, keep_columns = 1), "character vector")
  expect_error(obwoe_sql(model, features = 1), "character vector")
  expect_error(obwoe_sql(model, dialect = "nosuchdb"))
  expect_error(obwoe_sql(model, style = "nope"))
})


test_that("features whose binning failed are skipped with a warning", {
  df <- data.frame(
    good = rnorm(400),
    broken = c(NA_real_, rnorm(399)),
    target = rbinom(400, 1, 0.4)
  )
  model <- suppressWarnings(obwoe(df, target = "target"))
  skip_if(!any(model$summary$error), "no feature failed in this fit")

  expect_warning(
    cases <- obwoe_sql(model, style = "case", comment = FALSE),
    "no valid binning"
  )
  expect_equal(names(cases), "good_woe")

  # If nothing is left, that is an error rather than an empty statement
  broken_only <- model
  broken_only$results <- model$results["broken"]
  expect_error(
    suppressWarnings(obwoe_sql(broken_only, style = "case")),
    "No feature produced a valid SQL expression"
  )
})


test_that("a single-bin numerical feature emits a constant expression", {
  set.seed(31)
  n <- 400
  df <- data.frame(flat = rep(2.5, n), target = rbinom(n, 1, 0.3))
  model <- suppressWarnings(obwoe(df, target = "target"))
  skip_if(!is.null(model$results$flat$error), "binning failed")
  skip_if(length(model$results$flat$bin) != 1L, "more than one bin produced")

  case <- obwoe_sql(model,
    style = "case", comment = FALSE,
    quote_identifiers = "never"
  )[["flat_woe"]]
  expect_equal(
    sql_eval_case_num(case, c(-1e6, 2.5, 1e6), "flat"),
    rep(model$results$flat$woe[1L], 3L)
  )
  expect_equal(sql_eval_case_num(case, NA_real_, "flat"), 0)
})


test_that("multinomial models require an explicit class", {
  set.seed(37)
  n <- 900
  df <- data.frame(x = rnorm(n), y = sample(0:2, n, TRUE))
  model <- obwoe(df, target = "y")
  expect_equal(model$target_type, "multinomial")

  expect_warning(
    expect_error(obwoe_sql(model, style = "case"), "No feature produced"),
    "class_index"
  )

  cases <- obwoe_sql(model, style = "case", comment = FALSE, class_index = 2L)
  expect_equal(names(cases), "x_woe")
  expect_equal(
    sql_eval_case_num(cases[["x_woe"]], df$x, "x"),
    model$results$x$woe[
      cut(df$x,
        breaks = c(-Inf, sort(unique(model$results$x$cutpoints)), Inf),
        labels = FALSE, right = TRUE, include.lowest = TRUE
      ), 2L
    ]
  )

  # Bin labels do not depend on the class, so they need no class_index
  expect_equal(
    names(obwoe_sql(model, style = "case", output = "bin")), "x_bin"
  )
})


test_that("a prepped step_obwoe recipe can be exported", {
  skip_if_not_installed("recipes")
  skip_if_no_german()
  df <- german_credit()
  df$target <- factor(df$target, levels = c(0, 1))

  rec <- recipes::recipe(target ~ duration + purpose + age, data = df)
  rec <- step_obwoe(rec, recipes::all_predictors(),
    outcome = "target", max_bins = 5
  )
  prepped <- recipes::prep(rec, training = df)

  cases <- obwoe_sql(prepped, style = "case", comment = FALSE)
  expect_true(all(c("duration_woe", "purpose_woe", "age_woe") %in% names(cases)))

  # The step and the model agree on the mapping
  model <- obwoe(df, target = "target", feature = "duration", max_bins = 5)
  direct <- obwoe_sql(model,
    style = "case", comment = FALSE,
    quote_identifiers = "never"
  )[["duration_woe"]]
  from_rec <- obwoe_sql(prepped,
    style = "case", comment = FALSE,
    quote_identifiers = "never"
  )[["duration_woe"]]
  expect_equal(
    sql_eval_case_num(from_rec, df$duration, "duration"),
    sql_eval_case_num(direct, df$duration, "duration")
  )

  expect_error(obwoe_sql(rec), "must be prepped")
})


test_that("all dialects emit syntactically consistent code", {
  skip_if_no_german()
  df <- german_credit()
  model <- obwoe(df,
    target = "target", feature = c("duration", "purpose"),
    max_bins = 5
  )

  dialects <- c(
    "ansi", "postgres", "mysql", "mariadb", "sqlserver", "oracle", "spark",
    "hive", "databricks", "bigquery", "snowflake", "redshift", "duckdb",
    "sqlite"
  )
  for (dl in dialects) {
    sql <- as.character(obwoe_sql(model,
      table = "credit.app", dialect = dl,
      keep_columns = "target", comment = FALSE
    ))
    expect_match(sql, "^SELECT", info = dl)
    expect_match(sql, "FROM credit\\.app", info = dl)
    expect_equal(
      lengths(regmatches(sql, gregexpr("\\bCASE\\b", sql))),
      lengths(regmatches(sql, gregexpr("\\bEND\\b", sql))),
      info = dl
    )
    expect_match(sql, ";$", info = dl)
  }
})

# ---------------------------------------------------------------------------
# obwoe_apply() agrees with obwoe_sql() on missing categoricals
#
# With null_to_na_bin = TRUE (the default), obwoe_sql() routes a NULL
# categorical input to the fitted missing-value bin, and obwoe_apply() uses
# the same bin for NA. The WoE of a missing value must be bit-for-bit what
# the generated SQL's `IS NULL` branch evaluates to.
# ---------------------------------------------------------------------------
test_that("obwoe_apply() reproduces obwoe_sql()'s IS NULL WoE for a real missing-value bin", {
  set.seed(42)
  n <- 2000
  region <- sample(c("hi", "mid", "lo"), n, replace = TRUE, prob = c(0.3, 0.4, 0.3))
  region[sample(n, floor(n * 0.08))] <- NA
  target <- rbinom(n, 1, ifelse(region %in% "hi", 0.5,
    ifelse(is.na(region), 0.35, 0.15)
  ))
  df <- data.frame(region = region, target = target, stringsAsFactors = FALSE)

  model <- obwoe(df, target = "target", feature = "region", algorithm = "jedi")

  # The binner must actually have built a distinct "NA" bin for this test to
  # be meaningful.
  expect_true("NA" %in% model$results$region$bin)
  na_bin_woe <- model$results$region$woe[model$results$region$bin == "NA"]

  # R side: obwoe_apply() on a single missing observation.
  r_woe <- obwoe_apply(
    data.frame(region = NA_character_, stringsAsFactors = FALSE),
    model
  )$region_woe

  # SQL side: the literal the generated CASE expression evaluates to for a
  # NULL input, via the package's own CASE interpreter.
  sql <- obwoe_sql(model, output = "woe", style = "case", comment = FALSE)
  sql_woe <- sql_eval_case_num(sql[["region_woe"]], NA_character_, "region")

  expect_equal(unname(r_woe), na_bin_woe, tolerance = 1e-9)
  expect_equal(unname(sql_woe), na_bin_woe, tolerance = 1e-9)
  expect_equal(unname(r_woe), unname(sql_woe), tolerance = 1e-9)

  # na_woe must still be the fallback when no missing-value bin was fitted
  # (e.g. a feature with no NAs in training).
  df2 <- df[!is.na(df$region), ]
  model2 <- obwoe(df2, target = "target", feature = "region", algorithm = "jedi")
  expect_false("NA" %in% model2$results$region$bin)

  expect_warning(
    r_woe2 <- obwoe_apply(
      data.frame(region = NA_character_, stringsAsFactors = FALSE),
      model2, na_woe = -1.25
    )$region_woe,
    "scored at na_woe = -1.25: region \\(1 rows\\)"
  )
  expect_equal(unname(r_woe2), -1.25)
})

test_that("DuckDB reads every cut point and WoE literal as the fitted double", {
  skip_if_not_installed("duckdb")
  skip_if_not_installed("DBI")
  set.seed(14)
  x <- runif(1500)
  y <- rbinom(1500, 1, plogis(-1 + 2 * x))
  m <- obwoe(data.frame(x = x, y = y), "y", "x", algorithm = "jedi")
  cp <- m$results$x$cutpoints
  # A training value equal to a cut point whose 17-digit decimal DuckDB would
  # read as DECIMAL and round to the next double.
  # Matched on the printed digits: parsing the constant is inexact on some platforms.
  hit <- which(sprintf("%.17g", cp) == "0.22500109602697194")
  expect_length(hit, 1L)
  expect_true(cp[hit] %in% x)
  nd <- data.frame(x = c(cp, x))
  ap <- obwoe_apply(nd, m)
  expect_identical(ap$x_bin[hit], m$results$x$bin[hit])

  con <- duck_connect()
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbWriteTable(con, "t", nd)
  sql <- as.character(obwoe_sql(m, table = "t", dialect = "duckdb", output = "both"))
  expect_match(sql, "x <= 0.22500109602697194e0", fixed = TRUE)
  got <- DBI::dbGetQuery(con, sql)
  expect_identical(got$x_bin, ap$x_bin)
  expect_identical(got$x_woe, ap$x_woe)
  for (eb in c(TRUE, FALSE)) {
    got <- DBI::dbGetQuery(con, as.character(obwoe_sql(m,
      table = "t", dialect = "duckdb", output = "woe", explicit_bounds = eb
    )))
    expect_identical(got$x_woe, ap$x_woe)
  }

  # German credit, numerical and categorical features with missing values.
  skip_if_no_german()
  df <- german_with_na()
  fit <- obwoe(df, "target", c("duration", "amount", "age", "purpose", "savings"))
  ref <- obwoe_apply(df, fit)
  DBI::dbWriteTable(con, "g", df)
  got <- DBI::dbGetQuery(con, as.character(obwoe_sql(fit,
    table = "g", dialect = "duckdb", output = "both"
  )))
  for (f in c("duration", "amount", "age", "purpose", "savings")) {
    expect_identical(got[[paste0(f, "_bin")]], ref[[paste0(f, "_bin")]], info = f)
    expect_identical(got[[paste0(f, "_woe")]], ref[[paste0(f, "_woe")]], info = f)
  }
})

test_that("numeric literals of every dialect read back as the identical double", {
  set.seed(77)
  bits <- as.raw(sample(0:255, 8 * 3000, TRUE))
  v <- readBin(bits, "double", n = 3000, size = 8)
  v <- c(
    v[is.finite(v)], runif(500), rnorm(500) * 1e4, (1:50) / 8, 1:50, -(1:50),
    0, -0, 2^53, 2^53 + 2, 1e22, .Machine$double.xmax, -.Machine$double.xmax,
    .Machine$double.xmin, 5e-324, -5e-324, 2.2250738585072009e-308,
    0.22500109602697194
  )
  normal <- abs(v) >= .Machine$double.xmin
  dialects <- eval(formals(obwoe_sql)$dialect)
  for (dl in dialects) {
    lit <- OptimalBinningWoE:::.ob_sql_num(v, d = OptimalBinningWoE:::.ob_sql_dialect(dl))
    # An inexact parser may overflow or underflow at the extremes; the exact
    # decoder below covers the full range.
    tol <- sql_read_tolerance()
    mid <- if (tol > 0) v == 0 | (abs(v) > 1e-290 & abs(v) < 1e290) else rep(TRUE, length(v))
    expect_equal(as.numeric(lit[mid]), v[mid], tolerance = tol, info = dl)
    expect_identical(sql_read_number(lit[normal]), v[normal], info = dl)
    # Only DuckDB literals carry an exponent.
    expect_identical(all(endsWith(lit, "e0")), dl == "duckdb", info = dl)
    expect_identical(any(grepl("e", lit, fixed = TRUE)), dl == "duckdb", info = dl)
  }
  expect_identical(
    OptimalBinningWoE:::.ob_sql_num(c(NA, -Inf, Inf, -0, 3, 2.3),
      d = OptimalBinningWoE:::.ob_sql_dialect("duckdb")
    ),
    c("NULL", "-1e308", "1e308", "0e0", "3e0", "2.3e0")
  )
  expect_identical(
    OptimalBinningWoE:::.ob_sql_num(c(pi, -0.0001), digits = 3,
      d = OptimalBinningWoE:::.ob_sql_dialect("duckdb")
    ),
    c("3.142e0", "0e0")
  )

  skip_if_not_installed("duckdb")
  skip_if_not_installed("DBI")
  con <- duck_connect()
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  lit <- OptimalBinningWoE:::.ob_sql_num(v, d = OptimalBinningWoE:::.ob_sql_dialect("duckdb"))
  got <- unlist(lapply(split(lit, ceiling(seq_along(lit) / 500)), function(l) {
    q <- paste(sprintf("SELECT %d AS i, %s AS v", seq_along(l), l), collapse = " UNION ALL ")
    r <- DBI::dbGetQuery(con, paste0("SELECT v, typeof(v) AS ty FROM (", q, ") ORDER BY i"))
    expect_true(all(r$ty == "DOUBLE"))
    r$v
  }), use.names = FALSE)
  expect_identical(got, v)
})

test_that("BigQuery compares categorical levels as strings", {
  set.seed(2)
  d <- data.frame(y = rbinom(800, 1, 0.3), code = sample(0:3, 800, TRUE))
  d$y[d$code == 3] <- rbinom(sum(d$code == 3), 1, 0.7)
  m <- obwoe(transform(d, code = factor(code)), "y", "code", algorithm = "jedi")
  sql <- as.character(obwoe_sql(m, style = "case", comment = FALSE, dialect = "bigquery"))
  lines <- trimws(strsplit(sql, "\n", fixed = TRUE)[[1]])
  expect_match(lines[2], "^WHEN code IS NULL THEN ")
  expect_match(lines[3], "^WHEN CAST\\(code AS STRING\\) = 'NA' THEN ")
  cmp <- grep("^WHEN CAST", lines[-(1:3)], value = TRUE)
  expect_length(cmp, length(m$results$code$bin))
  expect_true(all(grepl("^WHEN CAST\\(code AS STRING\\) (= '[0-3]'|IN \\(('[0-3]'(, )?)+\\)) THEN ", cmp)))
  # Other dialects compare the column as it is.
  ansi <- as.character(obwoe_sql(m, style = "case", comment = FALSE, dialect = "ansi"))
  expect_identical(lengths(regmatches(ansi, gregexpr("CAST(", ansi, fixed = TRUE))), 1L)
  expect_match(ansi, "WHEN code (= '[0-3]'|IN \\()")
  # The cast comparisons score as R does.
  ref <- obwoe_apply(data.frame(code = d$code), m)$code_woe
  expect_identical(sql_eval_case_num(sql, d$code, "code"), ref)
})

test_that("the points SQL runs in DuckDB and reproduces the card exactly", {
  skip_if_no_german()
  skip_if_not_installed("duckdb")
  skip_if_not_installed("DBI")
  df <- german_credit()
  sc <- suppressMessages(suppressWarnings(obwoe_scorecard(df,
    target = "target", seed = 11,
    screening = list(top_n = 6)
  )))
  con <- duck_connect()
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbWriteTable(con, "app", df)
  sql <- OptimalBinningWoE:::.ob_points_sql(sc, table = "app", dialect = "duckdb")
  got <- DBI::dbGetQuery(con, sql)
  expect_identical(got$score, unname(predict(sc, df, type = "card")))
})
