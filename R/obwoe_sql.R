# ============================================================================ #
# SQL Code Generation for Fitted WoE Binnings                                  #
# ============================================================================ #

#' @title Internal: SQL Dialect Registry
#'
#' @description
#' Per-dialect syntax facts needed to emit portable, exact SQL: the identifier
#' quoting characters, whether backslashes act as escapes inside string
#' literals, and the statement that (re)creates a view.
#'
#' @param dialect Character string naming the dialect.
#'
#' @return A list with \code{open}, \code{close}, \code{escape_backslash},
#'   \code{create_view}, \code{drop_view} (the view is dropped with
#'   \code{DROP VIEW IF EXISTS} before \code{CREATE VIEW}, for dialects
#'   without \code{CREATE OR REPLACE VIEW}), \code{string_type} (the type a column is cast
#'   to for a comparison with a string literal), \code{double_exponent}
#'   (numeric literals carry an exponent so they are read as DOUBLE),
#'   \code{cast_levels} (categorical levels are compared as text) and
#'   \code{trim_na} (the \code{'NA'} test ignores trailing blanks).
#'
#' @keywords internal
.ob_sql_dialect <- function(dialect) {
  d <- switch(dialect,
    "mysql" = ,
    "mariadb" = ,
    "spark" = ,
    "hive" = ,
    "databricks" = ,
    "bigquery" = list(open = "`", close = "`", escape_backslash = TRUE),
    "sqlserver" = list(open = "[", close = "]", escape_backslash = FALSE),
    # ANSI default: double-quoted identifiers, backslash is an ordinary
    # character inside string literals.
    list(open = "\"", close = "\"", escape_backslash = FALSE)
  )
  # View (re)creation: SQL Server 2016 SP1+ has CREATE OR ALTER VIEW;
  # SQLite and Hive have no OR REPLACE form, so the view is dropped first.
  d$create_view <- switch(dialect,
    "sqlite" = ,
    "hive" = "CREATE VIEW",
    "sqlserver" = "CREATE OR ALTER VIEW",
    "CREATE OR REPLACE VIEW"
  )
  d$drop_view <- dialect %in% c("sqlite", "hive")
  # String type for CAST(<col> AS <type>), so a column of any type compares
  # with a string literal as text.
  d$string_type <- switch(dialect,
    "mysql" = ,
    "mariadb" = "CHAR",
    "spark" = ,
    "hive" = ,
    "databricks" = ,
    "bigquery" = "STRING",
    "sqlserver" = "NVARCHAR(MAX)",
    "oracle" = "VARCHAR2(4000)",
    "redshift" = "VARCHAR(MAX)",
    "sqlite" = "TEXT",
    "VARCHAR"
  )
  # DuckDB reads a decimal literal as DECIMAL, whose conversion to DOUBLE is
  # not correctly rounded; a literal with an exponent is read as DOUBLE.
  d$double_exponent <- identical(dialect, "duckdb")
  # BigQuery does not compare an INT64 column with a STRING literal.
  d$cast_levels <- identical(dialect, "bigquery")
  # Oracle pads a CHAR(n) value with blanks, which survive the cast.
  d$trim_na <- identical(dialect, "oracle")
  d
}


# Statement head that (re)creates view `vn`: CREATE OR REPLACE where the
# dialect has it, otherwise DROP VIEW IF EXISTS followed by CREATE VIEW.
.ob_sql_view_head <- function(vn, d) {
  head <- sprintf("%s %s AS\n", d$create_view, vn)
  if (isTRUE(d$drop_view)) head <- paste0(sprintf("DROP VIEW IF EXISTS %s;\n", vn), head)
  head
}


# Spaces before each WHEN line, from a non-negative whole number.
.ob_sql_indent <- function(indent) {
  if (!is.numeric(indent) || length(indent) != 1L || !is.finite(indent) ||
    indent < 0 || indent != round(indent) || indent > 1000) {
    stop("'indent' must be a single whole number between 0 and 1000.",
      call. = FALSE
    )
  }
  strrep(" ", as.integer(indent))
}


#' @title Internal: Reserved Words Requiring Identifier Quoting
#' @keywords internal
.ob_sql_reserved <- function() {
  c(
    "all", "alter", "and", "any", "as", "asc", "between", "by", "case", "cast",
    "check", "column", "create", "cross", "current", "current_date",
    "current_time", "current_timestamp", "default", "delete", "desc",
    "distinct", "drop", "else", "end", "except", "exists", "false", "for",
    "foreign", "from", "full", "grant", "group", "having", "in", "index",
    "inner", "insert", "intersect", "into", "is", "join", "left", "like",
    "limit", "not", "null", "on", "or", "order", "outer", "primary",
    "references", "right", "select", "set", "some", "table", "then", "to",
    "true", "union", "unique", "update", "user", "using", "values", "view",
    "when", "where", "with"
  )
}


#' @title Internal: Quote a SQL Identifier
#'
#' @param x Character vector of identifiers. Dotted names such as
#'   \code{"schema.table"} are quoted part by part.
#' @param d Dialect list from \code{\link{.ob_sql_dialect}}.
#' @param mode One of \code{"auto"}, \code{"always"}, \code{"never"}.
#'
#' @return Character vector of quoted identifiers.
#'
#' @keywords internal
.ob_sql_ident <- function(x, d, mode = "auto") {
  reserved <- .ob_sql_reserved()

  quote_one <- function(part) {
    needs <- switch(mode,
      "always" = TRUE,
      "never" = FALSE,
      !grepl("^[A-Za-z_][A-Za-z0-9_]*$", part) || tolower(part) %in% reserved
    )
    if (!needs) {
      return(part)
    }
    # Doubling the closing delimiter is the portable way to embed it.
    part <- gsub(d$close, paste0(d$close, d$close), part, fixed = TRUE)
    paste0(d$open, part, d$close)
  }

  vapply(x, function(nm) {
    parts <- strsplit(nm, ".", fixed = TRUE)[[1L]]
    if (length(parts) == 0L) parts <- nm
    paste(vapply(parts, quote_one, character(1)), collapse = ".")
  }, character(1), USE.NAMES = FALSE)
}


#' @title Internal: SQL String Literal
#'
#' @description
#' Wraps a value in single quotes, doubling embedded single quotes as ANSI
#' SQL requires. On dialects where a backslash also escapes inside string
#' literals (MySQL/MariaDB and the Hive family by default) backslashes are
#' doubled as well, so a category such as \code{"a\\b"} survives verbatim.
#'
#' @param x Character vector.
#' @param d Dialect list from \code{\link{.ob_sql_dialect}}.
#'
#' @return Character vector of quoted literals.
#'
#' @keywords internal
.ob_sql_str <- function(x, d) {
  x <- as.character(x)
  x <- gsub("'", "''", x, fixed = TRUE)
  if (isTRUE(d$escape_backslash)) {
    x <- gsub("\\", "\\\\", x, fixed = TRUE)
  }
  paste0("'", x, "'")
}


#' @title Internal: Fixed-Notation Decimal With a Given Number of Decimals
#'
#' @description
#' Formats finite doubles with \code{nd} decimal places and drops the trailing
#' zeros. \code{sprintf()} is used rather than \code{format()} because it
#' delegates to the C library's correctly rounded binary-to-decimal
#' conversion, which behaves identically on every platform R runs on.
#'
#' @param v Numeric vector of finite values.
#' @param nd Number of decimal places; recycled against \code{v}.
#'
#' @return A character vector in plain decimal notation.
#'
#' @keywords internal
.ob_sql_decimal <- function(v, nd) {
  s <- sprintf("%.*f", as.integer(nd), v)
  # Only a string that has a decimal point may lose its trailing zeros; the
  # zeros of an integer-valued literal are digits, not padding.
  dot <- grepl(".", s, fixed = TRUE)
  s[dot] <- sub("\\.?0+$", "", s[dot])
  s[s == "-0" | s == ""] <- "0"
  s
}


#' @title Internal: SQL Numeric Literal That Survives the Round Trip
#'
#' @description
#' Renders a double as a plain decimal string that any conforming reader parses
#' back to the identical binary value. Cut points and WoE values must survive
#' the round trip exactly, otherwise an observation sitting on a boundary could
#' fall into the wrong bin.
#'
#' Seventeen significant digits identify an IEEE 754 double uniquely, so that
#' width is always safe and is what a value falls back to. Shorter strings are
#' preferred when one of them is exact, which keeps a cut point of \code{2.3}
#' reading as \code{2.3}.
#'
#' Whether a shorter string is exact is decided without \code{as.numeric()}.
#' R accumulates decimal digits in \code{long double}, which on aarch64 macOS
#' is no wider than a \code{double}, so there \code{as.numeric()} can land one
#' bit from the nearest double -- accepting a literal that does not round trip
#' and rejecting one that does. A candidate with \code{nd} decimals is instead
#' checked as \code{m / 10^nd}, where \code{m} is its digits read as an
#' integer: while \code{m} is below \eqn{2^{53}} and \code{nd} at most 22
#' both operands are exact, so IEEE 754 gives the correctly rounded quotient --
#' the nearest double to the candidate -- on every platform. Candidates outside
#' those bounds are not judged, they simply lose to the fallback.
#'
#' \code{as.numeric()} still has to agree before a candidate is accepted. It is
#' not trusted to decide, but a literal R itself reads back as a different
#' double would be a poor thing to write into a deployed artifact, and on x86_64
#' its 80-bit division rounded down to 64 bits disagrees with the correctly
#' rounded one about twice in every hundred thousand values.
#'
#' For a dialect with \code{double_exponent} (DuckDB) the literal gets the
#' suffix \code{e0}: DuckDB reads a plain decimal as DECIMAL and converts it
#' to the nearest DOUBLE only approximately, but reads a literal with an
#' exponent as DOUBLE, correctly rounded.
#'
#' @param x Numeric vector.
#' @param digits Optional integer. When supplied, values are written with that
#'   many decimal places instead of at full precision.
#' @param d Optional dialect list from \code{\link{.ob_sql_dialect}}.
#'
#' @return Character vector of SQL numeric literals.
#'
#' @keywords internal
.ob_sql_num <- function(x, digits = NULL, d = NULL) {
  out <- .ob_sql_num_plain(x, digits)
  if (isTRUE(d$double_exponent)) {
    # Finite values only: NULL stays NULL and +/-1e308 has its exponent.
    plain <- out != "NULL" & !grepl("e", out, fixed = TRUE)
    out[plain] <- paste0(out[plain], "e0")
  }
  out
}


# Decimal literal of .ob_sql_num() before any dialect suffix.
.ob_sql_num_plain <- function(x, digits = NULL) {
  v <- as.numeric(x)
  out <- character(length(v))
  if (length(v) == 0L) {
    return(out)
  }

  na <- is.na(v)
  out[na] <- "NULL"
  inf <- !na & is.infinite(v)
  out[inf] <- ifelse(v[inf] > 0, "1e308", "-1e308")
  todo <- which(!na & !inf)

  if (!is.null(digits)) {
    out[todo] <- .ob_sql_decimal(v[todo], digits)
    return(out)
  }

  zero <- todo[v[todo] == 0]
  out[zero] <- "0"
  todo <- setdiff(todo, zero)
  if (length(todo) == 0L) {
    return(out)
  }

  # Decimals needed for 17 significant digits. The exponent is read off the
  # rendering itself: log10() would be a guess that can be one out at a power
  # of ten, and one digit short is a literal that does not identify the
  # double.
  sci <- sprintf("%.16e", v[todo])
  full <- pmax(0L, 16L - as.integer(substring(sci, regexpr("e", sci) + 1L)))
  names(full) <- as.character(todo)

  pending <- todo
  for (nd in 0:min(22L, max(full))) {
    if (length(pending) == 0L) {
      break
    }
    cand <- .ob_sql_decimal(v[pending], nd)
    # Digits as an integer: dropping the point multiplies by 10^nd exactly.
    m <- as.numeric(sub(".", "", cand, fixed = TRUE))
    ok <- abs(m) < 9007199254740992 & m / 10^nd == v[pending] &
      as.numeric(cand) == v[pending]
    out[pending[ok]] <- cand[ok]
    pending <- pending[!ok]
  }
  if (length(pending) > 0L) {
    out[pending] <- .ob_sql_decimal(v[pending], full[as.character(pending)])
  }
  out
}


#' @title Internal: Normalize Supported Inputs to a Binning Specification
#'
#' @description
#' Accepts an \code{"obwoe"} object, a prepped \code{"step_obwoe"} step, or a
#' prepped \pkg{recipes} recipe containing one, and returns a uniform list of
#' per-feature binning specifications.
#'
#' @param obj The input object.
#'
#' @return A named list; each element holds \code{type}, \code{bin},
#'   \code{woe}, \code{iv}, \code{total_iv}, \code{cutpoints},
#'   \code{is_na_bin}, \code{is_special_bin}, \code{special_value},
#'   \code{other_label} and \code{error}.
#'
#' @keywords internal
.ob_sql_spec <- function(obj) {
  if (inherits(obj, "obwoe")) {
    summ_iv <- obj$summary$total_iv[match(names(obj$results), obj$summary$feature)]
    out <- Map(function(r, siv) {
      list(
        type = r$type,
        bin = r$bin,
        woe = r$woe,
        iv = r$iv,
        total_iv = .ob_total_iv(r, siv),
        cutpoints = r$cutpoints,
        is_na_bin = r$is_na_bin,
        is_special_bin = r$is_special_bin,
        special_value = r$special_value,
        other_label = r$other_label,
        error = if (!is.null(r$error)) as.character(r$error)[1L] else NULL
      )
    }, obj$results, if (length(summ_iv)) summ_iv else list(NULL))
    names(out) <- names(obj$results)
    return(out)
  }

  if (inherits(obj, "recipe")) {
    steps <- Filter(function(s) inherits(s, "step_obwoe"), obj$steps)
    if (length(steps) == 0L) {
      stop("The supplied recipe contains no step_obwoe() step.")
    }
    specs <- lapply(steps, .ob_sql_spec)
    out <- do.call(c, specs)
    if (anyDuplicated(names(out))) {
      stop("The supplied recipe bins the same variable in more than one step.")
    }
    return(out)
  }

  if (inherits(obj, "step_obwoe")) {
    if (!isTRUE(obj$trained)) {
      stop("The step_obwoe() step must be prepped before SQL can be generated.")
    }
    out <- lapply(obj$binning_results, function(r) {
      list(
        type = r$type, bin = r$bin, woe = r$woe, iv = r$iv,
        total_iv = .ob_total_iv(r), cutpoints = r$cutpoints,
        is_na_bin = r$is_na_bin, is_special_bin = r$is_special_bin,
        special_value = r$special_value,
        other_label = r$other_label, error = NULL
      )
    })
    names(out) <- names(obj$binning_results)
    return(out)
  }

  stop(
    "'obj' must be an 'obwoe' object, a prepped 'step_obwoe' step, or a ",
    "prepped recipe containing one."
  )
}


#' @title Internal: CASE Expression for a Single Feature
#'
#' @param spec One element of \code{\link{.ob_sql_spec}}.
#' @param feature Feature name (unquoted).
#' @param col Quoted column reference used inside the predicates.
#' @param d Dialect list.
#' @param values Character vector of THEN literals, one per bin (numerical:
#'   one per interval, in order).
#' @param else_value Character scalar used by the ELSE branch.
#' @param null_value Character scalar returned when the column is NULL.
#' @param explicit_bounds Logical; emit fully qualified interval predicates.
#' @param indent Character string prefixed to each WHEN line.
#' @param bin_separator Separator inside merged categorical bin labels.
#' @param trim_categories Logical; strip surrounding whitespace from category
#'   names after splitting a merged bin label.
#' @param special_values Numeric codes of the special-value bins of a
#'   numerical feature.
#' @param special_then Character THEN literals of those bins.
#'
#' @return A character scalar holding the CASE expression.
#'
#' @keywords internal
.ob_sql_case <- function(spec, feature, col, d, values, else_value, null_value,
                         explicit_bounds, indent, bin_separator,
                         trim_categories = FALSE,
                         special_values = numeric(0),
                         special_then = character(0)) {
  # A categorical result that flags its missing-value bin treats the level
  # "NA" as missing, so that level gets the value of NULL. The column is cast
  # to text: a numeric column would otherwise convert 'NA' to a number.
  sp <- .ob_special_bins(spec, bin_separator)
  cat_flagged <- sp$flagged && !identical(spec$type, "numerical")
  lines <- c("CASE")
  lines <- c(lines, sprintf("%sWHEN %s IS NULL THEN %s", indent, col, null_value))
  if (cat_flagged) {
    na_test <- sprintf("CAST(%s AS %s)", col, d$string_type)
    if (isTRUE(d$trim_na)) na_test <- sprintf("RTRIM(%s)", na_test)
    lines <- c(lines, sprintf(
      "%sWHEN %s = %s THEN %s", indent, na_test, .ob_sql_str("NA", d), null_value
    ))
  }

  if (identical(spec$type, "numerical")) {
    # Special codes, by exact equality, before any interval.
    if (length(special_values) > 0L) {
      lines <- c(lines, sprintf(
        "%sWHEN %s = %s THEN %s", indent, col,
        .ob_sql_num(special_values, d = d), special_then
      ))
    }
    cp <- spec$cutpoints
    cp <- if (is.null(cp)) numeric(0) else sort(unique(as.numeric(cp)))
    k <- length(values)

    if (k == 1L) {
      return(paste(c(lines, sprintf("%sELSE %s", indent, values[1L]), "END"),
        collapse = "\n"
      ))
    }

    lit <- .ob_sql_num(cp, d = d)

    for (i in seq_len(k - 1L)) {
      pred <- if (explicit_bounds && i > 1L) {
        sprintf("%s > %s AND %s <= %s", col, lit[i - 1L], col, lit[i])
      } else {
        sprintf("%s <= %s", col, lit[i])
      }
      lines <- c(lines, sprintf("%sWHEN %s THEN %s", indent, pred, values[i]))
    }

    if (explicit_bounds) {
      lines <- c(lines, sprintf(
        "%sWHEN %s > %s THEN %s",
        indent, col, lit[k - 1L], values[k]
      ))
      lines <- c(lines, sprintf("%sELSE %s", indent, else_value))
    } else {
      lines <- c(lines, sprintf("%sELSE %s", indent, values[k]))
    }

    return(paste(c(lines, "END"), collapse = "\n"))
  }

  # ---- Categorical -------------------------------------------------------- #
  # Bin labels are the original category strings joined by bin_separator, so the
  # split pieces reproduce the categories byte for byte. They are NOT trimmed by
  # default: a category whose value carries leading or trailing whitespace must
  # still be matched exactly.
  parts <- .ob_split_categories(spec$bin, bin_separator)
  if (isTRUE(trim_categories)) parts <- lapply(parts, trimws)
  if (cat_flagged && !is.na(sp$na)) parts[[sp$na]] <- character(0)
  # Levels are strings; a dialect that does not coerce compares the column as text.
  if (isTRUE(d$cast_levels)) col <- sprintf("CAST(%s AS %s)", col, d$string_type)

  for (i in seq_along(parts)) {
    cats <- parts[[i]]
    if (length(cats) == 0L) next
    lit <- .ob_sql_str(cats, d)
    pred <- if (length(lit) == 1L) {
      sprintf("%s = %s", col, lit)
    } else {
      sprintf("%s IN (%s)", col, paste(lit, collapse = ", "))
    }
    lines <- c(lines, sprintf("%sWHEN %s THEN %s", indent, pred, values[i]))
  }

  lines <- c(lines, sprintf("%sELSE %s", indent, else_value))
  paste(c(lines, "END"), collapse = "\n")
}


#' @title Generate SQL for a Fitted Optimal Binning
#'
#' @description
#' Translates a fitted binning into executable SQL so the Weight of Evidence
#' transformation can be applied directly inside a database, with no round
#' trip through R. Every optimized bin becomes one \code{WHEN} branch of a
#' \code{CASE} expression, reproducing the interval and category assignments
#' of \code{\link{obwoe_apply}} exactly. The package tests run the generated
#' SQL in SQLite and DuckDB, and through a \code{CASE} interpreter written in
#' R, and compare the result with \code{\link{obwoe_apply}}; the other
#' dialects are checked on the emitted text. For a scorecard from
#' \code{\link{obwoe_scorecard}} it returns the scoring SQL instead: the
#' integer points of every model variable and their sum, the score.
#'
#' @param obj An object of class \code{"obwoe"} from \code{\link{obwoe}}, a
#'   prepped \code{\link{step_obwoe}} step, a prepped \pkg{recipes} recipe
#'   containing one, or an \code{"obwoe_scorecard"} from
#'   \code{\link{obwoe_scorecard}} (see "Scorecards" in Details).
#' @param table Character string naming the source table. May be qualified
#'   (\code{"schema.table"}); each part is quoted independently. Required for
#'   every \code{style} except \code{"case"}.
#' @param features Character vector restricting which variables are exported.
#'   \code{NULL} (default) exports every successfully binned variable. This is
#'   the natural place to feed the output of \code{\link{obwoe_select}}, e.g.
#'   \code{features = sel$feature[sel$selected]}.
#' @param output Character string choosing what the \code{CASE} returns:
#'   \describe{
#'     \item{\code{"woe"}}{The Weight of Evidence value (default).}
#'     \item{\code{"bin"}}{The bin label as a string literal.}
#'     \item{\code{"index"}}{The 1-based bin id.}
#'     \item{\code{"both"}}{Two expressions per feature: bin label and WoE.}
#'   }
#' @param style Character string choosing how the expressions are assembled:
#'   \describe{
#'     \item{\code{"select"}}{A complete \code{SELECT ... FROM table} (default).}
#'     \item{\code{"case"}}{A named character vector of bare \code{CASE}
#'       expressions, one per generated column, with no aliases.}
#'     \item{\code{"cte"}}{The \code{SELECT} wrapped in a
#'       \code{WITH ... AS (...)} common table expression.}
#'     \item{\code{"view"}}{A statement that creates or replaces a view
#'       built on the \code{SELECT}: \code{CREATE OR REPLACE VIEW};
#'       \code{CREATE OR ALTER VIEW} on SQL Server (2016 SP1 and later);
#'       \code{DROP VIEW IF EXISTS} followed by \code{CREATE VIEW} on SQLite
#'       and Hive, which have no \code{OR REPLACE} form. The SQLite and Hive
#'       text therefore holds two statements.}
#'   }
#' @param dialect Character string naming the target SQL dialect. One of
#'   \code{"ansi"} (default), \code{"postgres"}, \code{"mysql"},
#'   \code{"mariadb"}, \code{"sqlserver"}, \code{"oracle"}, \code{"spark"},
#'   \code{"hive"}, \code{"databricks"}, \code{"bigquery"},
#'   \code{"snowflake"}, \code{"redshift"}, \code{"duckdb"}, \code{"sqlite"}.
#' @param view_name Character string naming the view or CTE. Defaults to
#'   \code{"woe_transform"}, or \code{"scorecard_points"} for a scorecard.
#' @param keep_columns Character vector of extra columns to carry through
#'   unchanged (identifiers, the target, partition keys). Default \code{NULL}.
#' @param suffix_woe,suffix_bin Character strings appended to the feature name
#'   to build the output column aliases. Defaults \code{"_woe"} and
#'   \code{"_bin"}.
#' @param na_value Numeric value returned for \code{NULL} inputs of a feature
#'   without a missing-value bin. Default \code{0}, matching the
#'   \code{na_woe} default of \code{\link{obwoe_apply}}. For a fitted object
#'   without the \code{is_na_bin} column it is also returned for categories
#'   unseen during training.
#' @param unseen_value Numeric value returned for a category in no fitted
#'   bin when the feature has no bin holding the pooled rare levels (see
#'   \code{min_level_count} in \code{\link{control.obwoe}}); when that bin
#'   exists, such categories get its value. Default \code{0}, matching the
#'   \code{unseen_woe} default of \code{\link{obwoe_apply}}.
#' @param null_to_na_bin Logical. When \code{TRUE} (default), \code{NULL}
#'   inputs of a feature with a missing-value bin are routed to that bin's
#'   value instead of \code{na_value}, as \code{\link{obwoe_apply}} does.
#'   For a fitted object without the \code{is_na_bin} column, the
#'   missing-value bin of a categorical feature is the first bin holding one
#'   of \code{na_categories}.
#' @param na_categories Character vector of tokens the binner uses to
#'   represent missing categories. Default \code{c("NA", "Missing", "")},
#'   matching \code{\link{ob_apply_woe_cat}}.
#' @param explicit_bounds Logical. When \code{TRUE} (default) each numerical
#'   branch states both of its bounds, e.g.
#'   \code{WHEN x > 7 AND x <= 10 THEN ...}, so every branch is correct in
#'   isolation and survives reordering or copy-and-paste. When \code{FALSE} the
#'   branches cascade with upper bounds only, which is shorter and equally
#'   exact given the top-down evaluation order of \code{CASE}.
#' @param digits Integer or \code{NULL} (default). \code{NULL} writes cut
#'   points and WoE values at full precision, as a decimal string that parses
#'   back to the identical double. Supplying a value rounds the literals to
#'   that many decimal places for readability, at the cost of exactness on bin
#'   boundaries.
#' @param quote_identifiers Character string: \code{"auto"} (default) quotes
#'   only identifiers that need it, \code{"always"} quotes everything,
#'   \code{"never"} emits bare names.
#' @param indent Whole number between 0 and 1000 giving the number of spaces
#'   prefixed to each \code{WHEN} line. Default \code{4}.
#' @param comment Logical. Prepend a provenance header with the package version,
#'   the algorithm and the per-variable Information Value? Default \code{TRUE}.
#' @param class_index Integer or \code{NULL} (default). For multinomial models
#'   the WoE is a matrix; this selects which class column to export.
#' @param bin_separator Character string separating merged categories inside a
#'   bin label. Default \code{"\%;\%"}, matching \code{\link{control.obwoe}}.
#'   When the argument is not supplied and \code{obj} records the separator it
#'   was fitted with (an \code{"obwoe"} object, or a step or recipe whose
#'   \code{step_obwoe()} control sets one), that separator is used instead.
#' @param trim_categories Logical. When \code{FALSE} (default) category names
#'   are matched byte for byte, including any leading or trailing whitespace
#'   they carry, which is what \code{\link{obwoe_apply}} does in R. Set it to
#'   \code{TRUE} only when the database column holds the unpadded form of a
#'   category that reached R padded — a \code{CHAR(n)} column read through a
#'   driver that strips the padding, for instance. Trimming otherwise makes a
#'   genuinely padded category unmatchable.
#' @param file Optional path. When supplied, the generated SQL is also written
#'   there with \code{\link{writeLines}}.
#'
#' @return An object of class \code{"obwoe_sql"}, which is a character vector
#'   with a \code{print} method that echoes the statement verbatim. For
#'   \code{style = "case"} the vector is named by output column and holds one
#'   \code{CASE} expression per element; for every other style it is a single
#'   string containing the complete statement. Use \code{as.character()} to
#'   strip the class, or \code{cat()} to display it.
#'
#' @details
#' \subsection{Scorecards}{
#'
#' For an \code{"obwoe_scorecard"} the statement selects one column
#' \code{<variable>_points} per model variable, holding the integer points of
#' the row's bin from \code{obj$points}, and their sum in the column
#' \code{score}, computed in an outer \code{SELECT} over a subquery aliased
#' \code{t}. The score equals \code{predict(obj, type = "card")} row by row;
#' it differs from the unrounded \code{predict(obj, type = "score")} by at
#' most half a point per variable. Bins, cut points, special codes and the
#' missing-value and \code{"(other)"} bins follow the rules described below
#' for the WoE transform; a value in no fitted bin scores the variable's
#' \code{attr(obj$points, "points_na")}, the points of the scorecard's
#' \code{na_woe}, as \code{predict()} does. The text is the one
#' \code{\link{obwoe_report}} writes to its \code{11_SQL_Points} sheet.
#'
#' \code{table}, \code{style}, \code{dialect}, \code{view_name},
#' \code{keep_columns}, \code{explicit_bounds}, \code{quote_identifiers},
#' \code{indent}, \code{comment}, \code{trim_categories} and \code{file}
#' apply as for a binning; \code{style = "case"} returns the per-variable
#' points expressions, whose sum is the score. The other arguments
#' (\code{features}, \code{output}, \code{suffix_woe}, \code{suffix_bin},
#' \code{na_value}, \code{unseen_value}, \code{null_to_na_bin},
#' \code{na_categories}, \code{digits}, \code{class_index},
#' \code{bin_separator}) do not apply and are an error when supplied: the
#' score uses every model variable, the points are integers, and the
#' fallbacks and separator are read from the scorecard.
#' }
#'
#' \subsection{Interval semantics}{
#'
#' Numerical bins are half-open on the right, the convention used throughout
#' the package. For cut points \eqn{c_1 < c_2 < \cdots < c_k} the \eqn{k+1}
#' bins are
#'
#' \deqn{(-\infty, c_1],\; (c_1, c_2],\; \ldots,\; (c_{k-1}, c_k],\;
#'   (c_k, +\infty)}
#'
#' which the generated SQL renders as \code{x <= c1},
#' \code{x > c1 AND x <= c2}, and so on. This mirrors
#' \code{cut(x, breaks = c(-Inf, cutpoints, Inf), right = TRUE)}, the exact
#' call made by \code{\link{obwoe_apply}}, so an observation sitting on a cut
#' point lands in the \emph{lower} bin in R and in SQL alike.
#'
#' Cut points are read from the fitted \code{cutpoints} vector, never parsed
#' back from bin labels: label formatting varies between algorithms whereas
#' \code{cutpoints} is the authoritative numeric boundary. Duplicated cut
#' points are removed exactly as \code{\link{obwoe_apply}} removes them, and a
#' variable whose de-duplicated cut points do not match its bin count is
#' skipped with a warning rather than exported with a wrong mapping.
#' }
#'
#' \subsection{Numeric literals}{
#'
#' With \code{digits = NULL} each cut point is written with the seventeen
#' significant digits that identify an IEEE 754 double uniquely, trailing zeros
#' removed, so a value that is exact in binary still reads short. Rounding a
#' boundary such as \code{4049.5} to fewer digits would silently move
#' observations between bins, so exactness is the default; scientific notation
#' is avoided because dialects differ on how they type such literals. The
#' exception is DuckDB, which reads a plain decimal literal as DECIMAL and
#' converts it to DOUBLE without correct rounding, enough to move a value
#' equal to a cut point into the next bin: for \code{dialect = "duckdb"}
#' every cut point and WoE literal carries the suffix \code{e0}
#' (\code{0.225e0}), which DuckDB reads as the identical DOUBLE.
#' }
#'
#' \subsection{NULL handling}{
#'
#' In SQL, \code{NULL <= 5} evaluates to \code{NULL}, not to \code{FALSE}, so
#' a missing value matches no comparison branch and would silently fall
#' through to \code{ELSE}. Every generated expression therefore opens with an
#' explicit \code{WHEN <col> IS NULL} branch. A feature fitted with missing
#' values has a bin labeled \code{"NA"}; with \code{null_to_na_bin = TRUE}
#' the \code{IS NULL} branch returns that bin's value, so database
#' \code{NULL}s are scored the way missing values were scored during fitting.
#' Only \code{NULL} is missing in the generated SQL. A floating-point
#' \code{NaN} is missing for \code{\link{obwoe_apply}}, but in most databases
#' it is a value rather than \code{NULL}, so the comparison branches assign it
#' to an interval bin or to \code{ELSE}; it reaches the missing-value bin only
#' where the database stores it as \code{NULL} (SQLite does). Convert
#' \code{NaN} to \code{NULL} before scoring. For a categorical feature the
#' string \code{'NA'} shares the \code{IS NULL} value; the column is cast to
#' the dialect's string type for that comparison (\code{VARCHAR}; \code{CHAR}
#' on MySQL and MariaDB; \code{STRING} on Spark, Hive, Databricks and
#' BigQuery; \code{NVARCHAR(MAX)} on SQL Server; \code{VARCHAR2(4000)} on
#' Oracle, inside \code{RTRIM()} so that a blank-padded \code{CHAR(n)} value
#' matches; \code{VARCHAR(MAX)} on Redshift; \code{TEXT} on SQLite), so a
#' numeric column holding category codes does not convert \code{'NA'} to a
#' number. BigQuery does not compare an \code{INT64} column with a string
#' literal at all, so there every category comparison casts the column to
#' \code{STRING}. The
#' \code{ELSE} branch of a categorical feature catches categories in no bin
#' and returns the value of the bin holding the pooled rare levels, or
#' \code{unseen_value} when there is none.
#' }
#'
#' \subsection{Special values}{
#'
#' A numerical feature fitted with \code{control.obwoe(special_values = )}
#' has one bin per special code present in the training data. Each becomes a
#' \code{WHEN <col> = <value>} branch placed after the \code{IS NULL} branch
#' and before the interval branches, so a row equal to a code is scored with
#' its bin even when the code lies inside an interval or equals a cut point,
#' as \code{\link{obwoe_apply}} scores it. The code is written as a numeric
#' literal that reads back as the identical double (with the suffix
#' \code{e0} for DuckDB, see "Numeric literals"), whatever \code{digits}.
#' }
#'
#' \subsection{Escaping}{
#'
#' Bin labels are the original category strings joined by
#' \code{bin_separator}, so splitting a label recovers the categories byte for
#' byte. They are matched exactly, whitespace included, unless
#' \code{trim_categories = TRUE}.
#'
#' Category labels are emitted as quoted literals with embedded single quotes
#' doubled per ANSI SQL. On MySQL, MariaDB and the Hive family — where a
#' backslash also escapes inside string literals under default settings —
#' backslashes are doubled too. Identifiers are quoted with the dialect's own
#' delimiters, and by default only when the name is not a plain
#' \code{[A-Za-z_][A-Za-z0-9_]*} token or collides with a reserved word;
#' this keeps generated code readable on case-folding engines such as Oracle
#' and Snowflake, where blanket quoting would force case sensitivity.
#' }
#'
#' @references
#' Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
#' Intelligent Credit Scoring. \emph{John Wiley & Sons}.
#' \doi{10.1002/9781119201731}
#'
#' International Organization for Standardization (2016). \emph{ISO/IEC
#' 9075-2:2016 Information technology — Database languages — SQL — Part 2:
#' Foundation (SQL/Foundation)}.
#'
#' @seealso
#' \code{\link{obwoe}} for fitting the binning,
#' \code{\link{obwoe_select}} for choosing which variables to export,
#' \code{\link{obwoe_apply}} for the equivalent transformation in R.
#'
#' @importFrom utils packageVersion
#'
#' @examples
#' \donttest{
#' set.seed(42)
#' n <- 1000
#' df <- data.frame(
#'   age = rnorm(n, 40, 12),
#'   region = sample(c("North", "South", "O'Hare"), n, replace = TRUE)
#' )
#' df$target <- rbinom(n, 1, plogis(-1 + 0.04 * (df$age - 40)))
#'
#' model <- obwoe(df, target = "target", max_bins = 5)
#'
#' # Complete SELECT statement
#' sql <- obwoe_sql(model, table = "credit.applications", keep_columns = "target")
#' sql
#'
#' # Only the variables that survived automatic screening
#' sel <- obwoe_select(model)
#' obwoe_sql(model,
#'   table = "credit.applications",
#'   features = sel$feature[sel$selected]
#' )
#'
#' # Bin labels and WoE side by side, as a Spark view
#' obwoe_sql(model,
#'   table = "credit.applications", output = "both",
#'   style = "view", dialect = "spark", view_name = "v_woe"
#' )
#'
#' # Bare CASE expressions for embedding in an existing query
#' obwoe_sql(model, style = "case")
#'
#' # Scoring SQL of a scorecard: points per variable and the total score
#' sc <- obwoe_scorecard(df,
#'   target = "target", seed = 1,
#'   screening = list(iv_min = 0, require_monotonic = "none")
#' )
#' obwoe_sql(sc, table = "credit.applications", keep_columns = "target")
#' }
#'
#' @export
obwoe_sql <- function(obj,
                      table = "your_table",
                      features = NULL,
                      output = c("woe", "bin", "index", "both"),
                      style = c("select", "case", "cte", "view"),
                      dialect = c(
                        "ansi", "postgres", "mysql", "mariadb", "sqlserver",
                        "oracle", "spark", "hive", "databricks", "bigquery",
                        "snowflake", "redshift", "duckdb", "sqlite"
                      ),
                      view_name = "woe_transform",
                      keep_columns = NULL,
                      suffix_woe = "_woe",
                      suffix_bin = "_bin",
                      na_value = 0,
                      unseen_value = 0,
                      null_to_na_bin = TRUE,
                      na_categories = c("NA", "Missing", ""),
                      explicit_bounds = TRUE,
                      digits = NULL,
                      quote_identifiers = c("auto", "always", "never"),
                      indent = 4L,
                      comment = TRUE,
                      class_index = NULL,
                      bin_separator = "%;%",
                      trim_categories = FALSE,
                      file = NULL) {
  # Arguments a scorecard's points SQL does not use, flagged before
  # match.arg() assigns to any of them.
  unused <- c(
    features = !missing(features), output = !missing(output),
    suffix_woe = !missing(suffix_woe), suffix_bin = !missing(suffix_bin),
    na_value = !missing(na_value), unseen_value = !missing(unseen_value),
    null_to_na_bin = !missing(null_to_na_bin),
    na_categories = !missing(na_categories), digits = !missing(digits),
    class_index = !missing(class_index),
    bin_separator = !missing(bin_separator)
  )
  output <- match.arg(output)
  style <- match.arg(style)
  dialect <- match.arg(dialect)
  quote_identifiers <- match.arg(quote_identifiers)

  # A scorecard gets its points SQL: every model variable, with the bins,
  # points and fallbacks stored in the scorecard.
  if (inherits(obj, "obwoe_scorecard")) {
    if (any(unused)) {
      stop(sprintf(
        paste0(
          "Argument(s) not used for an 'obwoe_scorecard': %s. Its SQL scores ",
          "every model variable with the bins, points and fallbacks stored in ",
          "the scorecard."
        ),
        paste(names(unused)[unused], collapse = ", ")
      ), call. = FALSE)
    }
    if (is.null(obj$points)) {
      stop("This scorecard has no points table, so it has no points SQL.",
        call. = FALSE
      )
    }
    if (!is.character(table) || length(table) != 1L || is.na(table)) {
      stop("'table' must be a single character string.")
    }
    if (missing(view_name)) view_name <- "scorecard_points"
    if (!is.character(view_name) || length(view_name) != 1L || is.na(view_name)) {
      stop("'view_name' must be a single character string.")
    }
    if (!is.null(keep_columns) && !is.character(keep_columns)) {
      stop("'keep_columns' must be NULL or a character vector.")
    }
    if (!is.logical(explicit_bounds) || length(explicit_bounds) != 1L ||
      is.na(explicit_bounds)) {
      stop("'explicit_bounds' must be a single logical value.")
    }
    if (!is.logical(trim_categories) || length(trim_categories) != 1L ||
      is.na(trim_categories)) {
      stop("'trim_categories' must be a single logical value.")
    }
    sql <- .ob_points_sql(obj,
      table = table, dialect = dialect, keep_columns = keep_columns,
      quote = quote_identifiers,
      indent = .ob_sql_indent(indent),
      explicit_bounds = explicit_bounds, trim_categories = trim_categories,
      comment = comment, style = style, view_name = view_name
    )
    class(sql) <- c("obwoe_sql", "character")
    if (!is.null(file)) writeLines(as.character(sql), file)
    return(sql)
  }

  # ------------------------------------------------------------------------ #
  # 1. Validation
  # ------------------------------------------------------------------------ #
  if (!is.character(table) || length(table) != 1L || is.na(table)) {
    stop("'table' must be a single character string.")
  }
  if (!is.character(view_name) || length(view_name) != 1L || is.na(view_name)) {
    stop("'view_name' must be a single character string.")
  }
  if (!is.numeric(na_value) || length(na_value) != 1L || is.na(na_value)) {
    stop("'na_value' must be a single non-missing number.")
  }
  if (!is.numeric(unseen_value) || length(unseen_value) != 1L ||
    is.na(unseen_value)) {
    stop("'unseen_value' must be a single non-missing number.")
  }
  if (!is.logical(explicit_bounds) || length(explicit_bounds) != 1L) {
    stop("'explicit_bounds' must be a single logical value.")
  }
  if (!is.logical(null_to_na_bin) || length(null_to_na_bin) != 1L) {
    stop("'null_to_na_bin' must be a single logical value.")
  }
  if (!is.logical(trim_categories) || length(trim_categories) != 1L) {
    stop("'trim_categories' must be a single logical value.")
  }
  if (!is.null(digits)) {
    digits <- as.integer(digits)
    if (is.na(digits) || digits < 0L) {
      stop("'digits' must be NULL or a non-negative integer.")
    }
  }
  indent_str <- .ob_sql_indent(indent)

  d <- .ob_sql_dialect(dialect)
  specs <- .ob_sql_spec(obj)

  # Unless the caller chose one, split grouped categories on the separator the
  # model was fitted with (recorded by obwoe() and carried in a step's control
  # list); a wrong separator leaves grouped categories unmatched (na_value).
  if (missing(bin_separator)) {
    if (inherits(obj, "obwoe") || inherits(obj, "step_obwoe")) {
      bin_separator <- .ob_bin_separator(obj, default = bin_separator)
    } else if (inherits(obj, "recipe")) {
      # One separator per statement: used only when every step agrees.
      seps <- unique(vapply(
        Filter(function(s) inherits(s, "step_obwoe"), obj$steps),
        .ob_bin_separator, character(1),
        default = bin_separator
      ))
      if (length(seps) == 1L) bin_separator <- seps
    }
  }

  if (length(specs) == 0L) {
    stop("'obj' contains no binning results.")
  }

  if (!is.null(features)) {
    if (!is.character(features)) {
      stop("'features' must be NULL or a character vector.")
    }
    unknown <- setdiff(features, names(specs))
    if (length(unknown) > 0L) {
      stop(sprintf(
        "Feature(s) not present in the fitted binning: %s",
        paste(unknown, collapse = ", ")
      ))
    }
    specs <- specs[features]
  }

  # ------------------------------------------------------------------------ #
  # 2. Per-feature CASE expressions
  # ------------------------------------------------------------------------ #
  exprs <- list()
  meta <- list()

  for (feat in names(specs)) {
    spec <- specs[[feat]]

    if (!is.null(spec$error)) {
      warning(sprintf(
        "Feature '%s' has no valid binning (%s); skipped.", feat, spec$error
      ))
      next
    }

    bins <- as.character(spec$bin)
    woe <- spec$woe
    k <- length(bins)

    if (k == 0L) {
      warning(sprintf("Feature '%s' has no bins; skipped.", feat))
      next
    }

    # Multinomial models store WoE as a bins x classes matrix.
    if (is.matrix(woe)) {
      if (output %in% c("woe", "both")) {
        if (is.null(class_index)) {
          warning(sprintf(
            paste0(
              "Feature '%s' comes from a multinomial model: supply ",
              "'class_index' to choose a WoE column, or use output = \"bin\" ",
              "/ \"index\". Skipped."
            ),
            feat
          ))
          next
        }
        ci <- as.integer(class_index)
        if (is.na(ci) || ci < 1L || ci > ncol(woe)) {
          stop(sprintf(
            "'class_index' must be between 1 and %d for feature '%s'.",
            ncol(woe), feat
          ))
        }
        woe <- woe[, ci]
      } else {
        woe <- rep(NA_real_, k)
      }
    }

    woe <- as.numeric(woe)

    # Numerical features must have a cut-point vector consistent with the bins,
    # not counting the missing-value bin, which the IS NULL branch serves, and
    # the special-value bins, which equality branches serve.
    num_na_idx <- NA_integer_
    lay <- NULL
    if (identical(spec$type, "numerical")) {
      lay <- .ob_numeric_layout(spec)
      num_na_idx <- lay$na
      k_int <- length(lay$interval)
      cp <- spec$cutpoints
      cp <- if (is.null(cp)) numeric(0) else sort(unique(as.numeric(cp)))
      if (length(cp) + 1L != k_int) {
        if (!(k_int == 1L && length(cp) == 0L)) {
          warning(sprintf(
            paste0(
              "Feature '%s': %d bins are inconsistent with %d distinct cut ",
              "points, so an exact SQL mapping cannot be derived. Skipped."
            ),
            feat, k, length(cp)
          ))
          next
        }
      }
      spec$cutpoints <- cp
    }

    col <- .ob_sql_ident(feat, d, quote_identifiers)

    # Value returned for NULL input: the missing bin when the binner created
    # one, the fallback otherwise.
    na_bin_idx <- NA_integer_
    other_idx <- NA_integer_
    sp <- .ob_special_bins(spec, bin_separator)
    cat_flagged <- sp$flagged && !identical(spec$type, "numerical")
    if (cat_flagged) {
      # The flagged bins: missing values, and categories in no bin.
      if (null_to_na_bin) na_bin_idx <- sp$na
      other_idx <- sp$other
    } else if (null_to_na_bin && !identical(spec$type, "numerical")) {
      parts <- .ob_split_categories(bins, bin_separator)
      if (isTRUE(trim_categories)) parts <- lapply(parts, trimws)
      hit <- which(vapply(parts, function(p) any(p %in% na_categories), logical(1)))
      if (length(hit) > 0L) na_bin_idx <- hit[1L]
    }

    make_expr <- function(kind) {
      vals <- switch(kind,
        "woe" = .ob_sql_num(woe, digits, d),
        "bin" = .ob_sql_str(bins, d),
        "index" = .ob_sql_num(seq_len(k))
      )
      fallback <- switch(kind,
        "woe" = .ob_sql_num(na_value, digits, d),
        "bin" = "NULL",
        "index" = "NULL"
      )
      null_val <- if (!is.na(na_bin_idx)) vals[na_bin_idx] else fallback
      else_val <- fallback
      if (cat_flagged) {
        else_val <- if (!is.na(other_idx)) {
          vals[other_idx]
        } else if (identical(kind, "woe")) {
          .ob_sql_num(unseen_value, digits, d)
        } else {
          "NULL"
        }
      }
      case_vals <- vals
      sp_vals <- numeric(0)
      sp_then <- character(0)
      if (!is.null(lay)) {
        case_vals <- vals[lay$interval]
        sp_vals <- lay$special_value
        sp_then <- vals[lay$special]
        if (!is.na(num_na_idx) && null_to_na_bin) null_val <- vals[num_na_idx]
      }

      .ob_sql_case(
        spec = spec, feature = feat, col = col, d = d,
        values = case_vals, else_value = else_val, null_value = null_val,
        explicit_bounds = explicit_bounds, indent = indent_str,
        bin_separator = bin_separator, trim_categories = trim_categories,
        special_values = sp_vals, special_then = sp_then
      )
    }

    kinds <- if (identical(output, "both")) c("bin", "woe") else output
    for (kind in kinds) {
      alias <- switch(kind,
        "woe" = paste0(feat, suffix_woe),
        "bin" = paste0(feat, suffix_bin),
        "index" = paste0(feat, "_idx")
      )
      exprs[[alias]] <- make_expr(kind)
    }

    meta[[feat]] <- list(
      type = spec$type, n_bins = k,
      # The fitted total IV; NA (printed "-") when undefined or not stored.
      iv = if (length(spec$total_iv) == 1L) as.numeric(spec$total_iv) else NA_real_
    )
  }

  if (length(exprs) == 0L) {
    stop("No feature produced a valid SQL expression.")
  }

  # ------------------------------------------------------------------------ #
  # 3. Provenance header
  # ------------------------------------------------------------------------ #
  header <- character(0)
  if (isTRUE(comment)) {
    alg <- if (inherits(obj, "obwoe")) {
      a <- obj$summary$algorithm
      paste(unique(a[!is.na(a)]), collapse = ", ")
    } else if (!is.null(obj[["algorithm"]])) {
      # Exact match, in case `algorithm` is absent.
      obj[["algorithm"]]
    } else {
      "unknown"
    }

    header <- c(
      "-- ---------------------------------------------------------------",
      "-- Weight of Evidence transformation",
      sprintf(
        "-- Generated by OptimalBinningWoE %s",
        as.character(utils::packageVersion("OptimalBinningWoE"))
      ),
      sprintf("-- Algorithm(s): %s", alg),
      sprintf("-- Dialect: %s", dialect),
      "-- Interval convention: (lower, upper]  -- upper bound inclusive",
      sprintf("-- Variables: %d", length(meta)),
      "--",
      "-- Variable                 Type          Bins        IV",
      vapply(names(meta), function(nm) {
        m <- meta[[nm]]
        sprintf(
          "--   %-22s %-12s %5d %9s", substr(nm, 1L, 22L),
          if (is.null(m$type)) "?" else m$type, m$n_bins,
          if (is.na(m$iv)) "-" else formatC(m$iv, format = "f", digits = 5)
        )
      }, character(1), USE.NAMES = FALSE),
      "-- ---------------------------------------------------------------"
    )
  }

  # ------------------------------------------------------------------------ #
  # 4. Assembly
  # ------------------------------------------------------------------------ #
  if (identical(style, "case")) {
    out <- unlist(exprs, use.names = TRUE)
    if (isTRUE(comment)) attr(out, "header") <- paste(header, collapse = "\n")
    class(out) <- c("obwoe_sql", "character")
    if (!is.null(file)) writeLines(out, file)
    return(out)
  }

  select_items <- character(0)
  if (!is.null(keep_columns)) {
    if (!is.character(keep_columns)) {
      stop("'keep_columns' must be NULL or a character vector.")
    }
    select_items <- .ob_sql_ident(keep_columns, d, quote_identifiers)
  }

  for (alias in names(exprs)) {
    select_items <- c(select_items, sprintf(
      "%s AS %s", exprs[[alias]],
      .ob_sql_ident(alias, d, quote_identifiers)
    ))
  }

  body <- paste(
    "SELECT",
    paste(select_items, collapse = ",\n"),
    sprintf("FROM %s", .ob_sql_ident(table, d, quote_identifiers)),
    sep = "\n"
  )

  sql <- switch(style,
    "select" = body,
    "cte" = paste0(
      sprintf("WITH %s AS (\n", .ob_sql_ident(view_name, d, quote_identifiers)),
      body, "\n)\nSELECT * FROM ",
      .ob_sql_ident(view_name, d, quote_identifiers)
    ),
    "view" = paste0(
      .ob_sql_view_head(.ob_sql_ident(view_name, d, quote_identifiers), d),
      body
    )
  )

  if (isTRUE(comment)) {
    sql <- paste(c(header, sql), collapse = "\n")
  }

  sql <- paste0(sql, ";")
  class(sql) <- c("obwoe_sql", "character")

  if (!is.null(file)) writeLines(as.character(sql), file)

  sql
}


#' @title Print Method for Generated SQL
#'
#' @description
#' Echoes the generated SQL verbatim instead of the quoted, escaped form base
#' R would print for a character vector.
#'
#' @param x An object of class \code{"obwoe_sql"}.
#' @param ... Ignored.
#'
#' @return Invisibly returns \code{x}.
#'
#' @seealso \code{\link{obwoe_sql}}
#'
#' @examples
#' \donttest{
#' set.seed(1)
#' df <- data.frame(x = rnorm(500))
#' df$target <- rbinom(500, 1, plogis(df$x))
#' print(obwoe_sql(obwoe(df, target = "target"), table = "t"))
#' }
#'
#' @method print obwoe_sql
#' @export
print.obwoe_sql <- function(x, ...) {
  hdr <- attr(x, "header")
  if (!is.null(hdr)) {
    cat(hdr, "\n", sep = "")
  }
  nms <- names(x)
  if (!is.null(nms)) {
    for (i in seq_along(x)) {
      cat("-- ", nms[i], "\n", sep = "")
      cat(x[[i]], "\n\n", sep = "")
    }
  } else {
    cat(as.character(x), "\n", sep = "")
  }
  invisible(x)
}
