# Helper functions for OptimalBinningWoE tests

#' Generate synthetic binary classification data for testing
#'
#' @param n Number of observations
#' @param seed Random seed for reproducibility
#' @return A list with target and feature vectors
generate_test_data <- function(n = 1000, seed = 42) {
  set.seed(seed)
  # Create feature with some relationship to target
  feature <- rnorm(n)
  # Target probability depends on feature value
  prob <- plogis(0.5 + 0.5 * feature)
  target <- rbinom(n, 1, prob)
  list(target = target, feature = feature)
}

#' Generate synthetic categorical data for testing
#'
#' @param n Number of observations
#' @param n_categories Number of categories
#' @param seed Random seed for reproducibility
#' @return A list with target and feature vectors
generate_categorical_data <- function(n = 1000, n_categories = 5, seed = 42) {
  set.seed(seed)
  categories <- LETTERS[1:n_categories]
  # Each category has different event probability
  probs <- seq(0.1, 0.9, length.out = n_categories)
  feature <- sample(categories, n, replace = TRUE)
  # Target depends on category
  target <- sapply(feature, function(cat) {
    idx <- which(categories == cat)
    rbinom(1, 1, probs[idx])
  })
  list(target = as.integer(target), feature = feature)
}

#' Safely call a function, skipping test if C++ export is not available
#'
#' @param fn The function to call
#' @param ... Arguments to pass to the function
#' @return Result of function call, or skips test if function not available
safe_call <- function(fn, ...) {
  tryCatch(
    fn(...),
    error = function(e) {
      if (grepl("not available for .Call()", e$message, fixed = TRUE)) {
        testthat::skip(paste("C++ function not available:", deparse(substitute(fn))))
      } else {
        stop(e)
      }
    }
  )
}

#' Validate binning result structure
#'
#' @param result A binning result object
#' @param type Either "numerical" or "categorical"
#' @return TRUE if valid, error otherwise
validate_binning_result <- function(result, type = "numerical") {
  # Check that result is a list
  expect_type(result, "list")

  # Common required fields
  expect_true("id" %in% names(result), info = "Missing 'id' field")
  expect_true("bin" %in% names(result), info = "Missing 'bin' field")
  expect_true("woe" %in% names(result), info = "Missing 'woe' field")
  expect_true("count" %in% names(result), info = "Missing 'count' field")
  expect_true("count_pos" %in% names(result), info = "Missing 'count_pos' field")
  expect_true("count_neg" %in% names(result), info = "Missing 'count_neg' field")

  # Check lengths match
  n_bins <- length(result$bin)
  expect_equal(length(result$id), n_bins, info = "id length mismatch")
  expect_equal(length(result$woe), n_bins, info = "woe length mismatch")
  expect_equal(length(result$count), n_bins, info = "count length mismatch")
  expect_equal(length(result$count_pos), n_bins, info = "count_pos length mismatch")
  expect_equal(length(result$count_neg), n_bins, info = "count_neg length mismatch")

  # Check counts sum correctly
  expect_equal(result$count, result$count_pos + result$count_neg,
    info = "count != count_pos + count_neg"
  )

  # Check numerical-specific fields

  if (type == "numerical") {
    expect_true("cutpoints" %in% names(result), info = "Missing 'cutpoints' field")
  }

  TRUE
}

#' Check WoE values are reasonable
#'
#' @param woe Vector of WoE values
#' @return TRUE if valid
validate_woe_values <- function(woe) {
  # WoE should be finite
  expect_true(all(is.finite(woe)), info = "WoE contains non-finite values")
  # WoE should typically be in reasonable range
  expect_true(all(abs(woe) < 10), info = "WoE values out of reasonable range")
  TRUE
}

#' Check IV values are reasonable
#'
#' @param iv Vector of IV values
#' @return TRUE if valid
validate_iv_values <- function(iv) {
  # IV should be non-negative
  expect_true(all(iv >= -0.001), info = "IV contains negative values")
  # IV should be finite
  expect_true(all(is.finite(iv)), info = "IV contains non-finite values")
  TRUE
}

#' Evaluate an expression without the binning-constraints warning
#'
#' Small synthetic samples often leave a bin below `bin_cutoff`; only that
#' warning (class `obwoe_constraints_not_met`) is muffled, every other one
#' stays visible.
#'
#' @param expr Expression to evaluate.
#' @return The value of `expr`.
quiet_constraints <- function(expr) {
  withCallingHandlers(expr, obwoe_constraints_not_met = function(w) {
    invokeRestart("muffleWarning")
  })
}

#' Evaluate an expression without the binning-failure warning
#'
#' For tests that check the recorded error of a failed feature; only the
#' warning of class `obwoe_binning_failed` is muffled.
#'
#' @param expr Expression to evaluate.
#' @return The value of `expr`.
suppress_failures <- function(expr) {
  withCallingHandlers(expr, obwoe_binning_failed = function(w) {
    invokeRestart("muffleWarning")
  })
}

#' WoE and IV of the package formula
#'
#' @param b,g Event and non-event counts of all bins.
#' @param a Smoothing constant.
#' @return A list with `woe` and `iv`.
na_formula <- function(b, g, a = 0.5) {
  J <- length(b)
  p <- (b + a) / (sum(b) + a * J)
  q <- (g + a) / (sum(g) + a * J)
  list(woe = log(p / q), iv = (p - q) * log(p / q))
}

#' Engine result without its trailing missing-value bin
#'
#' Drops the last entry of every per-bin field and restores the engine's own
#' WoE, IV and total IV, which gives the engine's output on the non-missing
#' rows (plus `total_iv` for engines that report none).
#'
#' @param res Output of an `ob_numerical_*()` or `ob_categorical_*()` call.
#' @return The engine part of `res`.
na_engine_part <- function(res) {
  if (is.null(res$is_na_bin)) {
    return(res)
  }
  keep <- seq_len(length(res$bin) - 1L)
  per_bin <- c(
    "id", "bin", "count", "count_pos", "count_neg", "event_rate", "divergence",
    "rate", "woe_se", "woe_lower", "woe_upper", "centroids", "bin_lower",
    "bin_upper"
  )
  out <- res
  for (f in intersect(per_bin, names(res))) out[[f]] <- res[[f]][keep]
  for (f in intersect(c("class_counts", "class_rates"), names(res))) {
    out[[f]] <- res[[f]][keep, , drop = FALSE]
  }
  if (is.matrix(res$woe_engine)) {
    out$woe <- res$woe_engine[keep, , drop = FALSE]
    out$iv <- res$iv_engine[keep, , drop = FALSE]
  } else {
    out$woe <- res$woe_engine[keep]
    out$iv <- res$iv_engine[keep]
  }
  out$total_iv <- res$total_iv_engine
  out[c("woe_engine", "iv_engine", "total_iv_engine", "is_na_bin")] <- NULL
  out
}

#' Check the trailing missing-value bin of an exported engine result
#'
#' The last bin is labeled "NA", holds the rows `miss` and nothing else, and
#' the WoE and IV of every bin follow the package formula over all bins (one
#' class against the rest for a multinomial result).
#'
#' @param res Engine output.
#' @param miss Logical, the missing rows of the input.
#' @param y Integer target of all rows.
#' @param info Label for failures.
#' @return The engine part of `res` (see `na_engine_part()`), invisibly.
expect_na_bin <- function(res, miss, y, info = NULL) {
  J <- length(res$bin)
  testthat::expect_identical(res$bin[J], "NA", info = info)
  testthat::expect_identical(res$is_na_bin, c(rep(FALSE, J - 1L), TRUE), info = info)
  testthat::expect_equal(res$count[J], sum(miss), info = info)
  testthat::expect_equal(sum(res$count), length(miss), info = info)
  if (is.null(res$class_counts)) {
    testthat::expect_equal(res$count_pos[J], sum(y[miss] == 1), info = info)
    testthat::expect_equal(res$count_neg[J], sum(y[miss] == 0), info = info)
    f <- na_formula(res$count_pos, res$count_neg)
    testthat::expect_equal(res$woe, f$woe, tolerance = 1e-12, info = info)
    testthat::expect_equal(res$iv, f$iv, tolerance = 1e-12, info = info)
    testthat::expect_equal(res$total_iv, sum(f$iv), tolerance = 1e-12, info = info)
  } else {
    cc <- as.matrix(res$class_counts)
    testthat::expect_equal(unname(cc[J, ]), tabulate(y[miss] + 1L, ncol(cc)), info = info)
    for (k in seq_len(ncol(cc))) {
      f <- na_formula(cc[, k], res$count - cc[, k])
      testthat::expect_equal(unname(res$woe[, k]), f$woe, tolerance = 1e-12, info = info)
      testthat::expect_equal(unname(res$iv[, k]), f$iv, tolerance = 1e-12, info = info)
    }
    testthat::expect_equal(unname(res$total_iv), unname(colSums(res$iv)),
      tolerance = 1e-12, info = info
    )
  }
  invisible(na_engine_part(res))
}

#' Engine part of a result equals the engine run on the non-missing rows
#'
#' @param res Output with a missing-value bin.
#' @param ref Output of the same call on the non-missing rows.
#' @param info Label for failures.
expect_engine_part <- function(res, ref, info = NULL) {
  part <- na_engine_part(res)
  extra <- setdiff(names(part), names(ref))
  testthat::expect_identical(extra, if (is.null(ref$total_iv)) "total_iv" else character(0),
    info = info
  )
  part[extra] <- NULL
  # Wall-clock time differs between any two runs.
  clock <- "execution_time_ms"
  part[clock] <- NULL
  ref[clock] <- NULL
  testthat::expect_identical(part, ref, info = info)
}
