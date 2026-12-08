# ============================================================================#
# R Wrappers for C++ High-Performance Gains Table Engines
# ============================================================================#

#' @title Compute Comprehensive Gains Table from Binning Results
#'
#' @description
#' This function serves as a high-performance engine (implemented in C++) to calculate
#' a comprehensive set of credit scoring and classification metrics based on
#' pre-aggregated binning results. It takes a list of bin counts and computes
#' metrics such as Information Value (IV), Weight of Evidence (WoE), Kolmogorov-Smirnov (KS),
#' Gini, Lift, and various entropy-based divergence measures.
#'
#' @param binning_result A named \code{list} or \code{data.frame} containing the
#'   following atomic vectors (all must have the same length):
#'   \describe{
#'     \item{\code{id}}{Numeric vector of bin identifiers. Determines the sort order
#'       for cumulative metrics (e.g., KS, Recall).}
#'     \item{\code{bin}}{Character vector of bin labels/intervals.}
#'     \item{\code{count}}{Numeric vector of total observations per bin (\eqn{O_i}).}
#'     \item{\code{count_pos}}{Numeric vector of positive (event) counts per bin (\eqn{E_i}).}
#'     \item{\code{count_neg}}{Numeric vector of negative (non-event) counts per bin (\eqn{NE_i}).}
#'   }
#'
#' @return A \code{data.frame} with the following columns (metrics calculated per bin):
#'   \describe{
#'     \item{\strong{Identifiers}}{
#'       \code{id}, \code{bin}
#'     }
#'     \item{\strong{Counts & Rates}}{
#'       \code{count}, \code{pos}, \code{neg},
#'       \code{pos_rate} (\eqn{\pi_i}), \code{neg_rate} (\eqn{1-\pi_i}),
#'       \code{count_perc} (\eqn{O_i / O_{total}})
#'     }
#'     \item{\strong{Distributions (Shares)}}{
#'       \code{pos_perc} (\eqn{D_1(i)}: Share of Bad),
#'       \code{neg_perc} (\eqn{D_0(i)}: Share of Good)
#'     }
#'     \item{\strong{Cumulative Statistics}}{
#'       \code{cum_pos}, \code{cum_neg},
#'       \code{cum_pos_perc} (\eqn{CDF_1}), \code{cum_neg_perc} (\eqn{CDF_0}),
#'       \code{cum_count_perc}
#'     }
#'     \item{\strong{Credit Scoring Metrics}}{
#'       \code{woe}, \code{iv}, \code{total_iv}, \code{ks}, \code{lift},
#'       \code{odds_pos}, \code{odds_ratio}
#'     }
#'     \item{\strong{Advanced Metrics}}{
#'       \code{gini_contribution}, \code{log_likelihood},
#'       \code{kl_divergence}, \code{js_divergence}
#'     }
#'     \item{\strong{Classification Metrics}}{
#'       \code{precision}, \code{recall}, \code{f1_score}
#'     }
#'   }
#'
#' @details
#' \subsection{Mathematical Definitions}{
#'
#' Let \eqn{E_i} and \eqn{NE_i} be the number of events and non-events in bin \eqn{i},
#' and \eqn{E_{total}}, \eqn{NE_{total}} be the population totals.
#'
#' \strong{Weight of Evidence (WoE) & Information Value (IV):}
#' \deqn{WoE_i = \ln\left(\frac{E_i / E_{total}}{NE_i / NE_{total}}\right)}
#' \deqn{IV_i = \left(\frac{E_i}{E_{total}} - \frac{NE_i}{NE_{total}}\right) \times WoE_i}
#'
#' \strong{Kolmogorov-Smirnov (KS):}
#' \deqn{KS_i = \left| \sum_{j=1}^i \frac{E_j}{E_{total}} - \sum_{j=1}^i \frac{NE_j}{NE_{total}} \right|}
#'
#' \strong{Lift:}
#' \deqn{Lift_i = \frac{E_i / (E_i + NE_i)}{E_{total} / (E_{total} + NE_{total})}}
#'
#' \strong{Kullback-Leibler Divergence (Bernoulli):}
#' Measures the divergence between the bin's event rate \eqn{p_i} and the global event rate \eqn{p_{global}}:
#' \deqn{KL_i = p_i \ln\left(\frac{p_i}{p_{global}}\right) + (1-p_i) \ln\left(\frac{1-p_i}{1-p_{global}}\right)}
#' }
#'
#' @examples
#' # Manually constructed binning result
#' bin_res <- list(
#'   id = 1:3,
#'   bin = c("Low", "Medium", "High"),
#'   count = c(100, 200, 50),
#'   count_pos = c(5, 30, 20),
#'   count_neg = c(95, 170, 30)
#' )
#'
#' gt <- obwoe_gains_score(bin_res)
#' print(gt[, c("bin", "woe", "iv", "ks")])
#'
#' @export
obwoe_gains_score <- function(binning_result) {
  .Call("_OptimalBinningWoE_OBGainsTable", binning_result, PACKAGE = "OptimalBinningWoE")
}

#' @title Compute Gains Table for a Binned Feature Vector
#'
#' @description
#' Calculates a full gains table by aggregating a raw binned dataframe against a
#' binary target. Unlike \code{\link{obwoe_gains_score}} which expects pre-aggregated counts,
#' this function takes observation-level data, aggregates it by the specified
#' group variable (bin, WoE, or ID), and then computes all statistical metrics.
#'
#' @param binned_df A \code{data.frame} resulting from a binning transformation (e.g., via
#'   \code{obwoe_apply}), containing at least the following columns:
#'   \describe{
#'     \item{\code{feature}}{Original feature values (optional, for reference).}
#'     \item{\code{bin}}{Character vector of bin labels.}
#'     \item{\code{woe}}{Numeric vector of Weight of Evidence values.}
#'     \item{\code{idbin}}{Numeric vector of bin IDs (required for correct sorting).}
#'   }
#' @param target A numeric vector of binary outcomes (0 for non-event, 1 for event).
#'   Must have the same length as \code{binned_df}. Missing values are not allowed.
#' @param group_var Character string specifying the aggregation key. Options:
#'   \itemize{
#'     \item \code{"bin"}: Group by bin label (default).
#'     \item \code{"woe"}: Group by WoE value.
#'     \item \code{"idbin"}: Group by bin ID.
#'   }
#'
#' @return A \code{data.frame} containing the same extensive set of metrics as
#'   \code{\link{obwoe_gains_score}}, aggregated by \code{group_var} and sorted by \code{idbin}.
#'
#' @details
#' \subsection{Aggregation and Sorting}{
#' The function first aggregates the binary target by the specified \code{group_var}.
#' Crucially, it uses the \code{idbin} column to sort the resulting groups. This ensures
#' that cumulative metrics (like KS and Gini) are calculated based on the logical
#' order of the bins (e.g., low score to high score), not alphabetical order.
#' }
#'
#' \subsection{Advanced Metrics}{
#' In addition to standard credit scoring metrics, this function computes:
#' \itemize{
#'   \item \strong{Jensen-Shannon Divergence}: A symmetrized and smoothed version of
#'     KL divergence, useful for measuring stability between the bin distribution
#'     and the population distribution.
#'   \item \strong{F1-Score, Precision, Recall}: Treating each bin as a potential
#'     classification threshold.
#' }
#' }
#'
#' @references
#' Siddiqi, N. (2006). \emph{Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring}. Wiley.
#'
#' Kullback, S., & Leibler, R. A. (1951). On Information and Sufficiency.
#' \emph{The Annals of Mathematical Statistics}.
#'
#' @examples
#' \donttest{
#' # Mock data representing a binned feature
#' df_binned <- data.frame(
#'   feature = c(10, 20, 30, 10, 20, 50),
#'   bin = c("Low", "Mid", "High", "Low", "Mid", "High"),
#'   woe = c(-0.5, 0.2, 1.1, -0.5, 0.2, 1.1),
#'   idbin = c(1, 2, 3, 1, 2, 3)
#' )
#' target <- c(0, 0, 1, 1, 0, 1)
#'
#' # Calculate gains table grouped by bin ID
#' gt <- obwoe_gains_variable(df_binned, target, group_var = "idbin")
#'
#' # Inspect key metrics
#' print(gt[, c("id", "count", "pos_rate", "lift", "js_divergence")])
#' }
#'
#' @export
obwoe_gains_variable <- function(binned_df, target, group_var = "bin") {
  .Call("_OptimalBinningWoE_OBGainsTableFeature", binned_df, as.numeric(target), group_var, PACKAGE = "OptimalBinningWoE")
}


#' @title Internal: Coerce a Target to Integer Class Labels
#'
#' @description
#' \code{as.integer(target)} truncates silently: a target of \code{0.7}
#' becomes class \code{0}, \code{factor(c(0, 1))} becomes the level codes
#' \code{1, 2}, and \code{"yes"} becomes \code{NA} with only a coercion
#' warning. This helper accepts the encodings that carry integer class labels unambiguously
#' (integer, whole-valued double, logical, and factor or character whose
#' values read as whole numbers) and stops on anything else. Missing values are
#' passed through so that each algorithm reports them with its own message.
#'
#' @param target Vector of class labels.
#'
#' @return An integer vector of the same length.
#'
#' @keywords internal
#' @noRd
.ob_integer_target <- function(target) {
  if (is.integer(target)) {
    return(target)
  }
  if (is.logical(target)) {
    return(as.integer(target))
  }
  if (is.factor(target)) {
    target <- as.character(target)
  }
  if (is.character(target)) {
    num <- suppressWarnings(as.numeric(target))
    if (any(is.na(num) & !is.na(target))) {
      stop("Target must contain numeric class labels (e.g. 0 and 1).", call. = FALSE)
    }
    target <- num
  }
  if (!is.numeric(target)) {
    stop("Target must be a numeric, integer, logical or factor vector.", call. = FALSE)
  }
  ok <- is.na(target) | (is.finite(target) & target == round(target))
  if (!all(ok)) {
    stop("Target must contain whole-number class labels (e.g. 0 and 1); ",
      "found a non-integer or infinite value.",
      call. = FALSE
    )
  }
  if (any(abs(target[!is.na(target)]) > .Machine$integer.max)) {
    stop("Target class labels are out of the integer range.", call. = FALSE)
  }
  as.integer(target)
}


# Does a feature passed to an exported engine hold missing values? NA and
# NaN, and for a categorical feature also the level "NA".
.ob_engine_has_na <- function(feature, type) {
  anyNA(feature) ||
    (type == "categorical" && any(as.character(feature) == "NA", na.rm = TRUE))
}


#' Missing-value bin of an exported engine
#'
#' @param engine The exported \code{ob_numerical_*()} or
#'   \code{ob_categorical_*()} function.
#' @param env The engine's evaluation frame, holding its validated arguments.
#' @param type \code{"numerical"} or \code{"categorical"}.
#' @param min_categories Distinct categories the engine needs among the
#'   non-missing rows (categorical engines that reject a single level).
#'
#' @details
#' Runs \code{engine} on the rows whose \code{feature} is not missing and
#' appends one bin, labeled \code{"NA"}, with the counts of the missing rows.
#' \code{woe}, \code{iv} and \code{total_iv} are recomputed over all bins with
#' \code{.ob_woe_iv()} and the default \code{woe_smoothing} of
#' \code{control.obwoe()}, one class against the rest for a multinomial
#' target; the engine's values move to \code{woe_engine}, \code{iv_engine}
#' and \code{total_iv_engine}. Other per-bin fields get \code{NA} for the new
#' bin, \code{cutpoints} and scalar fields are the engine's, and
#' \code{is_na_bin} flags the bin.
#'
#' @return The engine result with the missing-value bin appended.
#' @keywords internal
#' @noRd
.ob_engine_na_bin <- function(engine, env, type, min_categories = 1L) {
  fname <- substitute(engine)
  feature <- get("feature", envir = env)
  target <- .ob_integer_target(get("target", envir = env))
  if (length(feature) != length(target)) {
    stop("Length of 'feature' and 'target' must match.", call. = FALSE)
  }
  if (anyNA(target)) {
    stop("Target contains missing values, which are not permitted.", call. = FALSE)
  }
  miss <- is.na(feature)
  if (type == "categorical") {
    # The level "NA" cannot be told apart from a missing value once scored.
    literal <- !miss & as.character(feature) == "NA"
    if (any(literal)) {
      .ob_warn(
        "'feature': the level \"NA\" is treated as a missing value.",
        "obwoe_literal_na"
      )
    }
    miss <- miss | literal
  }
  if (all(miss)) {
    stop("Every value of 'feature' is missing; the engine needs non-missing rows to bin.",
      call. = FALSE
    )
  }
  # Missing values are not a category, so they cannot make up the levels an
  # engine requires.
  n_cat <- if (type == "categorical") length(unique(feature[!miss])) else NA_integer_
  if (type == "categorical" && n_cat < min_categories) {
    stop(sprintf(
      "%s needs at least %d distinct categories among the non-missing rows of 'feature'; found %d. Missing values form a bin of their own and do not count as a category.",
      if (is.name(fname)) as.character(fname) else "The engine",
      as.integer(min_categories), n_cat
    ), call. = FALSE)
  }
  # The engine sees the non-missing rows only, which must hold every class.
  n_class <- length(unique(target))
  n_obs_class <- length(unique(target[!miss]))
  if (n_obs_class < max(2L, n_class)) {
    stop(sprintf(
      "The %d non-missing row(s) of 'feature' hold %d of the %d target classes; every class is needed to bin them.",
      sum(!miss), n_obs_class, max(2L, n_class)
    ), call. = FALSE)
  }

  args <- mget(setdiff(names(formals(engine)), "..."), envir = env)
  args$feature <- feature[!miss]
  args$target <- target[!miss]
  # Call the engine by name with symbol arguments, so the conditions it
  # signals name it (ob_numerical_kmb(...)) instead of printing its body.
  if (is.name(fname)) {
    call_env <- list2env(args, parent = environment(engine))
    cl <- as.call(c(list(fname), sapply(names(args), as.name, simplify = FALSE)))
    res <- eval(cl, call_env)
  } else {
    res <- do.call(engine, args)
  }

  y <- target[miss]
  n_na <- length(y)
  J0 <- length(res$bin)
  J <- J0 + 1L
  a <- formals(control.obwoe)$woe_smoothing
  out <- res
  out$id <- c(res$id, if (J0 > 0L) max(res$id) + 1L else 1L)
  out$bin <- c(as.character(res$bin), "NA")
  out$count <- c(res$count, n_na)
  if (!is.null(res$class_counts)) {
    # Multinomial target: classes 0, ..., K - 1, one against the rest.
    cc0 <- as.matrix(res$class_counts)
    K <- ncol(cc0)
    cc <- rbind(cc0, tabulate(y + 1L, K), deparse.level = 0)
    woe <- iv <- matrix(NA_real_, J, K, dimnames = list(NULL, colnames(res$woe)))
    for (k in seq_len(K)) {
      w <- .ob_woe_iv(cc[, k], out$count - cc[, k], a)
      woe[, k] <- w$woe
      iv[, k] <- w$iv
    }
    out$class_counts <- cc
    if (!is.null(res$class_rates)) {
      out$class_rates <- rbind(as.matrix(res$class_rates), cc[J, ] / n_na,
        deparse.level = 0
      )
    }
    out$woe <- woe
    out$iv <- iv
    te <- res$total_iv
    out$total_iv <- colSums(iv)
    out$woe_engine <- rbind(as.matrix(res$woe), NA_real_, deparse.level = 0)
    out$iv_engine <- rbind(as.matrix(res$iv), NA_real_, deparse.level = 0)
    out$total_iv_engine <- if (is.numeric(te) && length(te) == K) {
      te
    } else {
      colSums(as.matrix(res$iv))
    }
  } else {
    b <- c(res$count_pos, sum(y == 1L))
    g <- c(res$count_neg, sum(y == 0L))
    w <- .ob_woe_iv(b, g, a)
    out$count_pos <- b
    out$count_neg <- g
    if (!is.null(res$event_rate)) {
      out$event_rate <- c(res$event_rate, b[J] / n_na)
    }
    te <- res$total_iv
    out$woe <- w$woe
    out$iv <- w$iv
    out$total_iv <- sum(w$iv)
    out$woe_engine <- c(res$woe, NA_real_)
    out$iv_engine <- c(res$iv, NA_real_)
    out$total_iv_engine <- if (is.numeric(te) && length(te) == 1L) te else sum(res$iv)
  }
  # Engine per-bin fields have no value for the missing rows.
  for (f in intersect(.ob_engine_bin_fields(), names(res))) {
    v <- res[[f]]
    if (is.matrix(v) && nrow(v) == J0) {
      out[[f]] <- rbind(v, NA, deparse.level = 0)
    } else if (!is.matrix(v) && length(v) == J0) {
      out[[f]] <- c(v, NA)
    }
  }
  out$is_na_bin <- c(rep(FALSE, J0), TRUE)
  out
}
