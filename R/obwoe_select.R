# ============================================================================ #
# Automated Variable Selection for WoE Scorecards                              #
# ============================================================================ #

#' @title Internal: Siddiqi Information Value Strength Classification
#'
#' @description
#' Vectorized classification of Information Value into the strength bands
#' popularized by Siddiqi (2006). Shared by \code{\link{summary.obwoe}} and
#' \code{\link{obwoe_select}} so both report identical labels.
#'
#' @param iv Numeric vector of total Information Values.
#' @param error Logical vector: did the binning of the feature fail? A
#'   missing or infinite IV is \code{"Error"} for a failed feature and
#'   \code{"Undefined"} otherwise (\code{woe_smoothing = 0} with a bin lacking events or
#'   non-events).
#'
#' @return A factor with levels \code{"Unpredictive"}, \code{"Weak"},
#'   \code{"Medium"}, \code{"Strong"}, \code{"Suspicious"},
#'   \code{"Undefined"}, \code{"Error"}.
#'
#' @keywords internal
.ob_iv_class <- function(iv, error = is.na(iv)) {
  error <- as.logical(error)
  out <- ifelse(!is.na(error) & error, "Error", "Undefined")
  # An infinite IV has no strength band, as for IV_UNDEFINED.
  ok <- is.finite(iv)
  out[ok & iv < 0.02] <- "Unpredictive"
  out[ok & iv >= 0.02 & iv < 0.10] <- "Weak"
  out[ok & iv >= 0.10 & iv < 0.30] <- "Medium"
  out[ok & iv >= 0.30 & iv < 0.50] <- "Strong"
  out[ok & iv >= 0.50] <- "Suspicious"
  factor(out, levels = c(
    "Unpredictive", "Weak", "Medium",
    "Strong", "Suspicious", "Undefined", "Error"
  ))
}


#' @title Internal: Is data.table Available?
#'
#' @description
#' Single point of truth for the fast-path check, so the base-R fallback can be
#' exercised deliberately in the test suite.
#'
#' @return \code{TRUE} when \pkg{data.table} can be loaded.
#'
#' @keywords internal
.ob_has_dt <- function() {
  requireNamespace("data.table", quietly = TRUE)
}


#' @title Internal: Coerce a Table to a tibble
#'
#' @description
#' Returns the table as a tibble, whether it was built as a
#' \code{data.frame} or, on the \pkg{data.table} fast path, as a
#' \code{data.table}, so the class of the result never depends on the
#' installed packages.
#'
#' @param x A \code{data.frame} or \code{data.table}.
#'
#' @return A tibble.
#'
#' @keywords internal
.ob_as_table <- function(x) {
  tibble::as_tibble(as.data.frame(x))
}


#' @title Internal: Wrap a List of Columns as a data.frame
#'
#' @description
#' Builds a \code{data.frame} from an already-validated list of equal-length
#' columns without going through \code{data.frame()}, whose name deparsing and
#' per-column coercion dominate the run time when thousands of small tables are
#' assembled.
#'
#' @param cols A named list of equal-length vectors.
#'
#' @return A \code{data.frame}.
#'
#' @keywords internal
.ob_new_df <- function(cols) {
  n <- if (length(cols) > 0L) length(cols[[1L]]) else 0L
  structure(cols, class = "data.frame", row.names = .set_row_names(n))
}


#' @title Internal: Fast Row Binding of Homogeneous Blocks
#'
#' @description
#' Uses \code{data.table::rbindlist()} when available (O(n) in the number of
#' blocks) and falls back to \code{do.call(rbind, ...)} otherwise. Blocks may
#' be \code{data.frame}s or plain named lists of equal-length columns.
#'
#' @param lst A list of blocks sharing the same columns.
#'
#' @return A single table with all rows stacked.
#'
#' @keywords internal
.ob_rbind <- function(lst) {
  lst <- lst[!vapply(lst, is.null, logical(1))]
  if (length(lst) == 0L) {
    return(NULL)
  }
  if (.ob_has_dt()) {
    return(data.table::rbindlist(lst, use.names = TRUE, fill = TRUE))
  }
  lst <- lapply(lst, function(b) if (is.data.frame(b)) b else .ob_new_df(b))
  do.call(rbind, c(lst, list(make.row.names = FALSE, stringsAsFactors = FALSE)))
}


#' @title Internal: Area Under the ROC Curve for a Binned Score
#'
#' @description
#' AUC, Gini and KS of a score that is constant within each bin, for the
#' event class: a larger score indicates a higher event rate. Bins are sorted
#' by decreasing score and bins sharing a score are merged, so a tie between
#' an event and a non-event counts one half. The AUC equals the trapezoidal
#' area under the binned ROC curve and the normalized Mann-Whitney U
#' statistic of the score on the observations.
#'
#' \deqn{AUC = \frac{1}{N_1 N_0} \sum_{i} n_{1,i}
#'   \left( \sum_{j : s_j < s_i} n_{0,j} + \tfrac{1}{2} n_{0,i} \right),
#'   \qquad Gini = 2\,AUC - 1}
#'
#' @param pos Integer/numeric vector of event counts per bin.
#' @param neg Integer/numeric vector of non-event counts per bin.
#' @param score Numeric vector giving the score attached to each bin.
#'
#' @details
#' Empty bins carry no observation and are ignored. Infinite scores rank
#' first or last. When a non-empty bin has a missing score (a WoE left
#' undefined by \code{woe_smoothing = 0}), or the target has a single class,
#' every metric is \code{NA}.
#'
#' @return A list with \code{auc}, \code{gini}, \code{ks} (proportions) and
#'   \code{ks_index}, the bin (in input order) closing the group at which the
#'   cumulative distributions, accumulated by decreasing score, are farthest
#'   apart.
#'
#' @keywords internal
.ob_auc_ks_binned <- function(pos, neg, score) {
  none <- list(auc = NA_real_, gini = NA_real_, ks = NA_real_, ks_index = NA_integer_)
  pos <- as.numeric(pos)
  neg <- as.numeric(neg)
  score <- as.numeric(score)
  used <- which((pos + neg) > 0)
  if (length(used) == 0L || anyNA(score[used])) {
    return(none)
  }
  n1 <- sum(pos[used])
  n0 <- sum(neg[used])
  if (n1 <= 0 || n0 <= 0) {
    return(none)
  }

  # Decreasing score; ties keep the input order. Equality is tested directly
  # rather than through diff(), so +/-Inf is handled correctly.
  ord <- used[order(-score[used], used)]
  s <- score[ord]
  m <- length(s)
  grp <- if (m == 1L) 1L else cumsum(c(TRUE, s[-1L] != s[-m]))
  p <- as.vector(rowsum(pos[ord], grp, reorder = FALSE))
  g <- as.vector(rowsum(neg[ord], grp, reorder = FALSE))
  last <- ord[cumsum(tabulate(grp))]

  # Non-events in groups ranked below each group, plus half of its own.
  g_below <- n0 - cumsum(g)
  auc <- sum(p * (g_below + 0.5 * g)) / (n1 * n0)

  sep <- abs(cumsum(p) / n1 - cumsum(g) / n0)
  top <- which.max(sep)

  list(auc = auc, gini = 2 * auc - 1, ks = sep[top], ks_index = last[top])
}


#' @title Internal: Monotonicity Diagnostics of a Bin Profile
#'
#' @description
#' Assesses whether a per-bin quantity is ordered across the natural bin
#' sequence. Because the Weight of Evidence is a strictly increasing function
#' of the bin odds, and the event rate is likewise strictly increasing in the
#' odds, monotonicity of the event rate and of the empirical WoE are
#' equivalent statements.
#'
#' @param v Numeric vector indexed by bin id (already in bin order).
#'
#' @return A list with \code{monotonic}, \code{strict}, \code{direction},
#'   \code{n_violations} and \code{spearman}.
#'
#' @keywords internal
.ob_monotonicity <- function(v) {
  empty <- list(
    monotonic = NA, strict = NA, direction = NA_character_,
    n_violations = NA_integer_, spearman = NA_real_
  )

  if (length(v) < 2L || anyNA(v)) {
    if (length(v) == 1L && !anyNA(v)) {
      return(list(
        monotonic = TRUE, strict = TRUE, direction = "single-bin",
        n_violations = 0L, spearman = NA_real_
      ))
    }
    return(empty)
  }

  finite <- all(is.finite(v))
  d <- if (finite) {
    diff(v)
  } else {
    # An infinite WoE (a bin holding a single class, reported unsmoothed) makes
    # diff() return NaN for Inf - Inf and every comparison below NA. Only the
    # direction of each step matters here, so compare instead.
    m <- length(v)
    as.numeric(v[-1L] > v[-m]) - as.numeric(v[-1L] < v[-m])
  }

  non_decreasing <- all(d >= 0)
  non_increasing <- all(d <= 0)
  strict_inc <- all(d > 0)
  strict_dec <- all(d < 0)

  if (strict_inc) {
    direction <- "increasing"
  } else if (strict_dec) {
    direction <- "decreasing"
  } else if (non_decreasing && non_increasing) {
    direction <- "constant"
  } else if (non_decreasing) {
    direction <- "increasing"
  } else if (non_increasing) {
    direction <- "decreasing"
  } else {
    direction <- "non-monotonic"
  }

  # Violations are counted against the dominant trend
  dominant_up <- sum(d[d > 0]) >= abs(sum(d[d < 0]))
  n_viol <- if (dominant_up) sum(d < 0) else sum(d > 0)

  # A constant profile has no rank correlation. The guard is exactly the
  # condition under which cor() would warn about a zero standard deviation,
  # so no warning needs suppressing.
  sp <- NA_real_
  varies <- if (finite) stats::sd(v) > 0 else length(unique(v)) > 1L
  if (varies) {
    sp <- stats::cor(seq_along(v), v, method = "spearman")
  }

  list(
    monotonic = non_decreasing || non_increasing,
    strict = strict_inc || strict_dec,
    direction = direction,
    n_violations = as.integer(n_viol),
    spearman = sp
  )
}


#' @title Internal: Per-Feature Metric Extraction
#'
#' @description
#' Builds the feature-level statistics and the bin-level gains table for a
#' single entry of \code{obj$results}.
#'
#' @param res A single feature result from an \code{"obwoe"} object.
#' @param feature Feature name.
#' @param bin_separator Separator used inside merged categorical bin labels.
#' @param summary_iv The feature's \code{total_iv} in the model summary, used
#'   for results that store no total (see \code{.ob_reported_bins()}).
#'
#' @return A list with \code{summary} (a named list of scalars) and
#'   \code{bins} (a named list of equal-length columns, or \code{NULL}).
#'
#' @keywords internal
.ob_feature_metrics <- function(res, feature, bin_separator = "%;%",
                                summary_iv = NULL) {
  base_row <- list(
    feature = feature,
    type = NA_character_,
    algorithm = NA_character_,
    n_bins = NA_integer_,
    n_obs = NA_integer_,
    n_pos = NA_integer_,
    n_neg = NA_integer_,
    event_rate = NA_real_,
    total_iv = NA_real_,
    iv_class = NA_character_,
    ks = NA_real_,
    gini = NA_real_,
    auc = NA_real_,
    max_lift = NA_real_,
    min_bin_pct = NA_real_,
    min_bin_count = NA_integer_,
    n_degenerate_bins = NA_integer_,
    woe_min = NA_real_,
    woe_max = NA_real_,
    woe_range = NA_real_,
    monotonic = NA,
    monotonic_strict = NA,
    monotonic_direction = NA_character_,
    n_violations = NA_integer_,
    spearman = NA_real_,
    woe_monotonic = NA,
    converged = NA,
    iterations = NA_integer_,
    error = TRUE,
    error_msg = NA_character_
  )

  base_row$type <- if (!is.null(res$type)) res$type else NA_character_
  base_row$algorithm <- if (!is.null(res$algorithm)) res$algorithm else NA_character_

  # ---- Hard failures reported by the binning engine ---------------------- #
  if (!is.null(res$error)) {
    base_row$error_msg <- as.character(res$error)[1L]
    return(list(summary = base_row, bins = NULL))
  }

  # ---- Structural requirements for binary gains statistics --------------- #
  needed <- c("bin", "count", "count_pos", "count_neg", "woe")
  if (!all(needed %in% names(res))) {
    base_row$error_msg <- paste0(
      "Result lacks binary bin counts (", paste(setdiff(needed, names(res)), collapse = ", "),
      "); multinomial or partial results are not supported."
    )
    return(list(summary = base_row, bins = NULL))
  }

  if (is.matrix(res$woe)) {
    base_row$error_msg <- "Multinomial (matrix) WoE is not supported by obwoe_select()."
    return(list(summary = base_row, bins = NULL))
  }

  k <- length(res$bin)
  if (k == 0L || length(res$count) != k || length(res$count_pos) != k ||
    length(res$count_neg) != k || length(res$woe) != k) {
    base_row$error_msg <- "Inconsistent bin vectors returned by the binning algorithm."
    return(list(summary = base_row, bins = NULL))
  }

  # Reported counts, WoE and IV, read as stored and never recomputed.
  rb <- .ob_reported_bins(res, summary_iv)
  ord <- order(rb$id)
  bins <- rb$bin[ord]
  cnt <- rb$count[ord]
  pos <- rb$count_pos[ord]
  neg <- rb$count_neg[ord]
  woe <- rb$woe[ord]
  iv <- rb$iv[ord]
  is_na_bin <- rb$is_na_bin[ord]
  is_special_bin <- rb$is_special_bin[ord]
  id <- rb$id[ord]

  n_obs <- sum(cnt)
  n_pos <- sum(pos)
  n_neg <- sum(neg)

  # ---- Bin-level gains table (C++ engine, 31 metrics) -------------------- #
  gains <- tryCatch(
    obwoe_gains_score(list(
      id = id, bin = bins, count = cnt,
      count_pos = pos, count_neg = neg
    )),
    error = function(e) NULL
  )

  if (is.null(gains)) {
    base_row$error_msg <- "Gains table computation failed for this feature."
    return(list(summary = base_row, bins = NULL))
  }

  # Empirical event rate: strictly increasing in the bin odds, hence
  # rank-equivalent to the empirical WoE while remaining finite everywhere.
  pos_rate <- ifelse(cnt > 0, pos / cnt, NA_real_)

  # Discrimination of the deployed score, the reported WoE (NA bin included).
  disc <- .ob_auc_ks_binned(pos, neg, woe)
  # The missing-value and special-value bins have no place in the order of
  # the bins, so the monotonicity checks skip them.
  in_order <- !is_na_bin & !is_special_bin
  mono_rate <- .ob_monotonicity(pos_rate[in_order])
  mono_woe <- .ob_monotonicity(woe[in_order])

  finite_woe <- woe[is.finite(woe)]

  base_row$error <- FALSE
  base_row$n_bins <- as.integer(k)
  base_row$n_obs <- as.integer(n_obs)
  base_row$n_pos <- as.integer(n_pos)
  base_row$n_neg <- as.integer(n_neg)
  base_row$event_rate <- if (n_obs > 0) n_pos / n_obs else NA_real_
  base_row$total_iv <- rb$total_iv
  # iv_class is assigned by the caller over the whole summary table.
  base_row$ks <- disc$ks
  base_row$gini <- disc$gini
  base_row$auc <- disc$auc
  base_row$max_lift <- if (all(is.na(gains$lift))) NA_real_ else max(gains$lift, na.rm = TRUE)
  # Bin size as in the obwoe() summary: the engine bins only, as a share of
  # the rows that are neither missing nor special.
  size <- .ob_min_bin_size(cnt, in_order)
  base_row$min_bin_pct <- size$min_bin_pct
  base_row$min_bin_count <- size$min_bin_count
  # Degenerate bins are counted among the engine's bins only: the
  # missing-value and special-value bins hold whatever rows fall in them.
  base_row$n_degenerate_bins <- as.integer(sum((pos == 0 | neg == 0) & in_order))
  base_row$woe_min <- if (length(finite_woe)) min(finite_woe) else NA_real_
  base_row$woe_max <- if (length(finite_woe)) max(finite_woe) else NA_real_
  base_row$woe_range <- base_row$woe_max - base_row$woe_min
  base_row$monotonic <- mono_rate$monotonic
  base_row$monotonic_strict <- mono_rate$strict
  base_row$monotonic_direction <- mono_rate$direction
  base_row$n_violations <- mono_rate$n_violations
  base_row$spearman <- mono_rate$spearman
  base_row$woe_monotonic <- mono_woe$monotonic
  # Coerce to a scalar: every field must contribute exactly one value when the
  # per-feature lists are transposed into columns.
  base_row$converged <- if (length(res$converged) > 0L) {
    as.logical(res$converged)[1L]
  } else {
    NA
  }
  base_row$iterations <- if (length(res$iterations) > 0L) {
    as.integer(res$iterations)[1L]
  } else {
    NA_integer_
  }

  # ---- Bin-level detail -------------------------------------------------- #
  lower <- rep(NA_real_, k)
  upper <- rep(NA_real_, k)
  n_cat <- rep(NA_integer_, k)
  cats <- rep(NA_character_, k)

  if (identical(base_row$type, "numerical")) {
    # The missing-value and special-value bins have no interval.
    cp <- res$cutpoints
    cp <- if (is.null(cp)) numeric(0) else sort(unique(as.numeric(cp)))
    if (length(cp) + 1L == sum(in_order)) {
      lower[in_order] <- c(-Inf, cp)
      upper[in_order] <- c(cp, Inf)
    }
  } else {
    # Categories are reported exactly as the algorithm merged them; no
    # trimming, so a value carrying whitespace stays recognizable.
    parts <- .ob_split_categories(bins, bin_separator)
    n_cat <- as.integer(vapply(parts, length, integer(1)))
    cats <- vapply(parts, paste, character(1), collapse = ", ")
  }

  gains_cols <- setdiff(names(gains), c("id", "bin"))
  gains <- as.list(gains[, gains_cols, drop = FALSE])
  # The bin-level gains engine has its own WoE convention: report the fitted
  # WoE, IV and total IV in their place.
  gains$woe <- woe
  gains$iv <- iv
  gains$total_iv <- rep(rb$total_iv, k)
  # 'ks' is the cumulative KS *at* the bin; the feature-level maximum is
  # attached later under the name 'ks', so disambiguate here.
  names(gains)[names(gains) == "ks"] <- "ks_bin"

  bin_tbl <- c(
    list(
      feature = rep(feature, k),
      type = rep(base_row$type, k),
      algorithm = rep(base_row$algorithm, k),
      bin_id = as.integer(seq_len(k)),
      bin = bins,
      bin_lower = lower,
      bin_upper = upper,
      n_categories = n_cat,
      categories = cats,
      is_na_bin = is_na_bin,
      is_special_bin = is_special_bin,
      woe_model = woe
    ),
    gains
  )

  list(summary = base_row, bins = bin_tbl)
}


#' @title Internal: Stratified Fold Assignment
#'
#' @description
#' Assigns each row to one of \code{k} folds, separately within the events
#' and the non-events, so every fold holds \code{floor} or \code{ceiling} of
#' \eqn{n_c / k} rows of each class \eqn{c}.
#'
#' @param y Integer 0/1 vector.
#' @param k Number of folds.
#'
#' @return Integer vector of fold ids in \code{1:k}.
#'
#' @keywords internal
#' @noRd
.ob_strat_folds <- function(y, k) {
  folds <- integer(length(y))
  for (cl in c(0L, 1L)) {
    idx <- which(y == cl)
    ids <- rep_len(seq_len(k), length(idx))
    # Index the permutation explicitly: sample() of one number draws from 1:n.
    folds[idx] <- ids[sample.int(length(ids))]
  }
  folds
}


#' @title Internal: Evaluate an Expression Under a Local Seed
#'
#' @description
#' Runs \code{code} after \code{set.seed(seed)} and restores the caller's
#' random number generator state on exit. With \code{seed = NULL} the code
#' draws from the session stream.
#'
#' @keywords internal
#' @noRd
.ob_with_seed <- function(seed, code) {
  if (is.null(seed)) {
    return(force(code))
  }
  genv <- globalenv()
  had <- exists(".Random.seed", envir = genv, inherits = FALSE)
  old <- if (had) get(".Random.seed", envir = genv, inherits = FALSE)
  on.exit({
    if (had) {
      assign(".Random.seed", old, envir = genv)
    } else if (exists(".Random.seed", envir = genv, inherits = FALSE)) {
      rm(".Random.seed", envir = genv)
    }
  }, add = TRUE)
  set.seed(seed)
  force(code)
}


#' @title Internal: Held-Out IV of One Feature in One Fold
#'
#' @description
#' Reported-convention IV of the held-out rows with the training-fold WoE:
#' \eqn{\sum_j (p_j - q_j) w_j}, where \eqn{w_j} is the WoE of training bin
#' \eqn{j} and \eqn{p_j}, \eqn{q_j} are the held-out event and non-event
#' shares of bin \eqn{j}, smoothed with \code{a}. Held-out rows that fall in
#' no training bin form one extra cell with WoE 0.
#'
#' @param idx Training-bin index of each held-out row (\code{NA}: no bin).
#' @param y Held-out 0/1 target.
#' @param woe Training WoE per bin.
#' @param a The \code{woe_smoothing} constant.
#'
#' @return A number, \code{NA} when undefined.
#'
#' @keywords internal
#' @noRd
.ob_heldout_iv <- function(idx, y, woe, a) {
  J <- length(woe)
  if (anyNA(idx)) {
    idx[is.na(idx)] <- J + 1L
    woe <- c(woe, 0)
    J <- J + 1L
  }
  b <- tabulate(idx[y == 1L], nbins = J)
  g <- tabulate(idx[y == 0L], nbins = J)
  den_b <- sum(b) + a * J
  den_g <- sum(g) + a * J
  if (den_b <= 0 || den_g <= 0) {
    return(NA_real_)
  }
  p <- (b + a) / den_b
  q <- (g + a) / den_g
  sum((p - q) * woe)
}


#' @title Internal: Out-of-Fold Information Value
#'
#' @description
#' Refits the binning of \code{features} on \code{k - 1} folds with the
#' settings stored in \code{obj}, maps the held-out fold with
#' \code{\link{obwoe_apply}} and computes \code{.ob_heldout_iv()} per fold.
#'
#' @param obj An \code{"obwoe"} object with a binary target.
#' @param data The data the IV is estimated on.
#' @param features Features to evaluate.
#' @param k Number of folds.
#'
#' @return A list with \code{iv_oof} and \code{n_folds} (named by feature),
#'   \code{folds} (fold id of each row of \code{data}), \code{fold_iv}
#'   (features x folds matrix) and \code{fold_errors} (error message of each
#'   fold whose refit stopped, named by fold).
#'
#' @keywords internal
#' @noRd
.ob_iv_oof <- function(obj, data, features, k) {
  target <- obj$target
  y <- .ob_encode_event(data[[target]], target, obj$event_level,
    obj$target_levels,
    sample = "data"
  )
  if (anyNA(y)) {
    stop(sprintf(
      "The target '%s' in 'data' has %d missing value(s).", target, sum(is.na(y))
    ), call. = FALSE)
  }
  n_min <- min(sum(y == 1L), sum(y == 0L))
  if (k > n_min) {
    stop(sprintf(
      paste0(
        "'iv_folds' (%d) exceeds the number of rows of the minority class ",
        "(%d); every fold needs events and non-events."
      ),
      k, n_min
    ), call. = FALSE)
  }

  a <- .ob_control_value(obj$control, "woe_smoothing")
  # Per-feature special codes of features left out (failed in the full fit)
  # would make every refit stop.
  ctrl <- obj$control
  sv <- .ob_control_value(ctrl, "special_values")
  if (is.list(ctrl) && is.list(sv)) {
    ctrl$special_values <- sv[intersect(names(sv), features)]
  }
  folds <- .ob_strat_folds(y, k)
  fold_iv <- matrix(NA_real_,
    nrow = length(features), ncol = k,
    dimnames = list(features, paste0("fold", seq_len(k)))
  )
  x <- data[, features, drop = FALSE]
  fold_errors <- character(0)
  quiet <- function(expr) {
    withCallingHandlers(expr,
      warning = function(w) invokeRestart("muffleWarning"),
      message = function(m) invokeRestart("muffleMessage")
    )
  }

  for (i in seq_len(k)) {
    tr <- folds != i
    train <- x[tr, , drop = FALSE]
    # The event is coded 1, so the refit needs no event level.
    train[[target]] <- y[tr]
    fit <- tryCatch(
      quiet(obwoe(train,
        target = target, feature = features,
        min_bins = obj$min_bins, max_bins = obj$max_bins,
        algorithm = obj$algorithm, control = ctrl,
        algorithm_args = if (is.null(obj$algorithm_args)) list() else obj$algorithm_args
      )),
      error = function(e) e
    )
    if (inherits(fit, "error")) {
      fold_errors[as.character(i)] <- conditionMessage(fit)
      next
    }
    ok <- features[vapply(features, function(f) {
      is.null(fit$results[[f]]$error)
    }, logical(1))]
    if (length(ok) == 0L) next
    # Held-out rows are mapped as obwoe_apply() maps new data.
    applied <- quiet(obwoe_apply(x[!tr, ok, drop = FALSE],
      .ob_subset_binning(fit, ok),
      keep_original = FALSE
    ))
    y_te <- y[!tr]
    for (f in ok) {
      res <- fit$results[[f]]
      idx <- match(applied[[paste0(f, "_bin")]], as.character(res$bin))
      fold_iv[f, i] <- .ob_heldout_iv(idx, y_te, as.numeric(res$woe), a)
    }
  }

  n_folds <- rowSums(!is.na(fold_iv))
  iv_oof <- ifelse(n_folds > 0L,
    rowSums(fold_iv, na.rm = TRUE) / pmax(n_folds, 1L), NA_real_
  )
  list(
    iv_oof = stats::setNames(as.numeric(iv_oof), features),
    n_folds = stats::setNames(as.integer(n_folds), features),
    folds = folds, fold_iv = fold_iv, fold_errors = fold_errors
  )
}


#' @title Automated Variable Selection for Weight of Evidence Scorecards
#'
#' @description
#' Screens every binned feature of an \code{"obwoe"} model against the two
#' criteria that govern variable admission in credit risk practice:
#' \strong{predictive strength}, measured by the Information Value and graded
#' with the Siddiqi (2006) bands, and \strong{guaranteed rank ordering},
#' measured by monotonicity of the bin event rate. The function never drops
#' rows: a base with 500 candidate variables yields 500 rows, each carrying a
#' selection flag and the exact reason behind the decision, so the analyst can
#' override the automatic verdict at will.
#'
#' @param obj An object of class \code{"obwoe"} returned by \code{\link{obwoe}}.
#'   The target must be binary; multinomial models are reported as
#'   unsupported rather than silently mis-scored.
#' @param detail Character string controlling the granularity of the result:
#'   \describe{
#'     \item{\code{"summary"}}{One row per feature with its headline metrics
#'       and the selection verdict (default).}
#'     \item{\code{"full"}}{One row per feature \emph{and} optimized bin,
#'       carrying the complete gains table of every variable alongside the
#'       feature-level verdict.}
#'   }
#' @param iv_min Numeric. Minimum admissible total Information Value
#'   (inclusive), in-sample or out-of-fold as chosen by \code{iv_use}.
#'   Default \code{0.02}, the \emph{Unpredictive}/\emph{Weak} boundary. A
#'   missing IV fails this rule.
#' @param iv_max Numeric. Exclusive upper bound on the total Information
#'   Value chosen by \code{iv_use}. Default \code{0.50}, the \emph{Suspicious} threshold: variables at
#'   or above it are rejected because such strength usually signals target
#'   leakage rather than genuine signal. Use \code{Inf} to disable.
#' @param require_monotonic Character string selecting where the ordering
#'   constraint applies:
#'   \describe{
#'     \item{\code{"numeric"}}{Only numerical features must be monotonic
#'       (default). Nominal categories carry no intrinsic order, so their bins
#'       can always be sorted by WoE and are trivially rank-orderable.}
#'     \item{\code{"all"}}{Categorical features must also be monotonic in the
#'       bin order returned by the algorithm.}
#'     \item{\code{"none"}}{The ordering constraint is reported but not
#'       enforced.}
#'   }
#' @param monotonicity Character string. \code{"weak"} (default) accepts
#'   non-decreasing or non-increasing profiles; \code{"strict"} rejects ties
#'   between adjacent bins.
#' @param min_bins Integer. Minimum number of bins a feature must have to be
#'   selected. Default \code{2}.
#' @param max_bins Numeric. Maximum admissible number of bins. Default
#'   \code{Inf}.
#' @param min_bin_pct Numeric in \eqn{[0, 1)}. Minimum share of the smallest
#'   bin, the missing-value and special-value bins left out, among the rows
#'   that are neither missing nor special (the \code{min_bin_pct} column of
#'   the result). Default \code{0} (no constraint); \code{0.05} is the usual
#'   scorecard convention.
#' @param allow_degenerate Logical. If \code{FALSE} (default), features with a
#'   degenerate bin, one holding no events or no non-events, are rejected:
#'   its WoE rests on the smoothing constant (\code{woe_smoothing} of
#'   \code{\link{control.obwoe}}) rather than on observed rows of both
#'   classes, and is undefined when that constant is \code{0}. Only the bins
#'   of the engine's partition are checked; the missing-value and
#'   special-value bins hold whatever rows carry those values and are exempt.
#' @param top_n Integer or \code{NULL} (default). When supplied, only the
#'   \code{top_n} best features among those passing every rule stay selected;
#'   the remainder are flagged \code{"NOT_IN_TOP_N"}. Ranking follows
#'   \code{sort_by}, falling back to alphabetical order when \code{sort_by}
#'   names no metric.
#' @param sort_by Character string giving the ordering of the output and the
#'   ranking used by \code{top_n}: \code{"iv"} (default), \code{"ks"},
#'   \code{"gini"}, \code{"auc"}, \code{"feature"} or \code{"none"}.
#' @param decreasing Logical. Sort the output in decreasing order? Default
#'   \code{TRUE}; ignored when \code{sort_by} is \code{"feature"} or
#'   \code{"none"}. It affects presentation only: \code{rank} and the
#'   \code{top_n} cut always keep the highest values of the ranking metric.
#' @param bin_separator Character string separating merged categories inside a
#'   categorical bin label. Default \code{"\%;\%"}, matching
#'   \code{\link{control.obwoe}}. When the argument is not supplied, the
#'   separator recorded in \code{obj} (the one it was fitted with) is used.
#' @param data A \code{data.frame} holding the target and the binned features,
#'   normally the data \code{obj} was fitted on. Required when
#'   \code{iv_folds} is set; not used otherwise.
#' @param iv_folds \code{NULL} (default) or a whole number \eqn{k \ge 2}. When
#'   set, the out-of-fold IV of every feature is computed by \eqn{k}-fold
#'   cross-validation on \code{data} and reported as \code{iv_oof} (see
#'   "Out-of-fold Information Value" in Details). \eqn{k} may not exceed the
#'   number of rows of the minority class.
#' @param iv_use Which IV \code{iv_min}, \code{iv_max}, the \code{"iv"}
#'   ranking of \code{sort_by} and the \code{quality} tiers use:
#'   \code{"in_sample"} (default, \code{total_iv}) or \code{"oof"}
#'   (\code{iv_oof}, requires \code{iv_folds}). \code{iv_class} always
#'   grades \code{total_iv}.
#' @param seed \code{NULL} (default) or a whole number. When supplied, the folds are
#'   drawn after \code{set.seed(seed)} and the session's random number
#'   generator state is restored afterwards, so the result is reproducible and
#'   the caller's random stream is unchanged. With \code{NULL} the folds are
#'   drawn from the session's random stream.
#'
#' @return A tibble (class \code{"tbl_df"}, which inherits from
#'   \code{data.frame}), whether or not \pkg{data.table} is installed.
#'
#'   With \code{detail = "summary"} the table holds one row per feature:
#'
#'   \tabular{ll}{
#'     \strong{Column} \tab \strong{Meaning} \cr
#'     \code{feature} \tab Variable name \cr
#'     \code{type} \tab \code{"numerical"} or \code{"categorical"} \cr
#'     \code{algorithm} \tab Binning algorithm used \cr
#'     \code{n_bins} \tab Number of optimized bins \cr
#'     \code{n_obs}, \code{n_pos}, \code{n_neg} \tab Population and class counts \cr
#'     \code{event_rate} \tab Overall event rate \cr
#'     \code{total_iv} \tab Total Information Value, as fitted (in-sample) \cr
#'     \code{iv_oof} \tab Out-of-fold Information Value; present only when
#'       \code{iv_folds} is set \cr
#'     \code{iv_oof_folds} \tab Number of folds averaged into \code{iv_oof}
#'       (folds where the binning of the feature failed are left out); present
#'       only when \code{iv_folds} is set \cr
#'     \code{iv_class} \tab Siddiqi strength band; \code{"Undefined"} when
#'       the IV is \code{NA} or infinite (\code{woe_smoothing = 0} with a
#'       bin lacking events or non-events), \code{"Error"} when the binning
#'       failed \cr
#'     \code{ks} \tab Kolmogorov-Smirnov statistic of the WoE score in
#'       \eqn{[0, 1]} \cr
#'     \code{gini}, \code{auc} \tab AUC of the WoE score and
#'       \eqn{2 AUC - 1} (proportions) \cr
#'     \code{max_lift} \tab Largest bin lift over the base rate \cr
#'     \code{min_bin_pct}, \code{min_bin_count} \tab Size of the smallest
#'       bin, the missing-value and special-value bins left out;
#'       \code{min_bin_pct} is its share of the rows that are neither missing
#'       nor special. Both equal the columns of the same name in the
#'       \code{obwoe()} summary \cr
#'     \code{n_degenerate_bins} \tab Bins with zero events or zero
#'       non-events, the missing-value and special-value bins left out \cr
#'     \code{woe_min}, \code{woe_max}, \code{woe_range} \tab Spread of the WoE profile \cr
#'     \code{monotonic}, \code{monotonic_strict} \tab Event-rate ordering flags \cr
#'     \code{monotonic_direction} \tab \code{"increasing"}, \code{"decreasing"},
#'       \code{"constant"} or \code{"non-monotonic"} \cr
#'     \code{n_violations} \tab Adjacent pairs breaking the dominant trend \cr
#'     \code{spearman} \tab Rank correlation between bin order and event rate \cr
#'     \code{woe_monotonic} \tab Ordering of the WoE actually applied \cr
#'     \code{converged}, \code{iterations} \tab Optimizer diagnostics \cr
#'     \code{error}, \code{error_msg} \tab Binning failure flag and message \cr
#'     \code{quality} \tab Excellence tier (see Details) \cr
#'     \code{selected} \tab \strong{Selection flag} \cr
#'     \code{reason} \tab \strong{Machine-readable reason codes} \cr
#'     \code{reason_desc} \tab \strong{Human-readable justification} \cr
#'     \code{rank} \tab Position under \code{sort_by} among selectable features
#'   }
#'
#'   With \code{detail = "full"} the table holds one row per feature \emph{and}
#'   optimized bin. Each row carries the gains table produced by
#'   \code{\link{obwoe_gains_score}} (\code{count}, \code{pos}, \code{neg},
#'   \code{pos_rate}, \code{lift}, \code{cum_pos_perc}, \code{precision},
#'   \code{recall}, \code{f1_score}, \code{kl_divergence},
#'   \code{js_divergence}, and so on), with \code{woe}, \code{iv} and
#'   \code{total_iv} replaced by the fitted values, plus:
#'
#'   \tabular{ll}{
#'     \code{bin_id}, \code{bin} \tab Bin position and label \cr
#'     \code{bin_lower}, \code{bin_upper} \tab Interval bounds of a numerical
#'       bin, on the half-open convention \eqn{(lower, upper]}; \code{NA} for
#'       the missing-value and special-value bins \cr
#'     \code{n_categories}, \code{categories} \tab Categories merged into a
#'       categorical bin \cr
#'     \code{is_na_bin} \tab \code{TRUE} for the missing-value bin \cr
#'     \code{is_special_bin} \tab \code{TRUE} for a special-value bin \cr
#'     \code{woe_model} \tab The fitted WoE, the value applied by
#'       \code{\link{obwoe_apply}} (equal to \code{woe}) \cr
#'     \code{ks_bin} \tab Cumulative KS \emph{at} this bin (the gains-table
#'       \code{ks}), renamed so that \code{ks} keeps its feature-level meaning
#'   }
#'
#'   The feature-level verdict (\code{iv_oof} and \code{iv_oof_folds} when
#'   computed, \code{iv_class}, \code{ks}, \code{gini},
#'   \code{auc}, the monotonicity flags, \code{quality}, \code{selected},
#'   \code{reason}, \code{reason_desc}, \code{rank}) is repeated on every bin
#'   row. Variables whose binning failed have no bins and appear as a single
#'   placeholder row, so the row count never hides a candidate variable.
#'
#' @details
#' \subsection{Predictive strength}{
#'
#' The Information Value of a binned variable aggregates the divergence
#' between the event and non-event distributions:
#'
#' \deqn{IV = \sum_{i=1}^{k} (p_i - q_i) \ln(p_i / q_i), \qquad
#'   p_i = \frac{n_{1,i} + a}{N_1 + a k}, \quad
#'   q_i = \frac{n_{0,i} + a}{N_0 + a k}}
#'
#' where \eqn{n_{1,i}} and \eqn{n_{0,i}} are the event and non-event counts of
#' bin \eqn{i} (the missing-value bin included) and \eqn{a} is
#' \code{woe_smoothing} of \code{\link{control.obwoe}}. This is the
#' symmetrized Kullback-Leibler divergence (Jeffreys divergence) between the
#' two conditional distributions. \code{total_iv} is read from the fitted
#' model, so it equals \code{summary(obj)} and \code{\link{obwoe_gains}};
#' objects whose results lack \code{is_na_bin} report their stored total IV.
#'
#' Bands follow Siddiqi (2006): \eqn{IV < 0.02} unpredictive,
#' \eqn{[0.02, 0.10)} weak, \eqn{[0.10, 0.30)} medium, \eqn{[0.30, 0.50)}
#' strong, \eqn{\ge 0.50} suspicious. The upper band is excluded by default:
#' an IV above 0.5 on a single variable is, in practice, far more often a
#' symptom of leakage than of a genuinely dominant predictor.
#'
#' The IV is computed on the data the binning was fitted on. It grows with
#' the number of bins and, for categorical variables, with the number of
#' levels, so a fine partition or a high-cardinality variable can rank high
#' on in-sample IV alone; in-sample IV overstates the predictive value of a
#' binning. \code{iv_oof} (argument \code{iv_folds}) is the held-out
#' estimate.
#' }
#'
#' \subsection{Out-of-fold Information Value}{
#'
#' With \code{iv_folds = k}, the rows of \code{data} are split into \eqn{k}
#' folds stratified by the target. For each fold \eqn{f}, the binning of every
#' feature is refitted on the other \eqn{k - 1} folds with the settings stored
#' in \code{obj} (algorithm, \code{min_bins}, \code{max_bins},
#' \code{control} including \code{woe_smoothing}, \code{min_level_count} and
#' \code{special_values}, \code{algorithm_args}, and the event level). The
#' held-out rows are mapped to the training bins by the rules of
#' \code{\link{obwoe_apply}}: missing values to the missing-value bin, special
#' codes to their bins, pooled and unseen categories to the \code{"(other)"}
#' bin. Held-out rows in no training bin (a missing value or an unseen
#' category the training fold has no bin for) form one extra cell with WoE 0,
#' the value \code{\link{obwoe_apply}} gives them by default. With
#' \eqn{w_j^{train}} the training-fold WoE of bin \eqn{j}, \eqn{b_j} and
#' \eqn{g_j} the held-out event and non-event counts of cell \eqn{j},
#' \eqn{B} and \eqn{G} their totals, \eqn{J} the number of cells and
#' \eqn{a} = \code{woe_smoothing},
#'
#' \deqn{IV_f = \sum_{j=1}^{J} (p_j - q_j)\, w_j^{train}, \qquad
#'   p_j = \frac{b_j + a}{B + a J}, \quad q_j = \frac{g_j + a}{G + a J}}
#'
#' and \code{iv_oof} is the mean of \eqn{IV_f} over the folds. A binning
#' that carries no signal gives \code{iv_oof} near zero or negative however
#' large its in-sample IV, because the held-out shares do not follow the
#' training WoE. Since the binning is refitted in each fold, \code{iv_oof}
#' evaluates the binning procedure rather than the single partition in
#' \code{obj}, and can exceed \code{total_iv} when the fit on all rows found
#' a weaker partition than the fold fits. A fold where the binning of a
#' feature fails is left out of that feature's mean, with a warning that
#' quotes the error of any refit that stopped;
#' warnings and messages of the refits themselves are not repeated. The fold
#' assignment and the per-fold values are stored in the
#' \code{"obwoe_criteria"} attribute (\code{fold_id}, the fold of each row
#' of \code{data}, and \code{iv_oof_by_fold}, a features by folds matrix).
#' }
#'
#' \subsection{Guaranteed ordering}{
#'
#' A variable is rank-ordering when its event rate moves in one direction
#' across the bin sequence. Writing the bin odds as
#' \eqn{\theta_i = n_{1,i} / n_{0,i}}, both quantities used in scorecards are
#' strictly increasing transformations of \eqn{\theta_i}:
#'
#' \deqn{\pi_i = \frac{n_{1,i}}{n_{1,i} + n_{0,i}} = \frac{\theta_i}{1 + \theta_i},
#'   \qquad WoE_i = \ln \theta_i + \ln \frac{N_0}{N_1}}
#'
#' so monotonicity of the event rate \eqn{\pi_i} and of the empirical WoE are
#' the same statement. The check is therefore performed once, on \eqn{\pi_i},
#' which stays finite even when a bin holds a single class; the ordering of
#' the WoE actually applied by the algorithm is reported separately in
#' \code{woe_monotonic}.
#'
#' The missing-value bin (\code{is_na_bin}) and the special-value bins
#' (\code{is_special_bin}) have no place in the bin order and are left out of
#' the monotonicity checks. They are also left out of the degenerate-bin
#' count: a missing-value bin of a few rows, all of one class, does not by
#' itself reject a feature.
#'
#' For numerical variables the bin sequence is intrinsic (ordered intervals),
#' making monotonicity a genuine constraint. For nominal categorical variables
#' the sequence is a free relabeling, so a non-monotonic profile can always
#' be repaired by sorting; the default \code{require_monotonic = "numeric"}
#' reflects this asymmetry.
#' }
#'
#' \subsection{Discrimination metrics}{
#'
#' \code{ks}, \code{auc} and \code{gini} describe the \emph{deployed} score,
#' that is the fitted WoE of each bin (the missing-value bin included) —
#' exactly what \code{\link{obwoe_apply}} writes out and what a downstream
#' logistic regression consumes. \code{auc} is the AUC of the WoE score, where
#' a larger WoE indicates a higher event rate. Bins are sorted by decreasing
#' WoE and merged when tied, then
#'
#' \deqn{KS = \max_i \left| F_1(i) - F_0(i) \right|, \qquad
#'   AUC = \frac{1}{N_1 N_0} \sum_i n_{1,i}
#'   \left( \sum_{j : s_j < s_i} n_{0,j} + \tfrac{1}{2} n_{0,i} \right),
#'   \qquad Gini = 2\,AUC - 1}
#'
#' where \eqn{s_i} is the bin WoE and \eqn{F_1, F_0} are the cumulative event
#' and non-event distributions in that order. The AUC expression is the
#' tie-corrected Mann-Whitney U statistic and reproduces, to machine precision,
#' both the trapezoidal area under the binned ROC curve and the rank-based AUC
#' computed on the WoE-transformed observations, ties counted one half.
#' Ranking by WoE rather than by bin id makes \code{ks} the true KS of the
#' transformed variable even when the binning is not monotonic. The three
#' metrics are \code{NA} when a non-empty bin has an undefined WoE
#' (\code{woe_smoothing = 0} with a bin lacking events or non-events). They
#' are the values \code{\link{obwoe_gains}} reports (there \code{ks} and
#' \code{gini} in percent).
#' }
#'
#' \subsection{Excellence tiers}{
#'
#' \code{quality} summarizes how cleanly the algorithm categorized a variable:
#'
#' \tabular{ll}{
#'   \strong{Tier} \tab \strong{Definition} \cr
#'   \code{Excellent} \tab Selected, strictly monotonic, \eqn{IV \ge 0.10},
#'     at least 3 bins, no degenerate bin, \code{min_bin_pct} \eqn{\ge 0.05} \cr
#'   \code{Good} \tab Selected, monotonic, \eqn{IV \ge 0.10} \cr
#'   \code{Fair} \tab Selected under every active rule but failing one of the
#'     structural refinements above \cr
#'   \code{Rejected} \tab Not selected
#' }
#' }
#'
#' \subsection{Reason codes}{
#'
#' \code{reason} concatenates every violated rule with \code{";"}, so a
#' variable rejected on two counts reports both:
#'
#' \tabular{ll}{
#'   \code{OK} \tab Passed every active rule \cr
#'   \code{BINNING_ERROR} \tab The algorithm failed on this variable \cr
#'   \code{IV_UNDEFINED} \tab The IV is \code{NA} or infinite, e.g.
#'     \code{woe_smoothing = 0} with a bin lacking events or non-events, or
#'     an out-of-fold IV with no successful fold \cr
#'   \code{IV_BELOW_MIN} \tab \eqn{IV <} \code{iv_min} \cr
#'   \code{IV_SUSPICIOUS} \tab \eqn{IV \ge} \code{iv_max} (leakage risk) \cr
#'   \code{NOT_MONOTONIC} \tab Event rate not ordered across bins \cr
#'   \code{TOO_FEW_BINS} \tab Fewer bins than \code{min_bins} \cr
#'   \code{TOO_MANY_BINS} \tab More bins than \code{max_bins} \cr
#'   \code{SMALL_BIN} \tab Smallest engine bin below \code{min_bin_pct}
#'     (see \code{min_bin_pct} in Value) \cr
#'   \code{DEGENERATE_BIN} \tab A bin other than the missing-value and
#'     special-value bins holds no events or no non-events \cr
#'   \code{NOT_IN_TOP_N} \tab Passed the rules but ranked below \code{top_n}
#' }
#' }
#'
#' @references
#' Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
#' Intelligent Credit Scoring. \emph{John Wiley & Sons}.
#' \doi{10.1002/9781119201731}
#'
#' Thomas, L. C., Edelman, D. B., & Crook, J. N. (2002). Credit Scoring and
#' Its Applications. \emph{SIAM Monographs on Mathematical Modeling and
#' Computation}. \doi{10.1137/1.9780898718317}
#'
#' Hand, D. J., & Till, R. J. (2001). A Simple Generalisation of the Area
#' Under the ROC Curve for Multiple Class Classification Problems.
#' \emph{Machine Learning}, 45(2), 171-186. \doi{10.1023/A:1010920819831}
#'
#' Kullback, S., & Leibler, R. A. (1951). On Information and Sufficiency.
#' \emph{The Annals of Mathematical Statistics}, 22(1), 79-86.
#' \doi{10.1214/aoms/1177729694}
#'
#' @seealso
#' \code{\link{obwoe}} for fitting the binning,
#' \code{\link{obwoe_sql}} for exporting the selected variables as SQL,
#' \code{\link{obwoe_gains_score}} for the underlying bin-level engine,
#' \code{\link{summary.obwoe}} for the compact model overview.
#'
#' @examples
#' \donttest{
#' set.seed(42)
#' n <- 2000
#' df <- data.frame(
#'   age = rnorm(n, 40, 12),
#'   income = exp(rnorm(n, 10, 0.7)),
#'   noise = rnorm(n),
#'   region = sample(c("N", "S", "E", "W"), n, replace = TRUE)
#' )
#' df$target <- rbinom(n, 1, plogis(-1.2 + 0.05 * (df$age - 40)))
#'
#' model <- obwoe(df, target = "target", max_bins = 6)
#'
#' # One row per variable, every candidate kept
#' sel <- obwoe_select(model)
#' sel[, c("feature", "total_iv", "iv_class", "ks", "monotonic", "selected", "reason")]
#'
#' # Full gains detail for every optimized bin
#' det <- obwoe_select(model, detail = "full")
#' head(det[, c("feature", "bin", "count", "pos_rate", "woe", "iv", "selected")])
#'
#' # Screen on the out-of-fold IV (5 folds) instead of the in-sample IV
#' oof <- obwoe_select(model,
#'   data = df, iv_folds = 5, iv_use = "oof", seed = 1
#' )
#' oof[, c("feature", "total_iv", "iv_oof", "selected")]
#'
#' # Stricter policy: monotonic everywhere, 5% minimum bin, top 10 by KS
#' strict <- obwoe_select(model,
#'   require_monotonic = "all", monotonicity = "strict",
#'   min_bin_pct = 0.05, top_n = 10, sort_by = "ks"
#' )
#' }
#'
#' @importFrom stats cor sd
#' @export
obwoe_select <- function(obj,
                         detail = c("summary", "full"),
                         iv_min = 0.02,
                         iv_max = 0.50,
                         require_monotonic = c("numeric", "all", "none"),
                         monotonicity = c("weak", "strict"),
                         min_bins = 2L,
                         max_bins = Inf,
                         min_bin_pct = 0,
                         allow_degenerate = FALSE,
                         top_n = NULL,
                         sort_by = c("iv", "ks", "gini", "auc", "feature", "none"),
                         decreasing = TRUE,
                         bin_separator = "%;%",
                         data = NULL,
                         iv_folds = NULL,
                         iv_use = c("in_sample", "oof"),
                         seed = NULL) {
  detail <- match.arg(detail)
  require_monotonic <- match.arg(require_monotonic)
  monotonicity <- match.arg(monotonicity)
  sort_by <- match.arg(sort_by)
  iv_use <- match.arg(iv_use)

  # ------------------------------------------------------------------------ #
  # 1. Validation
  # ------------------------------------------------------------------------ #
  if (!inherits(obj, "obwoe")) {
    stop("'obj' must be an object of class 'obwoe' produced by obwoe().")
  }

  if (!is.numeric(iv_min) || length(iv_min) != 1L || is.na(iv_min) || iv_min < 0) {
    stop("'iv_min' must be a single non-negative number.")
  }
  if (!is.numeric(iv_max) || length(iv_max) != 1L || is.na(iv_max)) {
    stop("'iv_max' must be a single number (possibly Inf).")
  }
  if (iv_max <= iv_min) {
    stop("'iv_max' must be strictly greater than 'iv_min'.")
  }
  if (!is.numeric(min_bin_pct) || length(min_bin_pct) != 1L ||
    is.na(min_bin_pct) || min_bin_pct < 0 || min_bin_pct >= 1) {
    stop("'min_bin_pct' must be a single number in [0, 1).")
  }
  if (!is.logical(allow_degenerate) || length(allow_degenerate) != 1L) {
    stop("'allow_degenerate' must be a single logical value.")
  }

  min_bins <- as.integer(min_bins)
  if (is.na(min_bins) || min_bins < 1L) {
    stop("'min_bins' must be a single integer >= 1.")
  }
  if (!is.numeric(max_bins) || length(max_bins) != 1L || is.na(max_bins) ||
    max_bins < min_bins) {
    stop("'max_bins' must be a single number >= 'min_bins'.")
  }

  if (!is.null(top_n)) {
    top_n <- as.integer(top_n)
    if (is.na(top_n) || top_n < 1L) {
      stop("'top_n' must be NULL or a single integer >= 1.")
    }
  }

  if (!is.null(iv_folds)) {
    if (!is.numeric(iv_folds) || length(iv_folds) != 1L ||
      !is.finite(iv_folds) || iv_folds != round(iv_folds) || iv_folds < 2 ||
      iv_folds > .Machine$integer.max) {
      stop(paste(
        "'iv_folds' must be NULL or a single whole number >= 2, at most the",
        "number of rows of the minority class."
      ))
    }
    iv_folds <- as.integer(iv_folds)
    if (is.null(data)) {
      stop(
        "'data' is required when 'iv_folds' is set: the out-of-fold IV ",
        "refits the binning on folds of the data."
      )
    }
    if (!is.data.frame(data)) {
      stop("'data' must be a data.frame.")
    }
  }
  if (identical(iv_use, "oof") && is.null(iv_folds)) {
    stop("iv_use = \"oof\" requires 'iv_folds'.")
  }
  if (!is.null(seed) &&
    (!is.numeric(seed) || length(seed) != 1L || !is.finite(seed) ||
      seed != round(seed) || abs(seed) > .Machine$integer.max)) {
    stop("'seed' must be NULL or a single whole number.")
  }

  # Unless the caller chose one, report grouped categories split on the
  # separator the model was actually fitted with.
  if (missing(bin_separator)) {
    bin_separator <- .ob_bin_separator(obj, default = bin_separator)
  }

  if (identical(obj$target_type, "multinomial")) {
    stop(
      "obwoe_select() supports binary targets only. The supplied model was ",
      "fitted on a multinomial target."
    )
  }

  features <- names(obj$results)
  if (length(features) == 0L) {
    stop("'obj' contains no binning results.")
  }

  if (!is.null(iv_folds)) {
    need <- c("min_bins", "max_bins", "algorithm", "event_level", "target_levels")
    if (!all(vapply(need, function(nm) !is.null(obj[[nm]]), logical(1)))) {
      stop(
        "'obj' does not record the settings it was fitted with; refit it ",
        "with obwoe() to compute the out-of-fold IV."
      )
    }
    absent <- setdiff(c(obj$target, features), names(data))
    if (length(absent) > 0L) {
      stop(sprintf(
        "Column(s) of the fitted binning not found in 'data': %s",
        paste(absent, collapse = ", ")
      ))
    }
  }

  # ------------------------------------------------------------------------ #
  # 2. Per-feature metrics (single pass over the results list)
  # ------------------------------------------------------------------------ #
  summary_iv <- stats::setNames(obj$summary$total_iv, obj$summary$feature)
  metrics <- lapply(features, function(f) {
    .ob_feature_metrics(obj$results[[f]], f,
      bin_separator = bin_separator,
      summary_iv = if (f %in% names(summary_iv)) summary_iv[[f]]
    )
  })

  # Transpose the list of per-feature scalars into columns in one pass: this is
  # markedly faster than building and stacking one data.frame per feature, which
  # matters when the base carries hundreds of candidate variables.
  field <- names(metrics[[1L]]$summary)
  summ <- .ob_new_df(stats::setNames(
    lapply(field, function(cn) {
      unlist(lapply(metrics, function(m) m$summary[[cn]]), use.names = FALSE)
    }),
    field
  ))

  # Out-of-fold IV beside total_iv, for the features binned in obj.
  oof <- NULL
  if (!is.null(iv_folds)) {
    fit_ok <- summ$feature[!summ$error]
    oof <- .ob_with_seed(seed, .ob_iv_oof(obj, data, fit_ok, iv_folds))
    iv_oof <- rep(NA_real_, nrow(summ))
    oof_n <- rep(0L, nrow(summ))
    hit <- match(fit_ok, summ$feature)
    iv_oof[hit] <- oof$iv_oof[fit_ok]
    oof_n[hit] <- oof$n_folds[fit_ok]
    at <- match("total_iv", names(summ))
    summ <- .ob_new_df(c(
      as.list(summ)[seq_len(at)],
      list(iv_oof = iv_oof, iv_oof_folds = oof_n),
      as.list(summ)[-seq_len(at)]
    ))
    short <- fit_ok[oof$n_folds[fit_ok] < iv_folds]
    if (length(short) > 0L) {
      why <- if (length(oof$fold_errors) > 0L) {
        paste0(" ", paste(sprintf(
          "Fold %s stopped: %s", names(oof$fold_errors),
          sub("\\.+$", "", oof$fold_errors)
        ), collapse = ". "), ".")
      } else {
        ""
      }
      warning(sprintf(
        paste0(
          "Out-of-fold IV: the binning failed in some of the %d folds for: ",
          "%s. iv_oof averages the folds where it succeeded (iv_oof_folds).%s"
        ),
        iv_folds,
        paste(sprintf("%s (%d)", short, iv_folds - oof$n_folds[short]),
          collapse = ", "
        ),
        why
      ), call. = FALSE)
    }
  }

  # ------------------------------------------------------------------------ #
  # 3. Rule evaluation (fully vectorized across features)
  # ------------------------------------------------------------------------ #
  n <- nrow(summ)

  fail_error <- summ$error
  # The IV the thresholds apply to: in-sample or out-of-fold.
  iv <- if (identical(iv_use, "oof")) summ$iv_oof else summ$total_iv

  # An NA or infinite IV has no place on the IV scale: its own reason code.
  fail_iv_undef <- !fail_error & !is.finite(iv)
  fail_iv_low <- !fail_error & is.finite(iv) & iv < iv_min
  fail_iv_high <- !fail_error & is.finite(iv) & iv >= iv_max

  mono_ok <- if (identical(monotonicity, "strict")) {
    summ$monotonic_strict
  } else {
    summ$monotonic
  }
  mono_ok[is.na(mono_ok)] <- FALSE

  mono_applies <- switch(require_monotonic,
    "all" = rep(TRUE, n),
    "numeric" = summ$type %in% "numerical",
    "none" = rep(FALSE, n)
  )
  fail_mono <- !fail_error & mono_applies & !mono_ok

  fail_few_bins <- !fail_error & (is.na(summ$n_bins) | summ$n_bins < min_bins)
  fail_many_bins <- !fail_error & !is.na(summ$n_bins) & summ$n_bins > max_bins
  fail_small_bin <- !fail_error & min_bin_pct > 0 &
    (is.na(summ$min_bin_pct) | summ$min_bin_pct < min_bin_pct)
  fail_degenerate <- !fail_error & !allow_degenerate &
    !is.na(summ$n_degenerate_bins) & summ$n_degenerate_bins > 0L

  rule_flags <- list(
    BINNING_ERROR = fail_error,
    IV_UNDEFINED = fail_iv_undef,
    IV_BELOW_MIN = fail_iv_low,
    IV_SUSPICIOUS = fail_iv_high,
    NOT_MONOTONIC = fail_mono,
    TOO_FEW_BINS = fail_few_bins,
    TOO_MANY_BINS = fail_many_bins,
    SMALL_BIN = fail_small_bin,
    DEGENERATE_BIN = fail_degenerate
  )

  iv_name <- if (identical(iv_use, "oof")) {
    "Out-of-fold Information Value"
  } else {
    "Information Value"
  }
  rule_desc <- c(
    BINNING_ERROR = "binning algorithm failed for this variable",
    IV_UNDEFINED = sprintf("%s is undefined (NA or infinite)", iv_name),
    IV_BELOW_MIN = sprintf("%s below the %.4g minimum", iv_name, iv_min),
    IV_SUSPICIOUS = sprintf(
      "%s at or above %.4g (suspicious: possible target leakage)",
      iv_name, iv_max
    ),
    NOT_MONOTONIC = sprintf(
      "event rate is not %s monotonic across the optimized bins",
      if (identical(monotonicity, "strict")) "strictly" else "weakly"
    ),
    TOO_FEW_BINS = sprintf("fewer than %d optimized bins", min_bins),
    TOO_MANY_BINS = sprintf("more than %g optimized bins", max_bins),
    SMALL_BIN = sprintf(
      paste(
        "smallest bin holds less than %.2f%% of the rows",
        "that are neither missing nor special"
      ),
      100 * min_bin_pct
    ),
    DEGENERATE_BIN = "at least one bin has no events or no non-events",
    NOT_IN_TOP_N = "passed every rule but ranked below the requested top_n cut"
  )

  fail_mat <- do.call(cbind, rule_flags)
  colnames(fail_mat) <- names(rule_flags)
  n_fail <- rowSums(fail_mat)

  passed <- n_fail == 0L

  # ------------------------------------------------------------------------ #
  # 4. Ranking and optional top_n cut
  # ------------------------------------------------------------------------ #
  rank_col <- switch(sort_by,
    "iv" = iv,
    "ks" = summ$ks,
    "gini" = summ$gini,
    "auc" = summ$auc,
    "feature" = NULL,
    "none" = NULL
  )

  summ$rank <- NA_integer_
  if (!is.null(rank_col) && any(passed)) {
    idx <- which(passed)
    ordering <- idx[order(rank_col[idx], decreasing = TRUE, na.last = TRUE)]
    summ$rank[ordering] <- seq_along(ordering)
  } else if (any(passed)) {
    idx <- which(passed)
    ordering <- idx[order(summ$feature[idx])]
    summ$rank[ordering] <- seq_along(ordering)
  }

  fail_top_n <- rep(FALSE, n)
  if (!is.null(top_n)) {
    fail_top_n <- passed & !is.na(summ$rank) & summ$rank > top_n
  }

  selected <- passed & !fail_top_n

  # ------------------------------------------------------------------------ #
  # 5. Reason codes and descriptions
  # ------------------------------------------------------------------------ #
  all_flags <- cbind(fail_mat, NOT_IN_TOP_N = fail_top_n)
  codes <- colnames(all_flags)

  reason <- rep("OK", n)
  reason_desc <- rep("selected: passed every active screening rule", n)

  any_fail <- which(rowSums(all_flags) > 0L)
  if (length(any_fail) > 0L) {
    hit <- lapply(any_fail, function(i) codes[all_flags[i, ]])
    reason[any_fail] <- vapply(hit, paste, character(1), collapse = ";")
    reason_desc[any_fail] <- vapply(
      seq_along(any_fail),
      function(j) {
        i <- any_fail[j]
        msg <- paste(rule_desc[hit[[j]]], collapse = "; ")
        if (identical(hit[[j]], "BINNING_ERROR") && !is.na(summ$error_msg[i])) {
          msg <- paste0(msg, " (", summ$error_msg[i], ")")
        }
        paste0("rejected: ", msg)
      },
      character(1)
    )
  }

  # ------------------------------------------------------------------------ #
  # 6. Excellence tiers
  # ------------------------------------------------------------------------ #
  strict_mono <- !is.na(summ$monotonic_strict) & summ$monotonic_strict
  weak_mono <- !is.na(summ$monotonic) & summ$monotonic
  iv_material <- !is.na(iv) & iv >= 0.10
  clean_bins <- !is.na(summ$n_degenerate_bins) & summ$n_degenerate_bins == 0L
  enough_bins <- !is.na(summ$n_bins) & summ$n_bins >= 3L
  fat_bins <- !is.na(summ$min_bin_pct) & summ$min_bin_pct >= 0.05

  quality <- rep("Rejected", n)
  quality[selected] <- "Fair"
  quality[selected & weak_mono & iv_material] <- "Good"
  quality[selected & strict_mono & iv_material & clean_bins &
    enough_bins & fat_bins] <- "Excellent"

  summ$quality <- factor(
    quality,
    levels = c("Excellent", "Good", "Fair", "Rejected")
  )
  summ$selected <- selected
  summ$reason <- reason
  summ$reason_desc <- reason_desc

  summ$iv_class <- .ob_iv_class(summ$total_iv, summ$error)

  # ------------------------------------------------------------------------ #
  # 7. Output ordering
  # ------------------------------------------------------------------------ #
  ord <- switch(sort_by,
    "feature" = order(summ$feature),
    "none" = seq_len(n),
    order(!summ$selected, rank_col * (if (decreasing) -1 else 1), summ$feature)
  )
  summ <- summ[ord, , drop = FALSE]
  rownames(summ) <- NULL

  criteria <- list(
    iv_min = iv_min, iv_max = iv_max,
    require_monotonic = require_monotonic, monotonicity = monotonicity,
    min_bins = min_bins, max_bins = max_bins,
    min_bin_pct = min_bin_pct, allow_degenerate = allow_degenerate,
    top_n = top_n, sort_by = sort_by,
    iv_folds = iv_folds, iv_use = iv_use, seed = seed,
    n_features = n, n_selected = sum(selected)
  )
  if (!is.null(oof)) {
    criteria$fold_id <- oof$folds
    criteria$iv_oof_by_fold <- oof$fold_iv
  }

  # ------------------------------------------------------------------------ #
  # 8. Optional bin-level expansion
  # ------------------------------------------------------------------------ #
  if (identical(detail, "summary")) {
    out <- .ob_as_table(summ)
    attr(out, "obwoe_criteria") <- criteria
    return(out)
  }

  bins <- .ob_rbind(lapply(metrics, `[[`, "bins"))

  if (is.null(bins)) {
    # No feature produced a usable gains table: return the verdicts alone so
    # the caller still sees one row per variable.
    out <- .ob_as_table(summ)
    attr(out, "obwoe_criteria") <- criteria
    return(out)
  }

  bins <- .ob_new_df(as.list(bins))

  # Feature-level verdict columns attached to every bin. 'total_iv' is not
  # repeated here: the gains table already carries it with the same value.
  verdict_cols <- c(
    if (!is.null(oof)) c("iv_oof", "iv_oof_folds"),
    "iv_class", "ks", "gini", "auc",
    "monotonic", "monotonic_strict", "monotonic_direction",
    "quality", "selected", "reason", "reason_desc", "rank"
  )

  # Features whose binning failed contribute no bins. Add a placeholder row for
  # each so the promise of "every candidate variable appears in the output"
  # still holds at bin level.
  missing_feats <- setdiff(summ$feature, bins$feature)
  if (length(missing_feats) > 0L) {
    stub <- bins[rep(NA_integer_, length(missing_feats)), , drop = FALSE]
    rownames(stub) <- NULL
    m <- match(missing_feats, summ$feature)
    stub$feature <- missing_feats
    stub$type <- summ$type[m]
    stub$algorithm <- summ$algorithm[m]
    bins <- .ob_new_df(as.list(.ob_rbind(list(bins, stub))))
  }

  key <- match(bins$feature, summ$feature)
  for (v in verdict_cols) {
    bins[[v]] <- summ[[v]][key]
  }

  bins <- bins[order(key, bins$bin_id, na.last = TRUE), , drop = FALSE]
  rownames(bins) <- NULL

  out <- .ob_as_table(bins)
  attr(out, "obwoe_criteria") <- criteria
  out
}
