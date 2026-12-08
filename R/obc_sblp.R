#' Exact Dynamic Programming for Categorical Variables (named sblp)
#'
#' This function performs binning for categorical variables by exact dynamic
#' programming: categories (after rare categories are grouped) are sorted by
#' event rate, and a dynamic program finds the contiguous partition of that
#' order that maximizes the Information Value (IV) under the engine's own
#' Laplace smoothing. Despite the name (Similarity-Based Logistic
#' Partitioning), no logistic model is fitted.
#'
#' The SBLP algorithm follows these steps:
#' \enumerate{
#'   \item \strong{Preprocessing}: Handling of missing values and calculation of
#'         initial statistics.
#'   \item \strong{Rare Category Consolidation}: Categories with frequency below
#'         \code{bin_cutoff} are merged with categories of similar smoothed
#'         event rate.
#'   \item \strong{Sorting}: Unique categories (or merged groups) are sorted by
#'         their exact empirical event rate (probability of target=1).
#'   \item \strong{Dynamic Programming}: for every number of bins \eqn{K} in
#'         \code{[min_bins, max_bins]}, an exact DP over the sorted sequence
#'         finds the contiguous partition that maximizes the total IV computed
#'         with the same smoothing (\code{alpha}, \eqn{K}) as the reported
#'         IV; the \eqn{K} with the largest IV is kept (the smallest on ties).
#' }
#'
#' The DP optimizes exactly the reported \code{total_iv} over every \eqn{K} in
#' \code{[min_bins, max_bins]}, and categories are ordered by their exact
#' event rate. No post-processing merges or re-chunks the bins: bins
#' contiguous in event-rate order are monotone by construction.
#'
#' A key feature of this implementation is the use of \strong{Laplace Smoothing}
#' (controlled by the \code{alpha} parameter) to prevent infinite WoE values
#' and stabilize estimates for categories with small counts.
#'
#' Mathematical definitions with smoothing:
#'
#' The smoothed event rate \eqn{p_i} for a bin is calculated as:
#' \deqn{p_i = \frac{n_{pos} + \alpha}{n_{total} + 2\alpha}}{
#' p_i = (n_pos + alpha) / (n_total + 2*alpha)}
#'
#' The Weight of Evidence (WoE) is computed using smoothed proportions:
#' \deqn{WoE_i = \ln\left(\frac{p_i^{(1)}}{p_i^{(0)}}\right)}{
#' WoE_i = ln(prob_pos / prob_neg)}
#'
#' where \eqn{p_i^{(1)}}{prob_pos} and \eqn{p_i^{(0)}}{prob_neg} are the
#' smoothed distributions of positive and negative classes across bins.
#'
#' \strong{Ties:} categories with equal event rates or WoE values are ordered
#' by ascending count, then by category name (byte-wise), and equal counts by
#' name, so the fitted bins do not depend on the row order of the data or on
#' the platform.
#'
#' @param feature A character vector or factor representing the categorical
#'   predictor variable. Missing values (NA) will be converted to the string
#'   "NA" and treated as a separate category.
#' @param target An integer vector containing binary outcome values (0 or 1).
#'   Must be the same length as \code{feature}. Cannot contain missing values.
#' @param min_bins Integer. Minimum number of bins to create. Must be at least
#'   2. Default is 3.
#' @param max_bins Integer. Maximum number of bins to create. Must be greater
#'   than or equal to \code{min_bins}. Default is 5.
#' @param bin_cutoff Numeric. Minimum relative frequency threshold for
#'   individual categories. Categories with frequency below this proportion
#'   will be merged with similar categories before the main optimization.
#'   Value must be between 0 and 1. Default is 0.05 (5\%).
#' @param max_n_prebins Integer. Maximum number of initial bins/groups allowed
#'   before the dynamic programming optimization. If the number of unique
#'   categories exceeds this, similar adjacent categories are pre-merged.
#'   Default is 20.
#' @param convergence_threshold Numeric. Kept for backward compatibility; the
#'   exact DP does not iterate. Must be positive. Default is 1e-6.
#' @param max_iterations Integer. Kept for backward compatibility; the exact DP
#'   does not iterate. Must be positive. Default is 1000.
#' @param bin_separator Character string used to separate category names when
#'   multiple categories are merged into a single bin. Default is "\%;\%".
#' @param alpha Numeric. Laplace smoothing parameter added to counts to avoid
#'   division by zero and stabilize WoE calculations for sparse data. Must be
#'   non-negative. Default is 0.5.
#'
#' @return A list containing the results of the optimal binning procedure:
#' \describe{
#'   \item{\code{id}}{Numeric vector of bin identifiers (1 to n_bins)}
#'   \item{\code{bin}}{Character vector of bin labels, which are combinations
#'         of original categories separated by \code{bin_separator}}
#'   \item{\code{woe}}{Numeric vector of Weight of Evidence values for each bin}
#'   \item{\code{iv}}{Numeric vector of Information Values for each bin}
#'   \item{\code{count}}{Integer vector of total observations in each bin}
#'   \item{\code{count_pos}}{Integer vector of positive outcomes in each bin}
#'   \item{\code{count_neg}}{Integer vector of negative outcomes in each bin}
#'   \item{\code{rate}}{Numeric vector of the observed event rate in each bin}
#'   \item{\code{total_iv}}{Numeric scalar. Total Information Value across all
#'         bins}
#'   \item{\code{converged}}{Logical. \code{TRUE}: the DP is exact and no
#'         iteration budget can stop it early}
#'   \item{\code{iterations}}{Integer. 1 when the DP ran, 0 when every
#'         (pre-merged) category already forms its own bin}
#' }
#'
#' @note
#' \itemize{
#'   \item Target variable must contain both 0 and 1 values.
#'   \item For a binary target the IV-optimal grouping of categories is
#'         contiguous in event-rate order (Fisher, 1958; Breiman et al., 1984,
#'         Theorem 4.5), so the DP returns the IV-optimal partition of the
#'         (pre-merged) categories for each number of bins.
#'   \item The bins are reported in WoE order; their event rates are
#'         monotone by construction.
#' }
#'
#' @examples
#' # Generate sample data
#' set.seed(123)
#' n <- 1000
#' feature <- sample(letters[1:8], n, replace = TRUE)
#' # Create a relationship where 'a' and 'b' have high probability
#' target <- rbinom(n, 1, prob = ifelse(feature %in% c("a", "b"), 0.8, 0.2))
#'
#' # Perform optimal binning
#' result <- ob_categorical_sblp(feature, target)
#' print(result[c("bin", "woe", "iv", "count")])
#'
#' # Using a higher smoothing parameter (alpha)
#' result_smooth <- ob_categorical_sblp(
#'   feature = feature,
#'   target = target,
#'   alpha = 1.0
#' )
#'
#' # Handling missing values
#' feature_with_na <- feature
#' feature_with_na[sample(length(feature_with_na), 50)] <- NA
#' result_na <- ob_categorical_sblp(feature_with_na, target)
#'
#' @template engine-na-level
#' @export
ob_categorical_sblp <- function(feature,
                                target,
                                min_bins = 3L,
                                max_bins = 5L,
                                bin_cutoff = 0.05,
                                max_n_prebins = 20L,
                                convergence_threshold = 1e-6,
                                max_iterations = 1000L,
                                bin_separator = "%;%",
                                alpha = 0.5) {
  # Input validation and conversion
  if (!is.character(feature)) {
    feature <- as.character(feature)
  }

  # Report missing feature values; this engine treats them as a level "NA".
  .ob_engine_na_warning(feature, "ob_categorical_sblp", "level")
  # Convert NA values to "NA" string to ensure they are handled as a category
  feature[is.na(feature)] <- "NA"

  # Ensure target is integer
  target <- .ob_integer_target(target)

  # Call the C++ implementation
  .Call("_OptimalBinningWoE_optimal_binning_categorical_sblp",
    target = target,
    feature = feature,
    min_bins = as.integer(min_bins),
    max_bins = as.integer(max_bins),
    bin_cutoff = bin_cutoff,
    max_n_prebins = as.integer(max_n_prebins),
    convergence_threshold = convergence_threshold,
    max_iterations = as.integer(max_iterations),
    bin_separator = bin_separator,
    alpha = alpha,
    PACKAGE = "OptimalBinningWoE"
  )
}
