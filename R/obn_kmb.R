#' Equal-Width Initialization with Greedy Merging for Numerical Variables (named kmb)
#'
#' Performs supervised discretization of continuous numerical variables from an
#' equal-width start: centroids are placed uniformly across the feature range
#' and cuts at their midpoints, which gives equal-width bins. No k-means
#' (Lloyd) iteration is run. The initial bins are then merged greedily under
#' rare-bin, monotonicity and bin-count constraints.
#'
#' @param feature A numeric vector representing the continuous predictor variable.
#'   Rows whose value is missing (\code{NA}/\code{NaN}) are excluded from the
#'   fit, so the bin counts sum to the number of non-missing rows (see
#'   "Missing values");
#'   \code{-Inf} and \code{+Inf} are kept as extreme values of the first and
#'   last bin and never become a cutpoint.
#' @param target An integer vector of binary outcomes (0/1) corresponding to
#'   each observation in \code{feature}. Must have the same length as \code{feature}.
#'   A missing value in \code{target} is an error.
#' @param min_bins Integer. The minimum number of bins to produce. Must be \eqn{\ge} 2.
#'   Defaults to 3.
#' @param max_bins Integer. The maximum number of bins to produce. Must be \eqn{\ge}
#'   \code{min_bins}. Defaults to 5.
#' @param bin_cutoff Numeric. The minimum fraction of total observations required
#'   for a bin to be considered valid. Bins smaller than this threshold are merged.
#'   Value must be in (0, 1). Defaults to 0.05.
#' @param max_n_prebins Integer. Upper limit on the number of initial
#'   centroids/bins; see Details. Defaults to 20.
#' @param enforce_monotonic Logical. If \code{TRUE}, the algorithm enforces a
#'   monotonic relationship in the Weight of Evidence (WoE) across bins.
#'   Defaults to \code{TRUE}.
#' @param convergence_threshold Numeric. Not used: every step of this
#'   algorithm stops on a bin-count or monotonicity condition. Kept for
#'   interface compatibility. Defaults to 1e-6.
#' @param max_iterations Integer. Safety limit for the maximum number of iterations.
#'   Defaults to 1000.
#'
#' @return A list containing the binning results:
#'   \itemize{
#'     \item \code{id}: Integer vector of bin identifiers.
#'     \item \code{bin}: Character vector of bin labels in interval notation.
#'     \item \code{woe}: Numeric vector of Weight of Evidence for each bin.
#'     \item \code{iv}: Numeric vector of Information Value contribution per bin.
#'     \item \code{count}: Integer vector of total observations per bin.
#'     \item \code{count_pos}: Integer vector of positive cases.
#'     \item \code{count_neg}: Integer vector of negative cases.
#'     \item \code{centroids}: Numeric vector of bin centroids (mean feature value per bin).
#'     \item \code{cutpoints}: Numeric vector of upper boundaries (excluding Inf).
#'     \item \code{total_iv}: The total Information Value of the binned variable.
#'     \item \code{converged}: Logical indicating if the algorithm converged.
#'     \item \code{monotonic}: Logical. TRUE when the final WoE of the regular bins is
#'       monotone (in the reported direction when one is fixed), checked on the reported
#'       WoE and on the reference WoE \code{log((count_pos + 0.5) / (count_neg + 0.5))}.
#'       When monotonicity was requested and this is FALSE (the merges stop at
#'       \code{min_bins}), a warning is raised.
#'   }
#'
#' @details
#' The KMB algorithm proceeds in two steps:
#'
#' \enumerate{
#'   \item \strong{Initialization (evenly spaced centroids):}
#'   Instead of using quantiles, \eqn{m} centroids are placed uniformly, where
#'   \eqn{m} is the smaller of \code{max_n_prebins} and the number of distinct
#'   values, clamped to \code{[min_bins, max_bins]},
#'   across the range \eqn{[min(x), max(x)]}. Bin boundaries are then defined as the
#'   midpoints between adjacent centroids. This can lead to more evenly distributed
#'   initial bin widths in terms of the feature's scale.
#'
#'   \item \strong{Optimization:}
#'   The initialized bins undergo standard post-processing:
#'   \itemize{
#'     \item \strong{Rare Bin Merging:} Bins below \code{bin_cutoff} are merged with
#'           their most similar neighbor (by event rate), as long as more than
#'           \code{min_bins} bins remain. An interval that holds no observation
#'           at all is always merged into its neighbor; if that leaves fewer
#'           than \code{min_bins} bins, the most populous bin is bisected at the
#'           midpoint of its value range until \code{min_bins} is reached. Only a
#'           feature with fewer distinct values than \code{min_bins} ends below
#'           it (with a warning).
#'     \item \strong{Monotonicity:} If \code{enforce_monotonic = TRUE}, adjacent bins
#'           violating the WoE trend are merged. Both directions are tried and the one
#'           that reaches a monotone WoE (else the larger total IV) is kept.
#'     \item \strong{Bin Count Adjustment:} If the number of bins exceeds \code{max_bins},
#'           the algorithm greedily merges adjacent bins with the smallest absolute
#'           difference in Information Value.
#'   }
#' }
#'
#' This method can be advantageous when the underlying distribution of the feature
#' is relatively uniform, as it avoids creating overly granular bins in dense regions
#' from the start.
#'
#' @seealso \code{\link{ob_numerical_ewb}}, \code{\link{ob_numerical_cm}}
#'
#' @examples
#' # Example: Comparing KMB with EWB on uniform data
#' set.seed(123)
#' feature <- runif(1000, 0, 100)
#' target <- rbinom(1000, 1, plogis(0.02 * feature))
#'
#' result_kmb <- ob_numerical_kmb(feature, target, max_bins = 5)
#' print(result_kmb$bin)
#' print(paste("KMB Total IV:", round(result_kmb$total_iv, 4)))
#'
#' @template engine-na-drop
#' @export
ob_numerical_kmb <- function(feature, target, min_bins = 3, max_bins = 5,
                             bin_cutoff = 0.05, max_n_prebins = 20,
                             enforce_monotonic = TRUE, convergence_threshold = 1e-6,
                             max_iterations = 1000) {
  # Type Validation
  if (!is.numeric(feature)) {
    warning("Feature converted to numeric for processing.")
    feature <- as.numeric(feature)
  }

  if (!is.integer(target)) {
    target <- .ob_integer_target(target)
  }

  # Dimension Check
  if (length(feature) != length(target)) {
    stop("Length of 'feature' and 'target' must match.")
  }

  # Report missing feature values; this engine drops them.
  .ob_engine_na_warning(feature, "ob_numerical_kmb", "drop")
  # .Call Interface
  .Call("_OptimalBinningWoE_optimal_binning_numerical_kmb",
    target,
    feature,
    as.integer(min_bins),
    as.integer(max_bins),
    as.numeric(bin_cutoff),
    as.integer(max_n_prebins),
    as.logical(enforce_monotonic),
    as.numeric(convergence_threshold),
    as.integer(max_iterations),
    PACKAGE = "OptimalBinningWoE"
  )
}
