#' Optimal Binning using Isotonic Regression (PAVA)
#'
#' Performs supervised discretization of continuous numerical variables using
#' Isotonic Regression (specifically the Pool Adjacent Violators Algorithm - PAVA).
#' This method ensures a strictly monotonic relationship between bin indices and
#' the empirical event rate, making it ideal for applications requiring shape
#' constraints like credit scoring.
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
#' @param min_bins Integer. The target minimum number of bins. Must be
#'   \eqn{\ge} 2. Defaults to 3. Enforcing monotonicity can require pooling bins
#'   together, so the result may hold fewer bins than requested; see Details.
#' @param max_bins Integer. The maximum number of bins to produce. Must be \eqn{\ge}
#'   \code{min_bins}. Defaults to 5.
#' @param bin_cutoff Numeric. The minimum fraction of total observations required
#'   for a bin to be considered valid. Bins with frequency < \code{bin_cutoff}
#'   will be merged with neighbors. Value must be in (0, 1). Defaults to 0.05.
#' @param max_n_prebins Integer. Upper limit on the number of initial quantile
#'   bins. The number used is \code{min(max_n_prebins, number of distinct values,
#'   max_bins)}, raised to \code{min_bins} if needed, so values above
#'   \code{max_bins} change nothing: with the defaults the isotonic fit sees at
#'   most 5 pre-bins, which PAVA can only pool. Raise \code{max_bins} to give it
#'   more resolution. Defaults to 20.
#' @param auto_monotonicity Logical. If \code{TRUE}, the algorithm automatically
#'   determines the optimal monotonicity direction (increasing or decreasing)
#'   based on the Pearson correlation between feature values and target.
#'   If \code{FALSE}, defaults to increasing monotonicity.
#'   Defaults to \code{TRUE}.
#' @param convergence_threshold Numeric. Must be positive; accepted for interface
#'   compatibility and not used: PAVA ends after a finite number of pooling steps.
#'   Defaults to 1e-6.
#' @param max_iterations Integer. Safety limit for iterative merging operations
#'   during pre-processing steps (e.g., rare bin merging). Defaults to 1000.
#'
#' @return A list containing the binning results:
#'   \itemize{
#'     \item \code{id}: Integer vector of bin identifiers.
#'     \item \code{bin}: Character vector of bin labels in interval notation.
#'     \item \code{woe}: Numeric vector of Weight of Evidence for each bin.
#'     \item \code{iv}: Numeric vector of Information Value contribution per bin.
#'     \item \code{count}: Integer vector of total observations per bin.
#'     \item \code{count_pos}: Integer vector of positive cases observed in the bin.
#'     \item \code{count_neg}: Integer vector of negative cases observed in the bin.
#'     \item \code{cutpoints}: Numeric vector of upper boundaries (excluding Inf).
#'     \item \code{total_iv}: The total Information Value of the binned variable.
#'     \item \code{monotone_increasing}: Logical indicating if the final WoE trend is increasing.
#'     \item \code{converged}: Logical indicating successful completion.
#'     \item \code{monotonic}: Logical. TRUE when the final WoE of the regular bins is
#'       monotone (in the reported direction when one is fixed), checked on the reported
#'       WoE and on the reference WoE \code{log((count_pos + 0.5) / (count_neg + 0.5))}.
#'       When monotonicity was requested and this is FALSE (the merges stop at
#'       \code{min_bins}), a warning is raised.
#'   }
#'
#' @details
#' This function implements a \strong{shape-constrained} binning approach using
#' \strong{Isotonic Regression}. PAVA finds the least-squares monotone fit of
#' the pre-bin event rates in a single pass; the partition itself is not
#' searched over all contiguous partitions.
#'
#' \strong{Core Algorithm (PAVA):}
#' The Pool Adjacent Violators Algorithm (Best & Chakravarti, 1990) is used to
#' transform the empirical event rates of initial bins into a sequence that is
#' either monotonically increasing or decreasing. It works by scanning the sequence
#' and merging ("pooling") any adjacent pairs that violate the desired trend until
#' a monotone sequence is reached. The weighted isotonic fit it returns is exact,
#' in \eqn{O(n)} time for \eqn{n} pre-bins.
#'
#' \strong{Process Flow:}
#' \enumerate{
#'   \item \strong{Pre-binning:} Creates initial quantile bins, at most
#'         \code{max_bins} of them (see \code{max_n_prebins}).
#'   \item \strong{Stabilization:} Merges bins below \code{bin_cutoff}.
#'   \item \strong{Trend Detection:} If \code{auto_monotonicity = TRUE}, calculates
#'         the correlation between feature midpoints and bin event rates to determine
#'         if the relationship should be increasing or decreasing.
#'   \item \strong{Shape Enforcement:} Applies PAVA to the sequence of bin event rates
#'         and \emph{merges} the bins that the algorithm pools into each block, so
#'         the surviving bins are monotonic in their own observed event rate.
#'   \item \strong{Metric Calculation:} Derives WoE and IV from the observed counts
#'         of those bins.
#' }
#'
#' \strong{Pooling merges bins:} with the bin counts as weights, the fitted rate
#' PAVA assigns to a block is exactly \eqn{\sum count\_pos / \sum count} over the
#' block's members. Merging them therefore reproduces the isotonic fit exactly
#' while \code{count}, \code{count_pos} and \code{count_neg} remain the counts
#' actually observed between the reported \code{cutpoints}. A consequence is
#' that \code{min_bins} is a \emph{target} rather than a guarantee for this
#' algorithm: when the empirical event rate violates the trend, monotonicity can
#' only be restored by pooling, and the result may hold fewer bins than
#' requested. Use a non-shape-constrained method such as
#' \code{\link{ob_numerical_mdlp}} when the bin count matters more than the
#' shape constraint.
#'
#' \strong{Advantages:}
#' \itemize{
#'   \item \strong{Exact isotonic fit:} PAVA finds the best weighted fit of the
#'         pre-bin event rates under the monotonicity constraint.
#'   \item \strong{No Hyperparameters:} Unlike ChiMerge's p-value threshold, PAVA requires
#'         no significance level tuning for the core regression step.
#'   \item \strong{Robustness:} Less sensitive to arbitrary thresholds compared to greedy merging.
#' }
#'
#' @references
#' Barlow, R. E., Bartholomew, D. J., Bremner, J. M., & Brunk, H. D. (1972).
#' \emph{Statistical inference under order restrictions}. John Wiley & Sons.
#'
#' Best, M. J., & Chakravarti, N. (1990). Active set algorithms for isotonic
#' regression; A unifying framework. \emph{Mathematical Programming}, 47(1-3), 425-439.
#'
#' @seealso \code{\link{ob_numerical_dp}} for greedy dynamic programming approaches.
#'
#' @examples
#' # Example: Forcing a monotonic WoE trend
#' set.seed(123)
#' feature <- rnorm(500)
#' # Create a slightly noisy but generally increasing relationship
#' prob <- plogis(0.5 * feature + rnorm(500, 0, 0.3))
#' target <- rbinom(500, 1, prob)
#'
#' result <- ob_numerical_ir(feature, target,
#'   min_bins = 4,
#'   max_bins = 6,
#'   auto_monotonicity = TRUE
#' )
#'
#' print(result$bin)
#' print(round(result$woe, 3))
#' print(paste("Monotonic Increasing:", result$monotone_increasing))
#'
#' @template engine-na-drop
#' @export
ob_numerical_ir <- function(feature, target, min_bins = 3, max_bins = 5,
                            bin_cutoff = 0.05, max_n_prebins = 20,
                            auto_monotonicity = TRUE, convergence_threshold = 1e-6,
                            max_iterations = 1000) {
  # Type Validation & Coercion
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
  .ob_engine_na_warning(feature, "ob_numerical_ir", "drop")
  # .Call Interface
  # Matches C++ signature:
  # (target, feature, min_bins, max_bins, bin_cutoff, max_n_prebins,
  #  auto_monotonicity, convergence_threshold, max_iterations)
  .Call("_OptimalBinningWoE_optimal_binning_numerical_ir",
    target,
    feature,
    as.integer(min_bins),
    as.integer(max_bins),
    as.numeric(bin_cutoff),
    as.integer(max_n_prebins),
    as.logical(auto_monotonicity),
    as.numeric(convergence_threshold),
    as.integer(max_iterations),
    PACKAGE = "OptimalBinningWoE"
  )
}
