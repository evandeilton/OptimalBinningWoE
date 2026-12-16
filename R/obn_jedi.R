#' Greedy IV-Loss Merging for Numerical Variables (named jedi)
#'
#' Performs supervised discretization of continuous numerical variables by
#' greedy merging: pre-bins at evenly spaced ranks of the distinct values are
#' merged under rare-bin and monotonicity constraints, then the adjacent pair
#' whose fusion loses the least Information Value (IV) is merged until
#' \code{max_bins} is met. Despite the name (Joint Entropy-Driven Interval
#' discretization), no entropy is computed and the search is not exact.
#'
#' @param feature A numeric vector representing the continuous predictor variable.
#'   Missing values (\code{NA}/\code{NaN}) get a bin of their own (see
#'   "Missing values"); \code{-Inf} and \code{+Inf} fall in the first and last
#'   bin and never become a cutpoint.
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
#' @param max_n_prebins Integer. The number of initial quantiles to generate
#'   during the initialization phase. Defaults to 20.
#' @param convergence_threshold Numeric. The threshold for the change in total IV
#'   to determine convergence during the iterative optimization. Defaults to 1e-6.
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
#'     \item \code{cutpoints}: Numeric vector of upper boundaries (excluding Inf).
#'     \item \code{converged}: Logical. \code{TRUE} when the total IV changed by
#'       less than \code{convergence_threshold} between two iterations, or when
#'       the feature has at most two distinct values. It does not mean that the
#'       WoE is monotone.
#'     \item \code{iterations}: Integer count of iterations performed.
#'   }
#'
#' @details
#' The JEDI algorithm is designed to be a robust "all-rounder" for credit scoring
#' and risk modeling. Its methodology proceeds in four distinct stages:
#'
#' \enumerate{
#'   \item \strong{Initialization (Quantile Pre-binning):} The feature space is
#'   divided into up to \code{max_n_prebins} segments whose edges are equally
#'   spaced over the sorted \emph{distinct} feature values (for a continuous
#'   feature without ties these are equal-frequency segments). A feature with
#'   fewer distinct values than \code{min_bins} gets one bin per distinct value,
#'   so the result can then hold fewer than \code{min_bins} bins; no empty bin
#'   is ever created.
#'
#'   \item \strong{Stabilization (Rare Bin Merging):} Adjacent bins with frequencies
#'   below \code{bin_cutoff} are merged into the smaller of their two
#'   neighbors (the outermost bins into their only neighbor).
#'
#'   \item \strong{Monotonicity Enforcement:} Adjacent bins that violate a
#'   trend of the Weight of Evidence (WoE) are merged iteratively. Stages 3 and 4
#'   run once for an increasing and once for a decreasing trend, and one result
#'   is kept: the one that reaches its trend, else a monotone one over a
#'   non-monotone one; the larger empirical-Bayes IV (defined in stage 4)
#'   decides between equals. Merging stops
#'   at \code{min_bins}, which takes precedence over the trend, so the reported
#'   WoE can be non-monotone, for example when the feature carries little signal
#'   or its relationship with the target is not monotone. A smaller
#'   \code{min_bins} leaves more room for a monotone result.
#'
#'   \item \strong{IV Optimization:} If the number of bins exceeds \code{max_bins},
#'   the algorithm repeatedly merges the pair of adjacent bins whose fusion loses
#'   the least total Information Value (all bins renormalized after the merge).
#'   The IV that decides the merge is an empirical-Bayes IV: each bin's event
#'   rate is shrunk towards the overall rate by a beta prior worth 50
#'   pseudo-observations, so a bin isolating a handful of rows with an extreme
#'   observed rate earns little IV (minimum evidence per bin). The reported WoE
#'   and IV are not shrunk.
#' }
#'
#' The combination of IV-driven merging and stability constraints makes JEDI
#' effective for datasets with noise or non-monotonic initial distributions that
#' require smoothing.
#'
#' \strong{WoE and IV of an empty cell.} WoE and IV use the raw class shares
#' \eqn{p_i = n_{i,1}/N_1} and \eqn{q_i = n_{i,0}/N_0}, with no smoothing. A bin
#' with no events (or no non-events) has the zero share replaced by
#' \eqn{10^{-10}}, so its WoE is \eqn{\ln(10^{-10}/q_i)} (or
#' \eqn{\ln(p_i/10^{-10})}), about \eqn{-20} to \eqn{-22} (or \eqn{+20} to
#' \eqn{+22}) for shares of 5\% to 30\%. It is not clamped to \eqn{\pm 20}, the
#' limit several other engines apply. The IV contribution (of order 1 or more)
#' is an artifact of that floor, not evidence of predictive power.
#' Treat such a bin as a sign that \code{min_bins}, \code{bin_cutoff} or the
#' data need attention.
#'
#' @seealso \code{\link{ob_numerical_cm}}, \code{\link{ob_numerical_ir}}
#'
#' @examples
#' # Example: Binning a variable with a complex relationship
#' set.seed(123)
#' feature <- rnorm(1000)
#' # Target probability has a quadratic component (non-monotonic)
#' # JEDI will try to force a monotonic approximation that maximizes IV
#' target <- rbinom(1000, 1, plogis(0.5 * feature + 0.1 * feature^2))
#'
#' result <- ob_numerical_jedi(feature, target,
#'   min_bins = 3,
#'   max_bins = 6,
#'   max_n_prebins = 20
#' )
#'
#' print(result$bin)
#'
#' @template engine-na-num
#' @export
ob_numerical_jedi <- function(feature, target, min_bins = 3, max_bins = 5,
                              bin_cutoff = 0.05, max_n_prebins = 20,
                              convergence_threshold = 1e-6, max_iterations = 1000) {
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

  # Missing values get a trailing bin of their own (.ob_engine_na_bin()).
  if (.ob_engine_has_na(feature, "numerical")) {
    return(.ob_engine_na_bin(ob_numerical_jedi, environment(), "numerical"))
  }

  # .Call Interface
  .Call("_OptimalBinningWoE_optimal_binning_numerical_jedi",
    target,
    feature,
    as.integer(min_bins),
    as.integer(max_bins),
    as.numeric(bin_cutoff),
    as.integer(max_n_prebins),
    as.numeric(convergence_threshold),
    as.integer(max_iterations),
    PACKAGE = "OptimalBinningWoE"
  )
}
