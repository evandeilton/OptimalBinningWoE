#' Greedy Multiclass IV-Loss Merging for Numerical Variables (named jedi_mwoe)
#'
#' Performs supervised discretization of continuous numerical variables for
#' \strong{multiclass} target variables (e.g., 0, 1, 2) by greedy merging: it
#' extends \code{\link{ob_numerical_jedi}} to the one-vs-rest Multinomial
#' Weight of Evidence (M-WOE) of each class, merging the adjacent pair that
#' loses the least IV summed over classes. No entropy is computed and the
#' search is not exact.
#'
#' @param feature A numeric vector representing the continuous predictor variable.
#'   Rows whose value is missing (\code{NA}/\code{NaN}) are excluded from the
#'   fit, so the bin counts sum to the number of non-missing rows (see
#'   "Missing values");
#'   \code{-Inf} and \code{+Inf} are kept as extreme values of the first and
#'   last bin and never become a cutpoint.
#' @param target An integer vector of multiclass outcomes (0, 1, ..., K-1)
#'   corresponding to each observation in \code{feature}. Must have at least 2 distinct classes.
#'   A missing value in \code{target} is an error.
#' @param min_bins Integer. The minimum number of bins to produce. Must be \eqn{\ge} 2.
#'   Defaults to 3.
#' @param max_bins Integer. The maximum number of bins to produce. Must be \eqn{\ge}
#'   \code{min_bins}. Defaults to 5.
#' @param bin_cutoff Numeric. The minimum fraction of total observations required
#'   for a bin to be considered valid. Bins smaller than this threshold are merged.
#'   Defaults to 0.05.
#' @param max_n_prebins Integer. The number of initial quantiles to generate
#'   during the pre-binning phase. Defaults to 20.
#' @param convergence_threshold Numeric. The threshold for the change in total
#'   Multinomial IV to determine convergence. Defaults to 1e-6.
#' @param max_iterations Integer. Safety limit for the maximum number of iterations.
#'   Defaults to 1000.
#'
#' @return A list containing the binning results:
#'   \itemize{
#'     \item \code{id}: Integer vector of bin identifiers.
#'     \item \code{bin}: Character vector of bin labels in interval notation.
#'     \item \code{woe}: A numeric matrix where each column represents the WoE
#'           for a specific class (One-vs-Rest).
#'     \item \code{iv}: A numeric matrix where each column represents the IV contribution
#'           for a specific class.
#'     \item \code{count}: Integer vector of total observations per bin.
#'     \item \code{class_counts}: A matrix of observation counts per class per bin.
#'     \item \code{cutpoints}: Numeric vector of upper boundaries (excluding Inf).
#'     \item \code{n_classes}: The number of distinct target classes found.
#'   }
#'
#' @details
#' \strong{Multinomial Weight of Evidence (M-WOE):}
#' For a target with \eqn{K} classes, the WoE for class \eqn{k} in bin \eqn{i} is defined
#' using a "One-vs-Rest" approach:
#' \deqn{WOE_{i,k} = \ln\left(\frac{P(X \in bin_i | Y=k)}{P(X \in bin_i | Y \neq k)}\right)}
#'
#' \strong{Algorithm Workflow:}
#' \enumerate{
#'   \item \strong{Multiclass Initialization:} The algorithm starts with quantile-based bins
#'         and computes the initial event rates for all \eqn{K} classes.
#'   \item \strong{Monotonicity (binary target only):} With \eqn{K = 2} classes the
#'         WoE is made monotonic by merging violating neighbors (the two
#'         one-vs-rest curves mirror each other). With \eqn{K \ge 3} no
#'         monotonicity is imposed: the one-vs-rest WoE of a middle class of an
#'         ordinal target is typically unimodal, and forcing all \eqn{K} curves to
#'         be monotone at once would merge bins until one held most of the data.
#'   \item \strong{Greedy IV Merging:} When reducing the number of bins to \code{max_bins},
#'         the algorithm repeatedly merges the adjacent pair of bins whose fusion
#'         loses the least IV summed over all classes,
#'         \eqn{\sum_{k=0}^{K-1} (IV_{i,k} + IV_{i+1,k} - IV_{i \cup i+1,k})}.
#' }
#'
#' This method is ideal for use cases like:
#' \itemize{
#'   \item predicting loan status (Current, Late, Default)
#'   \item customer churn levels (Active, Dormant, Churned)
#'   \item ordinal survey responses.
#' }
#'
#' @seealso \code{\link{ob_numerical_jedi}} for the binary version.
#'
#' @examples
#' # Example: Multiclass target (0, 1, 2)
#' set.seed(123)
#' feature <- rnorm(1000)
#' # Class 0: low feature, Class 1: medium, Class 2: high
#' target <- cut(feature + rnorm(1000, 0, 0.5),
#'   breaks = c(-Inf, -0.5, 0.5, Inf),
#'   labels = FALSE
#' ) - 1
#'
#' result <- ob_numerical_jedi_mwoe(feature, target,
#'   min_bins = 3,
#'   max_bins = 5
#' )
#'
#' # Check WoE for Class 2 (High values)
#' print(result$woe[, 3]) # Column 3 corresponds to Class 2
#'
#' @template engine-na-drop
#' @export
ob_numerical_jedi_mwoe <- function(feature, target, min_bins = 3, max_bins = 5,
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

  # Class Check
  if (length(unique(target)) < 2) {
    stop("Target must contain at least 2 distinct classes.")
  }

  # Report missing feature values; this engine drops them.
  .ob_engine_na_warning(feature, "ob_numerical_jedi_mwoe", "drop")
  # .Call Interface
  .Call("_OptimalBinningWoE_optimal_binning_numerical_jedi_mwoe",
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
