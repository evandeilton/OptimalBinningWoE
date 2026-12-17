#' Optimal Binning for Categorical Variables using Enhanced ChiMerge Algorithm
#'
#' Performs supervised discretization of categorical variables using an enhanced
#' implementation of the ChiMerge algorithm (Kerber, 1992) with optional Chi2
#' extension (Liu & Setiono, 1995). This method optimally groups categorical
#' levels based on their relationship with a binary target variable to maximize
#' predictive power while maintaining statistical significance.
#'
#' @param feature A character vector or factor representing the categorical
#'   predictor variable. Missing values (\code{NA} and the level \code{"NA"})
#'   get a bin of their own (see "Missing values").
#' @param target An integer vector of binary outcomes (0/1) corresponding to
#'   each observation in \code{feature}.
#' @param min_bins Integer. Minimum number of bins to produce. Must be >= 2.
#'   Defaults to 3.
#' @param max_bins Integer. Maximum number of bins to produce. Must be >=
#'   \code{min_bins}. Defaults to 5.
#' @param bin_cutoff Numeric. Threshold for treating categories as rare.
#'   Categories with frequency < \code{bin_cutoff} will be merged with their
#'   most similar neighbors. Value must be in (0, 1). Defaults to 0.05.
#' @param max_n_prebins Integer. Maximum number of initial pre-bins before
#'   merging. Controls computational complexity. Must be >= 2. Defaults to 20.
#' @param bin_separator String. Separator used when combining multiple
#'   categories into a single bin label. Defaults to "\%;\%". A warning is
#'   issued when a category name contains it, since such labels cannot be split
#'   back into categories.
#' @param convergence_threshold Numeric. Must be > 0. Kept for compatibility;
#'   it does not stop the merging: ChiMerge stops only when every adjacent pair
#'   differs significantly at \code{chi_merge_threshold} or \code{min_bins} is
#'   reached. Defaults to 1e-6.
#' @param max_iterations Integer. Maximum iterations for the merging algorithm.
#'   Prevents infinite loops. Must be > 0. Defaults to 1000.
#' @param chi_merge_threshold Numeric. Significance level \eqn{\alpha} of the
#'   chi-square test used as the ChiMerge stopping rule: adjacent bins keep
#'   being merged while their chi-square statistic (1 degree of freedom, Yates'
#'   continuity correction) is below the critical value
#'   \eqn{\chi^2_{1,1-\alpha}} (3.841 for \eqn{\alpha = 0.05}), i.e. while
#'   they do not differ significantly. Lower values merge more and create fewer
#'   bins. Value must be in (0, 1). Defaults to 0.05.
#' @param use_chi2_algorithm Logical. If TRUE, uses the Chi2 variant, which
#'   makes one ChiMerge pass at significance level 0.5 and ignores
#'   \code{chi_merge_threshold}, \code{bin_cutoff} and \code{max_n_prebins}
#'   (see Details). Defaults to FALSE.
#'
#' @return A list containing binning results with the following components:
#'   \itemize{
#'     \item \code{id}: Integer vector of bin identifiers (1:n_bins)
#'     \item \code{bin}: Character vector of bin labels (merged category names)
#'     \item \code{woe}: Numeric vector of Weight of Evidence for each bin
#'     \item \code{iv}: Numeric vector of Information Value contribution per bin
#'     \item \code{count}: Integer vector of total observations per bin
#'     \item \code{count_pos}: Integer vector of positive cases per bin
#'     \item \code{count_neg}: Integer vector of negative cases per bin
#'     \item \code{converged}: Logical indicating if algorithm converged
#'     \item \code{iterations}: Integer count of algorithm iterations performed
#'     \item \code{algorithm}: Character string identifying algorithm used
#'     \item \code{warnings}: Character vector of any warnings encountered
#'     \item \code{metadata}: List with additional diagnostic information:
#'       \itemize{
#'         \item \code{total_iv}: Total Information Value of the binned variable
#'         \item \code{n_bins}: Final number of bins produced
#'         \item \code{unique_categories}: Number of unique input categories
#'         \item \code{total_obs}: Total number of observations processed
#'         \item \code{execution_time_ms}: Processing time in milliseconds
#'         \item \code{monotonic}: Direction of the WoE over the bins, always "increasing"
#'       }
#'   }
#'
#' @details
#' The algorithm implements two main approaches:
#'
#' 1. Standard ChiMerge: Iteratively merges adjacent bins with lowest
#'    chi-square statistics until all remaining pairs are statistically
#'    distinguishable at the specified significance level.
#'
#' 2. Chi2 variant (when \code{use_chi2_algorithm = TRUE}): Defines a schedule
#'    of decreasing significance levels (0.5 → 0.001). Each pass first merges
#'    down to \code{max_bins}, which ends the schedule, so only the pass at
#'    level 0.5 runs. The rare-category merging and the
#'    \code{max_n_prebins} limit of the standard path are skipped.
#'
#' Key features include:
#' \itemize{
#'   \item Rare category handling through pre-merging
#'   \item Bins returned in ascending order of their Weight of Evidence
#'   \item Numerical stability with underflow protection
#'   \item Efficient chi-square caching for performance
#'   \item Comprehensive input validation and error handling
#' }
#'
#' Information Value interpretation:
#' \itemize{
#'   \item < 0.02: Predictive power not useful
#'   \item 0.02-0.1: Weak predictive power
#'   \item 0.1-0.3: Medium predictive power
#'   \item 0.3-0.5: Strong predictive power
#'   \item > 0.5: Suspiciously high (potential overfitting)
#' }
#'
#' \strong{Ties:} categories with equal event rates or WoE values are ordered
#' by ascending count, then by category name (byte-wise), and equal counts by
#' name, so the fitted bins do not depend on the row order of the data or on
#' the platform.
#'
#' @references
#' Kerber, R. (1992). ChiMerge: Discretization of numeric attributes. In
#' \emph{Proceedings of the Tenth National Conference on Artificial Intelligence}
#' (pp. 123-128).
#'
#' Liu, H., & Setiono, R. (1995). Chi2: Feature selection and discretization
#' of numeric attributes. In \emph{Proceedings of the Seventh IEEE International
#' Conference on Tools with Artificial Intelligence} (pp. 388-391).
#' \doi{10.1109/TAI.1995.479783}
#'
#' @author Developed as part of the OptimalBinningWoE package
#'
#' @examples
#' # Example 1: Basic usage with synthetic data
#' set.seed(123)
#' n <- 1000
#' categories <- c("A", "B", "C", "D", "E", "F", "G", "H")
#' feature <- sample(categories, n, replace = TRUE, prob = c(
#'   0.2, 0.15, 0.15,
#'   0.1, 0.1, 0.1,
#'   0.1, 0.1
#' ))
#' # Create target with some association to categories
#' probs <- c(0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85) # increasing probability
#' target <- sapply(seq_along(feature), function(i) {
#'   cat_idx <- which(categories == feature[i])
#'   rbinom(1, 1, probs[cat_idx])
#' })
#'
#' result <- ob_categorical_cm(feature, target)
#' print(result[c("bin", "woe", "iv", "count")])
#'
#' # View metadata
#' print(paste("Total IV:", round(result$metadata$total_iv, 3)))
#' print(paste("Algorithm converged:", result$converged))
#'
#' # Example 2: Using the Chi2 variant (one pass at level 0.5)
#' result_chi2 <- ob_categorical_cm(feature, target,
#'   use_chi2_algorithm = TRUE,
#'   max_bins = 6
#' )
#'
#' # Compare number of bins
#' cat("Standard ChiMerge bins:", result$metadata$n_bins, "\n")
#' cat("Chi2 variant bins:", result_chi2$metadata$n_bins, "\n")
#'
#' @template engine-na-cat
#' @export
ob_categorical_cm <- function(feature, target, min_bins = 3, max_bins = 5,
                              bin_cutoff = 0.05, max_n_prebins = 20,
                              bin_separator = "%;%", convergence_threshold = 1e-6,
                              max_iterations = 1000, chi_merge_threshold = 0.05,
                              use_chi2_algorithm = FALSE) {
  # Input validation and preprocessing
  if (!is.character(feature) && !is.factor(feature)) {
    feature <- as.character(feature)
  } else if (is.factor(feature)) {
    feature <- as.character(feature)
  }

  # Convert target to integer and validate
  target <- .ob_integer_target(target)

  # Missing values get a trailing bin of their own (.ob_engine_na_bin()).
  if (.ob_engine_has_na(feature, "categorical")) {
    return(.ob_engine_na_bin(ob_categorical_cm, environment(), "categorical",
      min_categories = 2L
    ))
  }

  # Call the C++ implementation
  .Call("_OptimalBinningWoE_optimal_binning_categorical_cm",
    target,
    feature,
    as.integer(min_bins),
    as.integer(max_bins),
    bin_cutoff,
    as.integer(max_n_prebins),
    bin_separator,
    convergence_threshold,
    as.integer(max_iterations),
    chi_merge_threshold,
    use_chi2_algorithm,
    PACKAGE = "OptimalBinningWoE"
  )
}
