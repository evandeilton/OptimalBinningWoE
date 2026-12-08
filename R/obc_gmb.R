#' Optimal Binning for Categorical Variables using Greedy Merge Algorithm
#'
#' Performs supervised discretization of categorical variables using a greedy
#' bottom-up merging strategy that iteratively combines bins to maximize total
#' Information Value (IV). This approach uses Bayesian smoothing for numerical
#' stability and employs adaptive monotonicity constraints, providing a fast
#' approximation to optimal binning suitable for high-cardinality features.
#'
#' @param feature A character vector or factor representing the categorical
#'   predictor variable. Missing values (\code{NA} and the level \code{"NA"})
#'   get a bin of their own (see "Missing values").
#' @param target An integer vector of binary outcomes (0/1) corresponding
#'   to each observation in \code{feature}. Missing values are not permitted.
#' @param min_bins Integer. Minimum number of bins to produce. Must be >= 2.
#'   Merging stops when this threshold is reached. Defaults to 3.
#' @param max_bins Integer. Maximum number of bins to produce. Must be >=
#'   \code{min_bins}. The algorithm terminates when bins are reduced to this
#'   number. Defaults to 5.
#' @param bin_cutoff Numeric. Minimum proportion of total observations required
#'   for a category to remain separate during initialization. Categories below
#'   this threshold are pre-merged. Must be in (0, 1). Defaults to 0.05.
#' @param max_n_prebins Integer. Maximum number of initial bins before the
#'   greedy merging phase. Controls computational complexity. Must be >=
#'   \code{min_bins}. Defaults to 20.
#' @param bin_separator Character string used to concatenate category names
#'   when multiple categories are merged into a single bin. Defaults to "\%;\%".
#'   A warning is issued when a category name contains it, since such labels
#'   cannot be split back into categories.
#' @param convergence_threshold Numeric. Convergence tolerance for IV change
#'   between iterations. Algorithm stops when \eqn{|\Delta IV| <}
#'   \code{convergence_threshold}. Must be > 0. Defaults to 1e-6.
#' @param max_iterations Integer. Maximum number of merge operations allowed.
#'   Prevents excessive computation. Must be > 0. Defaults to 1000.
#'
#' @return A list containing the binning results with the following components:
#'   \describe{
#'     \item{\code{id}}{Integer vector of bin identifiers (1-indexed)}
#'     \item{\code{bin}}{Character vector of bin labels (merged category names)}
#'     \item{\code{woe}}{Numeric vector of Weight of Evidence values per bin}
#'     \item{\code{iv}}{Numeric vector of Information Value contribution per bin}
#'     \item{\code{count}}{Integer vector of total observations per bin}
#'     \item{\code{count_pos}}{Integer vector of positive cases (target=1) per bin}
#'     \item{\code{count_neg}}{Integer vector of negative cases (target=0) per bin}
#'     \item{\code{total_iv}}{Numeric total Information Value of the binning solution}
#'     \item{\code{converged}}{Logical indicating algorithm convergence}
#'     \item{\code{iterations}}{Integer count of merge operations performed}
#'   }
#'
#' @details
#' The Greedy Merge Binning (GMB) algorithm employs a bottom-up approach where
#' bins are iteratively merged based on maximum IV improvement. Unlike exact
#' optimization methods (e.g., dynamic programming), GMB provides approximate
#' solutions with significantly reduced computational cost.
#'
#' \strong{Algorithm Workflow:}
#' \enumerate{
#'   \item Input validation and preprocessing
#'   \item Initial bin creation (one category per bin)
#'   \item Rare category merging (frequencies < \code{bin_cutoff}); if this would
#'     leave fewer than \code{min_bins} bins, rare neighbors are pooled only
#'     until each pool reaches \code{bin_cutoff}
#'   \item Pre-bin limitation (if bins > \code{max_n_prebins})
#'   \item Greedy merging phase:
#'     \itemize{
#'       \item Evaluate IV for all possible adjacent bin merges
#'       \item Select merge that maximizes total IV
#'       \item Apply tie-breaking rules for similar merges
#'       \item Check convergence criteria
#'     }
#'   \item Adaptive monotonicity enforcement
#'   \item Final metric computation
#' }
#'
#' \strong{Bayesian Smoothing:}
#'
#' To prevent numerical instability with sparse bins, WoE is calculated using
#' Bayesian smoothing:
#'
#' \deqn{WoE_i = \ln\left(\frac{p_i + \alpha_p}{n_i + \alpha_n}\right)}
#'
#' where \eqn{\alpha_p} and \eqn{\alpha_n} are prior pseudocounts proportional
#' to the overall event rate. This regularization ensures stable WoE estimates
#' even for bins with zero events.
#'
#' \strong{Greedy Selection Criterion:}
#'
#' At each iteration, the algorithm evaluates the IV gain for merging adjacent
#' bins \eqn{i} and \eqn{j}:
#'
#' \deqn{\Delta IV_{i,j} = IV_{merged}(i,j) - (IV_i + IV_j)}
#'
#' The pair with maximum \eqn{\Delta IV} is merged. Early stopping occurs if
#' \eqn{\Delta IV > 0.05 \cdot IV_{current}} (5\% improvement threshold).
#'
#' \strong{Tie Handling:}
#'
#' When multiple merges yield similar IV gains (within 10× convergence threshold),
#' the algorithm prefers merges that produce more balanced bins, breaking ties
#' based on size difference:
#'
#' \deqn{balance\_score = |count_i - count_j|}
#'
#' \strong{Computational Complexity:}
#' \itemize{
#'   \item Time: \eqn{O(k^2 \cdot m)} where \eqn{k} = bins, \eqn{m} = iterations
#'   \item Space: \eqn{O(k^2)} for IV cache (optional)
#'   \item Typical runtime: 10-100× faster than exact methods for \eqn{k > 20}
#' }
#'
#' \strong{Advantages:}
#' \itemize{
#'   \item Fast execution for high-cardinality features
#'   \item Incremental IV caching for efficiency
#'   \item Bayesian smoothing prevents overfitting
#'   \item Adaptive monotonicity with gradient relaxation
#'   \item Handles imbalanced datasets robustly
#' }
#'
#' \strong{Limitations:}
#' \itemize{
#'   \item Approximate solution (not guaranteed global optimum)
#'   \item Greedy nature may miss better non-adjacent merges
#' }
#'
#' \strong{Ties:} categories with equal event rates or WoE values are ordered
#' by ascending count, then by category name (byte-wise), and equal counts by
#' name, so the fitted bins do not depend on the row order of the data or on
#' the platform.
#'
#' @references
#' Navas-Palencia, G. (2020). Optimal binning: mathematical programming
#' formulation. \emph{arXiv preprint} arXiv:2001.08025.
#' \doi{10.48550/arXiv.2001.08025}
#'
#' Good, I. J. (1965). The Estimation of Probabilities: An Essay on Modern
#' Bayesian Methods. MIT Press.
#'
#' Zeng, G. (2014). A necessary condition for a good binning algorithm in
#' credit scoring. \emph{Applied Mathematical Sciences}, 8(65), 3229-3242.
#'
#' Mironchyk, P., & Tchistiakov, V. (2017). Monotone optimal binning algorithm
#' for credit risk modeling. Working paper.
#' \doi{10.13140/RG.2.2.31885.44003}
#'
#' @seealso
#' \code{\link{ob_categorical_dp}} for exact optimization via dynamic programming,
#' \code{\link{ob_categorical_cm}} for ChiMerge-based binning,
#' \code{\link{ob_categorical_fetb}} for Fisher's Exact Test binning
#'
#' @examples
#' \donttest{
#' # Example 1: Basic greedy merge binning
#' set.seed(123)
#' n_obs <- 1500
#'
#' # Simulate customer types with varying risk
#' customer_types <- c(
#'   "Premium", "Gold", "Silver", "Bronze",
#'   "Basic", "Trial"
#' )
#' risk_probs <- c(0.02, 0.05, 0.10, 0.15, 0.22, 0.35)
#'
#' cat_feature <- sample(customer_types, n_obs,
#'   replace = TRUE,
#'   prob = c(0.10, 0.15, 0.25, 0.25, 0.15, 0.10)
#' )
#' bin_target <- sapply(cat_feature, function(x) {
#'   rbinom(1, 1, risk_probs[which(customer_types == x)])
#' })
#'
#' # Apply greedy merge binning
#' result_gmb <- ob_categorical_gmb(
#'   cat_feature,
#'   bin_target,
#'   min_bins = 3,
#'   max_bins = 4
#' )
#'
#' # Display results
#' print(data.frame(
#'   Bin = result_gmb$bin,
#'   WoE = round(result_gmb$woe, 3),
#'   IV = round(result_gmb$iv, 4),
#'   Count = result_gmb$count,
#'   EventRate = round(result_gmb$count_pos / result_gmb$count, 3)
#' ))
#'
#' cat("\nTotal IV:", round(result_gmb$total_iv, 4), "\n")
#' cat("Converged:", result_gmb$converged, "\n")
#' cat("Iterations:", result_gmb$iterations, "\n")
#'
#' # Example 2: Comparing speed with exact methods
#' set.seed(456)
#' n_obs <- 3000
#'
#' # High cardinality feature
#' regions <- paste0("Region_", sprintf("%02d", 1:25))
#' cat_feature_hc <- sample(regions, n_obs, replace = TRUE)
#' bin_target_hc <- rbinom(n_obs, 1, 0.12)
#'
#' # Greedy approach (fast)
#' time_gmb <- system.time({
#'   result_gmb_hc <- ob_categorical_gmb(
#'     cat_feature_hc,
#'     bin_target_hc,
#'     min_bins = 3,
#'     max_bins = 6,
#'     max_n_prebins = 20
#'   )
#' })
#'
#' # Dynamic programming (exact but slower)
#' time_dp <- system.time({
#'   result_dp_hc <- ob_categorical_dp(
#'     cat_feature_hc,
#'     bin_target_hc,
#'     min_bins = 3,
#'     max_bins = 6,
#'     max_n_prebins = 20
#'   )
#' })
#'
#' cat("\nPerformance comparison (high cardinality):\n")
#' cat("  GMB time:", round(time_gmb[3], 3), "seconds\n")
#' cat("  DP time:", round(time_dp[3], 3), "seconds\n")
#' cat("  Speedup:", round(time_dp[3] / time_gmb[3], 1), "x\n")
#' cat("\n  GMB IV:", round(result_gmb_hc$total_iv, 4), "\n")
#' cat("  DP IV:", round(result_dp_hc$total_iv, 4), "\n")
#'
#' # Example 3: Convergence behavior
#' set.seed(789)
#' n_obs_conv <- 1000
#'
#' # Feature with natural groupings
#' education <- c("PhD", "Master", "Bachelor", "HighSchool", "NoHighSchool")
#' cat_feature_conv <- sample(education, n_obs_conv,
#'   replace = TRUE,
#'   prob = c(0.05, 0.15, 0.35, 0.30, 0.15)
#' )
#' bin_target_conv <- sapply(cat_feature_conv, function(x) {
#'   probs <- c(0.02, 0.05, 0.08, 0.15, 0.25)
#'   rbinom(1, 1, probs[which(education == x)])
#' })
#'
#' # Test different convergence thresholds
#' thresholds <- c(1e-3, 1e-6, 1e-9)
#'
#' for (thresh in thresholds) {
#'   result_conv <- ob_categorical_gmb(
#'     cat_feature_conv,
#'     bin_target_conv,
#'     min_bins = 2,
#'     max_bins = 4,
#'     convergence_threshold = thresh
#'   )
#'
#'   cat(sprintf(
#'     "\nThreshold %.0e: %d iterations, converged=%s\n",
#'     thresh, result_conv$iterations, result_conv$converged
#'   ))
#' }
#'
#' # Example 4: Handling rare categories
#' set.seed(321)
#' n_obs_rare <- 2000
#'
#' # Simulate with many rare categories
#' products <- c(paste0("Common_", 1:5), paste0("Rare_", 1:15))
#' product_probs <- c(rep(0.15, 5), rep(0.01, 15))
#'
#' cat_feature_rare <- sample(products, n_obs_rare,
#'   replace = TRUE,
#'   prob = product_probs
#' )
#' bin_target_rare <- rbinom(n_obs_rare, 1, 0.10)
#'
#' result_gmb_rare <- ob_categorical_gmb(
#'   cat_feature_rare,
#'   bin_target_rare,
#'   min_bins = 3,
#'   max_bins = 5,
#'   bin_cutoff = 0.03 # Aggressive rare category merging
#' )
#'
#' cat("\nRare category handling:\n")
#' cat("  Original categories:", length(unique(cat_feature_rare)), "\n")
#' cat("  Final bins:", length(result_gmb_rare$bin), "\n")
#'
#' # Count merged rare categories
#' for (i in seq_along(result_gmb_rare$bin)) {
#'   n_merged <- length(strsplit(result_gmb_rare$bin[i], "%;%")[[1]])
#'   if (n_merged > 1) {
#'     cat(sprintf("  Bin %d: %d categories merged\n", i, n_merged))
#'   }
#' }
#'
#' # Example 5: Imbalanced dataset robustness
#' set.seed(555)
#' n_obs_imb <- 1200
#'
#' # Highly imbalanced target (2% event rate)
#' cat_feature_imb <- sample(c("A", "B", "C", "D", "E"),
#'   n_obs_imb,
#'   replace = TRUE
#' )
#' bin_target_imb <- rbinom(n_obs_imb, 1, 0.02)
#'
#' result_gmb_imb <- ob_categorical_gmb(
#'   cat_feature_imb,
#'   bin_target_imb,
#'   min_bins = 2,
#'   max_bins = 3
#' )
#'
#' cat("\nImbalanced dataset:\n")
#' cat("  Event rate:", round(mean(bin_target_imb), 4), "\n")
#' cat("  Total events:", sum(bin_target_imb), "\n")
#' cat("  Bins created:", length(result_gmb_imb$bin), "\n")
#' cat("  WoE range:", sprintf(
#'   "[%.2f, %.2f]\n",
#'   min(result_gmb_imb$woe),
#'   max(result_gmb_imb$woe)
#' ))
#' }
#'
#' @template engine-na-cat
#' @export
ob_categorical_gmb <- function(feature, target,
                               min_bins = 3,
                               max_bins = 5,
                               bin_cutoff = 0.05,
                               max_n_prebins = 20,
                               bin_separator = "%;%",
                               convergence_threshold = 1e-6,
                               max_iterations = 1000) {
  # Input preprocessing
  if (!is.character(feature)) {
    feature <- as.character(feature)
  }
  target <- .ob_integer_target(target)

  # Missing values get a trailing bin of their own (.ob_engine_na_bin()).
  if (.ob_engine_has_na(feature, "categorical")) {
    return(.ob_engine_na_bin(ob_categorical_gmb, environment(), "categorical"))
  }

  # Invoke C++ implementation
  .Call("_OptimalBinningWoE_optimal_binning_categorical_gmb",
    target = target,
    feature = feature,
    min_bins = as.integer(min_bins),
    max_bins = as.integer(max_bins),
    bin_cutoff = bin_cutoff,
    max_n_prebins = as.integer(max_n_prebins),
    bin_separator = bin_separator,
    convergence_threshold = convergence_threshold,
    max_iterations = as.integer(max_iterations),
    PACKAGE = "OptimalBinningWoE"
  )
}
