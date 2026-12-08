#' Greedy IV-Loss Merging for Categorical Variables (named jedi)
#'
#' Performs supervised discretization of categorical variables by greedy
#' merging: categories ordered by Weight of Evidence are merged, one adjacent
#' pair at a time, choosing the pair whose fusion loses the least
#' Bayesian-smoothed Information Value, with monotonicity repair. Despite the
#' name (Joint Entropy-Driven Information maximization), no entropy is
#' computed and the search is not exact.
#'
#' @param feature A character vector or factor representing the categorical
#'   predictor variable. Missing values (\code{NA} and the level \code{"NA"})
#'   get a bin of their own (see "Missing values").
#' @param target An integer vector of binary outcomes (0/1) corresponding
#'   to each observation in \code{feature}. Missing values are not permitted.
#' @param min_bins Integer. Minimum number of bins to produce. Must be >= 2.
#'   The algorithm will not merge below this threshold. Defaults to 3.
#' @param max_bins Integer. Maximum number of bins to produce. Must be >=
#'   \code{min_bins}. The algorithm iteratively merges until this constraint
#'   is satisfied. Defaults to 5.
#' @param bin_cutoff Numeric. Minimum proportion of total observations required
#'   for a category to remain separate during initialization. Categories below
#'   this threshold are pre-merged into an "Others" bin. Must be in (0, 1).
#'   Defaults to 0.05.
#' @param max_n_prebins Integer. Maximum number of initial bins before the
#'   main optimization phase. Controls computational complexity for high-cardinality
#'   features. Must be >= \code{min_bins}. Defaults to 20.
#' @param bin_separator Character string used to concatenate category names
#'   when multiple categories are merged into a single bin. Defaults to "\%;\%".
#' @param convergence_threshold Numeric. Convergence tolerance based on
#'   Information Value change between iterations. Algorithm stops when
#'   \eqn{|\Delta IV| <} \code{convergence_threshold}. Must be > 0. Defaults to 1e-6.
#' @param max_iterations Integer. Maximum number of optimization iterations.
#'   Prevents infinite loops in edge cases. Must be > 0. Defaults to 1000.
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
#'     \item{\code{iterations}}{Integer count of optimization iterations performed}
#'   }
#'
#' @details
#' The JEDI algorithm merges categories greedily by Information Value loss
#' while repairing violations of a monotonic Weight of Evidence order.
#'
#' \strong{Algorithm Workflow:}
#' \enumerate{
#'   \item Input validation and preprocessing
#'   \item Initial bin creation (one category per bin)
#'   \item Rare category merging (frequencies < \code{bin_cutoff})
#'   \item WoE-based monotonic sorting
#'   \item Pre-bin limitation via minimal IV-loss merging
#'   \item Main optimization loop:
#'     \itemize{
#'       \item Monotonicity violation detection (peaks and valleys)
#'       \item Violation severity quantification
#'       \item Intelligent merge selection (minimize IV loss)
#'       \item Convergence monitoring
#'       \item Best solution tracking
#'     }
#'   \item Final constraint satisfaction (max_bins enforcement)
#'   \item Bayesian-smoothed metric computation
#' }
#'
#' \strong{Merge Criterion:}
#'
#' Each merge is chosen by its effect on the total Information Value (a
#' one-step greedy choice):
#'
#' \deqn{IV_{total} = \sum_{i=1}^{k} (p_i - n_i) \times \ln\left(\frac{p_i}{n_i}\right)}
#'
#' For each potential merge of bins \eqn{j} and \eqn{j+1}, JEDI evaluates:
#'
#' \deqn{\Delta IV_{j,j+1} = IV_{current} - IV_{merged}(j,j+1)}
#'
#' The pair with minimum \eqn{\Delta IV} (least information loss) is selected.
#'
#' \strong{Violation Detection and Repair:}
#'
#' JEDI identifies two types of monotonicity violations:
#'
#' \itemize{
#'   \item \strong{Peaks}: \eqn{WoE_i > WoE_{i-1}} and \eqn{WoE_i > WoE_{i+1}}
#'   \item \strong{Valleys}: \eqn{WoE_i < WoE_{i-1}} and \eqn{WoE_i < WoE_{i+1}}
#' }
#'
#' For each violation, severity is quantified as:
#'
#' \deqn{severity_i = \max\{|WoE_i - WoE_{i-1}|, |WoE_i - WoE_{i+1}|\}}
#'
#' The algorithm prioritizes fixing the most severe violation first, evaluating
#' both forward merge \eqn{(i, i+1)} and backward merge \eqn{(i-1, i)} to select
#' the option that minimizes information loss.
#'
#' \strong{Bayesian Smoothing:}
#'
#' To ensure numerical stability with sparse bins, JEDI applies Bayesian smoothing:
#'
#' \deqn{p'_i = \frac{n_{i,pos} + \alpha_p}{N_{pos} + \alpha_{total}}}
#' \deqn{n'_i = \frac{n_{i,neg} + \alpha_n}{N_{neg} + \alpha_{total}}}
#'
#' where prior pseudocounts are proportional to overall prevalence:
#'
#' \deqn{\alpha_p = \alpha_{total} \times \frac{N_{pos}}{N_{pos} + N_{neg}}}
#' \deqn{\alpha_n = \alpha_{total} - \alpha_p}
#'
#' with \eqn{\alpha_{total} = 0.5} as the prior strength parameter.
#'
#' \strong{Adaptive Monotonicity Threshold:}
#'
#' Rather than using a fixed threshold, JEDI computes a context-aware tolerance:
#'
#' \deqn{\bar{\Delta} = \frac{1}{k-1}\sum_{i=1}^{k-1}|WoE_{i+1} - WoE_i|}
#' \deqn{\tau = \min(\epsilon, 0.01\bar{\Delta})}
#'
#' This adaptive approach prevents over-merging when natural WoE gaps are small.
#'
#' \strong{Computational Complexity:}
#' \itemize{
#'   \item Time: \eqn{O(k^2 \cdot m)} where \eqn{k} = bins, \eqn{m} = iterations
#'   \item Space: \eqn{O(k)}; the IV loss of each candidate merge is
#'         screened from per-bin IV contributions and confirmed exactly
#' }
#'
#' \strong{Key Innovations:}
#' \itemize{
#'   \item \strong{Total-IV criterion}: each greedy merge is scored by the
#'     total IV after the merge
#'   \item \strong{Smart violation repair}: Severity-based prioritization
#'   \item \strong{Bidirectional merge evaluation}: Forward vs. backward analysis
#'   \item \strong{Best solution tracking}: Retains optimal intermediate states
#'   \item \strong{Adaptive thresholds}: Context-aware monotonicity tolerance
#' }
#'
#' \strong{Comparison with Related Methods:}
#'
#' \tabular{llll}{
#'   \strong{Method} \tab \strong{Optimization} \tab \strong{Monotonicity} \tab \strong{Speed} \cr
#'   JEDI \tab Greedy (total IV) \tab Adaptive \tab Medium \cr
#'   IVB \tab DP (Exact) \tab Enforced \tab Slow \cr
#'   GMB \tab Greedy/Local \tab Enforced \tab Fast \cr
#'   ChiMerge \tab Statistical \tab Optional \tab Fast
#' }
#'
#' \strong{Ties:} categories with equal event rates or WoE values are ordered
#' by ascending count, then by category name (byte-wise), and equal counts by
#' name, so the fitted bins do not depend on the row order of the data or on
#' the platform.
#'
#' @references
#' Cover, T. M., & Thomas, J. A. (2006). \emph{Elements of Information Theory}
#' (2nd ed.). Wiley-Interscience. \doi{10.1002/047174882X}
#'
#' Kullback, S. (1959). \emph{Information Theory and Statistics}. Wiley.
#'
#' Navas-Palencia, G. (2020). Optimal binning: mathematical programming
#' formulation. \emph{arXiv preprint} arXiv:2001.08025.
#' \doi{10.48550/arXiv.2001.08025}
#'
#' Good, I. J. (1965). \emph{The Estimation of Probabilities: An Essay on
#' Modern Bayesian Methods}. MIT Press.
#'
#' Zeng, G. (2014). A necessary condition for a good binning algorithm in
#' credit scoring. \emph{Applied Mathematical Sciences}, 8(65), 3229-3242.
#'
#' @seealso
#' \code{\link{ob_categorical_ivb}} for Information Value DP optimization,
#' \code{\link{ob_categorical_gmb}} for greedy merge binning,
#' \code{\link{ob_categorical_dp}} for general dynamic programming,
#' \code{\link{ob_categorical_cm}} for ChiMerge-based binning
#'
#' @examples
#' \donttest{
#' # Example 1: Basic JEDI optimization
#' set.seed(42)
#' n_obs <- 1500
#'
#' # Simulate employment types with risk gradient
#' employment <- c(
#'   "Permanent", "Contract", "Temporary", "SelfEmployed",
#'   "Unemployed", "Student", "Retired"
#' )
#' risk_rates <- c(0.03, 0.08, 0.15, 0.12, 0.35, 0.25, 0.10)
#'
#' cat_feature <- sample(employment, n_obs,
#'   replace = TRUE,
#'   prob = c(0.35, 0.20, 0.15, 0.12, 0.08, 0.06, 0.04)
#' )
#' bin_target <- sapply(cat_feature, function(x) {
#'   rbinom(1, 1, risk_rates[which(employment == x)])
#' })
#'
#' # Apply JEDI algorithm
#' result_jedi <- ob_categorical_jedi(
#'   cat_feature,
#'   bin_target,
#'   min_bins = 3,
#'   max_bins = 5
#' )
#'
#' # Display results
#' print(data.frame(
#'   Bin = result_jedi$bin,
#'   WoE = round(result_jedi$woe, 3),
#'   IV = round(result_jedi$iv, 4),
#'   Count = result_jedi$count,
#'   EventRate = round(result_jedi$count_pos / result_jedi$count, 3)
#' ))
#'
#' cat("\nTotal IV (jointly optimized):", round(result_jedi$total_iv, 4), "\n")
#' cat("Converged:", result_jedi$converged, "\n")
#' cat("Iterations:", result_jedi$iterations, "\n")
#'
#' # Example 2: Method comparison (JEDI vs alternatives)
#' set.seed(123)
#' n_obs_comp <- 2000
#'
#' departments <- c(
#'   "Sales", "IT", "HR", "Finance", "Operations",
#'   "Marketing", "Legal", "R&D"
#' )
#' cat_feature_comp <- sample(departments, n_obs_comp, replace = TRUE)
#' bin_target_comp <- rbinom(n_obs_comp, 1, 0.12)
#'
#' # JEDI (joint optimization)
#' result_jedi_comp <- ob_categorical_jedi(
#'   cat_feature_comp, bin_target_comp,
#'   min_bins = 3, max_bins = 4
#' )
#'
#' # IVB (exact DP)
#' result_ivb_comp <- ob_categorical_ivb(
#'   cat_feature_comp, bin_target_comp,
#'   min_bins = 3, max_bins = 4
#' )
#'
#' # GMB (greedy)
#' result_gmb_comp <- ob_categorical_gmb(
#'   cat_feature_comp, bin_target_comp,
#'   min_bins = 3, max_bins = 4
#' )
#'
#' cat("\nMethod comparison (Total IV):\n")
#' cat(
#'   "  JEDI:", round(result_jedi_comp$total_iv, 4),
#'   "- converged:", result_jedi_comp$converged, "\n"
#' )
#' cat(
#'   "  IVB:", round(result_ivb_comp$total_iv, 4),
#'   "- converged:", result_ivb_comp$converged, "\n"
#' )
#' cat(
#'   "  GMB:", round(result_gmb_comp$total_iv, 4),
#'   "- converged:", result_gmb_comp$converged, "\n"
#' )
#'
#' # Example 3: Bayesian smoothing with sparse data
#' set.seed(789)
#' n_obs_sparse <- 400
#'
#' # Small sample with rare events
#' categories <- c("A", "B", "C", "D", "E", "F", "G")
#' cat_probs <- c(0.25, 0.20, 0.18, 0.15, 0.12, 0.07, 0.03)
#'
#' cat_feature_sparse <- sample(categories, n_obs_sparse,
#'   replace = TRUE,
#'   prob = cat_probs
#' )
#' bin_target_sparse <- rbinom(n_obs_sparse, 1, 0.05) # 5% event rate
#'
#' result_jedi_sparse <- ob_categorical_jedi(
#'   cat_feature_sparse,
#'   bin_target_sparse,
#'   min_bins = 2,
#'   max_bins = 4,
#'   bin_cutoff = 0.02
#' )
#'
#' cat("\nBayesian smoothing (sparse data):\n")
#' cat("  Sample size:", n_obs_sparse, "\n")
#' cat("  Total events:", sum(bin_target_sparse), "\n")
#' cat("  Event rate:", round(mean(bin_target_sparse), 4), "\n")
#' cat("  Bins created:", length(result_jedi_sparse$bin), "\n\n")
#'
#' # Show how smoothing prevents extreme WoE values
#' for (i in seq_along(result_jedi_sparse$bin)) {
#'   cat(sprintf(
#'     "  Bin %d: events=%d/%d, WoE=%.3f (smoothed)\n",
#'     i,
#'     result_jedi_sparse$count_pos[i],
#'     result_jedi_sparse$count[i],
#'     result_jedi_sparse$woe[i]
#'   ))
#' }
#'
#' # Example 4: Violation detection and repair
#' set.seed(456)
#' n_obs_viol <- 1200
#'
#' # Create feature with non-monotonic risk pattern
#' risk_categories <- c(
#'   "VeryLow", "Low", "MediumHigh", "Medium", # Intentional non-monotonic
#'   "High", "VeryHigh"
#' )
#' actual_risks <- c(0.02, 0.05, 0.20, 0.12, 0.25, 0.40) # MediumHigh > Medium
#'
#' cat_feature_viol <- sample(risk_categories, n_obs_viol, replace = TRUE)
#' bin_target_viol <- sapply(cat_feature_viol, function(x) {
#'   rbinom(1, 1, actual_risks[which(risk_categories == x)])
#' })
#'
#' result_jedi_viol <- ob_categorical_jedi(
#'   cat_feature_viol,
#'   bin_target_viol,
#'   min_bins = 3,
#'   max_bins = 5,
#'   max_iterations = 50
#' )
#'
#' cat("\nViolation detection and repair:\n")
#' cat("  Original categories:", length(unique(cat_feature_viol)), "\n")
#' cat("  Final bins:", length(result_jedi_viol$bin), "\n")
#' cat("  Iterations to convergence:", result_jedi_viol$iterations, "\n")
#' cat("  Monotonicity achieved:", result_jedi_viol$converged, "\n\n")
#'
#' # Check final WoE monotonicity
#' woe_diffs <- diff(result_jedi_viol$woe)
#' cat(
#'   "  WoE differences between bins:",
#'   paste(round(woe_diffs, 3), collapse = ", "), "\n"
#' )
#' cat("  All positive (monotonic):", all(woe_diffs >= -1e-6), "\n")
#'
#' # Example 5: High cardinality performance
#' set.seed(321)
#' n_obs_hc <- 3000
#'
#' # Simulate product categories (high cardinality)
#' products <- paste0("Product_", sprintf("%03d", 1:50))
#'
#' cat_feature_hc <- sample(products, n_obs_hc, replace = TRUE)
#' bin_target_hc <- rbinom(n_obs_hc, 1, 0.08)
#'
#' # Measure JEDI performance
#' time_jedi_hc <- system.time({
#'   result_jedi_hc <- ob_categorical_jedi(
#'     cat_feature_hc,
#'     bin_target_hc,
#'     min_bins = 4,
#'     max_bins = 7,
#'     max_n_prebins = 20,
#'     bin_cutoff = 0.02
#'   )
#' })
#'
#' cat("\nHigh cardinality performance:\n")
#' cat("  Original categories:", length(unique(cat_feature_hc)), "\n")
#' cat("  Final bins:", length(result_jedi_hc$bin), "\n")
#' cat("  Execution time:", round(time_jedi_hc[3], 3), "seconds\n")
#' cat("  Total IV:", round(result_jedi_hc$total_iv, 4), "\n")
#' cat("  Converged:", result_jedi_hc$converged, "\n")
#'
#' # Show merged categories
#' for (i in seq_along(result_jedi_hc$bin)) {
#'   n_merged <- length(strsplit(result_jedi_hc$bin[i], "%;%")[[1]])
#'   if (n_merged > 1) {
#'     cat(sprintf("  Bin %d: %d categories merged\n", i, n_merged))
#'   }
#' }
#'
#' # Example 6: Convergence behavior
#' set.seed(555)
#' n_obs_conv <- 1000
#'
#' education_levels <- c(
#'   "Elementary", "HighSchool", "Vocational",
#'   "Bachelor", "Master", "PhD"
#' )
#'
#' cat_feature_conv <- sample(education_levels, n_obs_conv,
#'   replace = TRUE,
#'   prob = c(0.10, 0.30, 0.20, 0.25, 0.12, 0.03)
#' )
#' bin_target_conv <- rbinom(n_obs_conv, 1, 0.15)
#'
#' # Test different convergence thresholds
#' thresholds <- c(1e-3, 1e-6, 1e-9)
#'
#' for (thresh in thresholds) {
#'   result_conv <- ob_categorical_jedi(
#'     cat_feature_conv,
#'     bin_target_conv,
#'     min_bins = 2,
#'     max_bins = 4,
#'     convergence_threshold = thresh,
#'     max_iterations = 100
#'   )
#'
#'   cat(sprintf("\nThreshold %.0e:\n", thresh))
#'   cat("  Final bins:", length(result_conv$bin), "\n")
#'   cat("  Total IV:", round(result_conv$total_iv, 4), "\n")
#'   cat("  Converged:", result_conv$converged, "\n")
#'   cat("  Iterations:", result_conv$iterations, "\n")
#' }
#'
#' # Example 7: Missing value handling
#' set.seed(999)
#' cat_feature_na <- cat_feature
#' na_indices <- sample(n_obs, 75) # 5% missing
#' cat_feature_na[na_indices] <- NA
#'
#' result_jedi_na <- ob_categorical_jedi(
#'   cat_feature_na,
#'   bin_target,
#'   min_bins = 3,
#'   max_bins = 5
#' )
#'
#' # Locate NA bin
#' na_bin_idx <- grep("NA", result_jedi_na$bin)
#' if (length(na_bin_idx) > 0) {
#'   cat("\nMissing value treatment:\n")
#'   cat("  NA bin:", result_jedi_na$bin[na_bin_idx], "\n")
#'   cat("  NA count:", result_jedi_na$count[na_bin_idx], "\n")
#'   cat(
#'     "  NA event rate:",
#'     round(result_jedi_na$count_pos[na_bin_idx] /
#'       result_jedi_na$count[na_bin_idx], 3), "\n"
#'   )
#'   cat("  NA WoE:", round(result_jedi_na$woe[na_bin_idx], 3), "\n")
#'   cat("  NA IV contribution:", round(result_jedi_na$iv[na_bin_idx], 4), "\n")
#' }
#' }
#'
#' @template engine-na-cat
#' @export
ob_categorical_jedi <- function(feature, target,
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
    return(.ob_engine_na_bin(ob_categorical_jedi, environment(), "categorical"))
  }

  # Invoke C++ implementation
  .Call("_OptimalBinningWoE_optimal_binning_categorical_jedi",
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
