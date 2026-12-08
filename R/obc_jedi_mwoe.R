#' Greedy Multiclass Merging for Categorical Variables (named jedi_mwoe)
#'
#' Performs supervised discretization of categorical variables for multinomial
#' classification problems by greedy merging that alternates between the pair
#' with the smallest Jensen-Shannon divergence and the adjacent pair whose
#' fusion loses the least one-vs-rest Information Value summed over classes.
#' Despite the name (Joint Entropy-Driven Information maximization), no joint
#' entropy objective is optimized and the search is not exact.
#'
#' @param feature A character vector or factor representing the categorical
#'   predictor variable to be binned. Missing values are automatically
#'   converted to the special category \code{"NA"}.
#' @param target An integer vector representing the multinomial outcome variable
#'   with consecutive integer classes starting from 0 (e.g., 0, 1, 2, ...).
#'   Missing values are not permitted. Must contain at least 2 distinct classes.
#' @param min_bins Integer. Minimum number of bins to produce. Must be >= 1.
#'   The algorithm will not merge below this threshold. Defaults to 3.
#' @param max_bins Integer. Maximum number of bins to produce. Must be >=
#'   \code{min_bins}. The algorithm iteratively merges until this constraint
#'   is satisfied. Defaults to 5.
#' @param bin_cutoff Numeric. Minimum proportion of total observations required
#'   for a category to remain separate during initialization. Categories below
#'   this threshold are pre-merged. Must be in (0, 1). Defaults to 0.05.
#' @param max_n_prebins Integer. Maximum number of initial bins before the
#'   main optimization phase. Controls computational complexity for high-cardinality
#'   features. Must be >= \code{min_bins}. Defaults to 20.
#' @param bin_separator Character string used to concatenate category names
#'   when multiple categories are merged into a single bin. Defaults to "\%;\%".
#' @param convergence_threshold Numeric. Convergence tolerance based on
#'   Information Value change between iterations. Algorithm stops when
#'   \eqn{\max_c |\Delta IV_c| <} \code{convergence_threshold} across all classes.
#'   Must be > 0. Defaults to 1e-6.
#' @param max_iterations Integer. Maximum number of optimization iterations.
#'   Prevents infinite loops in edge cases. Must be > 0. Defaults to 1000.
#'
#' @return A list containing the multinomial binning results with the following components:
#'   \describe{
#'     \item{\code{id}}{Integer vector of bin identifiers (1-indexed)}
#'     \item{\code{bin}}{Character vector of bin labels (merged category names)}
#'     \item{\code{woe}}{Numeric matrix of Multinomial Weight of Evidence values
#'       with dimensions (bins × classes)}
#'     \item{\code{iv}}{Numeric matrix of Information Value contributions with
#'       dimensions (bins × classes)}
#'     \item{\code{count}}{Integer vector of total observations per bin}
#'     \item{\code{class_counts}}{Integer matrix of observations per class per bin
#'       with dimensions (bins × classes)}
#'     \item{\code{class_rates}}{Numeric matrix of class proportions per bin
#'       with dimensions (bins × classes)}
#'     \item{\code{converged}}{Logical indicating algorithm convergence}
#'     \item{\code{iterations}}{Integer count of optimization iterations performed}
#'     \item{\code{n_classes}}{Integer number of target classes}
#'     \item{\code{total_iv}}{Numeric vector of total Information Value per class}
#'   }
#'
#' @details
#' The JEDI-MWoE algorithm extends greedy binning to multinomial targets by
#' computing class-specific (one-vs-rest) Weight of Evidence and Information
#' Value and summing the per-class IV losses when it scores a merge.
#'
#' \strong{Algorithm Workflow:}
#' \enumerate{
#'   \item Input validation and preprocessing (multinomial target verification)
#'   \item Initial bin creation (one category per bin)
#'   \item Rare category merging (frequencies < \code{bin_cutoff})
#'   \item Pre-bin limitation via statistical similarity merging
#'   \item Main optimization loop with alternating strategies:
#'     \itemize{
#'       \item Jensen-Shannon divergence minimization for similar bin detection
#'       \item Adjacent bin merging with minimal information loss
#'       \item Class-wise monotonicity violation detection and repair
#'       \item Convergence monitoring across all classes
#'     }
#'   \item Final constraint satisfaction (max_bins enforcement)
#'   \item Laplace-smoothed metric computation
#' }
#'
#' \strong{Multinomial Weight of Evidence (M-WoE):}
#'
#' For a bin \eqn{B} and class \eqn{c}, the Multinomial Weight of Evidence is:
#'
#' \deqn{M\text{-}WoE_{B,c} = \ln\left(\frac{P(c|B) + \alpha}{P(\neg c|B) + \alpha}\right)}
#'
#' where:
#' \itemize{
#'   \item \eqn{P(c|B) = \frac{n_{B,c}}{n_B}} is the class probability in bin \eqn{B}
#'   \item \eqn{P(\neg c|B) = \frac{\sum_{k \neq c} n_{B,k}}{\sum_{k \neq c} n_k}}
#'     is the combined probability of all other classes in bin \eqn{B}
#'   \item \eqn{\alpha = 0.5} is the Laplace smoothing parameter
#' }
#'
#' \strong{Information Value Extension:}
#'
#' The Information Value for class \eqn{c} in bin \eqn{B} is:
#'
#' \deqn{IV_{B,c} = \left(P(c|B) - P(\neg c|B)\right) \times M\text{-}WoE_{B,c}}
#'
#' Total IV for class \eqn{c} across all bins:
#'
#' \deqn{IV_c = \sum_{B} |IV_{B,c}|}
#'
#' \strong{Statistical Similarity Measure:}
#'
#' JEDI-MWoE uses Jensen-Shannon divergence to identify similar bins for merging:
#'
#' \deqn{JS(P_B, P_{B'}) = \frac{1}{2} \sum_{c=0}^{C-1} \left[
#'   P(c|B) \ln\frac{P(c|B)}{M(c)} + P(c|B') \ln\frac{P(c|B')}{M(c)}
#' \right]}
#'
#' where \eqn{M(c) = \frac{1}{2}[P(c|B) + P(c|B')]} is the average distribution.
#'
#' \strong{Class-wise Monotonicity Enforcement:}
#'
#' For each class \eqn{c}, the algorithm enforces WoE monotonicity by detecting
#' violations (peaks and valleys) and repairing them through strategic bin merges:
#'
#' \itemize{
#'   \item \strong{Peak}: \eqn{M\text{-}WoE_{i-1,c} < M\text{-}WoE_{i,c} > M\text{-}WoE_{i+1,c}}
#'   \item \strong{Valley}: \eqn{M\text{-}WoE_{i-1,c} > M\text{-}WoE_{i,c} < M\text{-}WoE_{i+1,c}}
#' }
#'
#' Violation severity is measured as:
#'
#' \deqn{severity_{i,c} = \max\{|M\text{-}WoE_{i,c} - M\text{-}WoE_{i-1,c}|,
#'                              |M\text{-}WoE_{i,c} - M\text{-}WoE_{i+1,c}|\}}
#'
#' \strong{Alternating Optimization Strategies:}
#'
#' The algorithm alternates between two merging strategies to balance global
#' similarity and local information preservation:
#'
#' \enumerate{
#'   \item \strong{Divergence-based}: Merge bins with minimum JS divergence
#'   \item \strong{IV-preserving}: Merge adjacent bins with minimum information loss
#' }
#'
#' \strong{Laplace Smoothing:}
#'
#' To ensure numerical stability and prevent undefined logarithms, all probability
#' estimates are smoothed with a Laplace prior:
#'
#' \deqn{P_{smooth}(c|B) = \frac{n_{B,c} + \alpha}{n_B + \alpha \cdot C}}
#'
#' where \eqn{C} is the number of classes and \eqn{\alpha = 0.5}.
#'
#' \strong{Computational Complexity:}
#' \itemize{
#'   \item Time: \eqn{O(k^2 \cdot C \cdot m)} where \eqn{k} = bins, \eqn{C} = classes, \eqn{m} = iterations
#'   \item Space: \eqn{O(k \cdot C)}; during pre-binning each bin keeps its
#'         most similar partner, so a merge rescans only the affected bins
#' }
#'
#' \strong{Key Innovations:}
#' \itemize{
#'   \item \strong{Multinomial extension}: Generalizes WoE/IV to multi-class problems
#'   \item \strong{Summed criterion}: per-class IV losses are summed in each greedy merge
#'   \item \strong{Alternating strategies}: Balances global similarity and local preservation
#'   \item \strong{Class-wise monotonicity}: Enforces meaningful ordering for each class
#'   \item \strong{Statistical similarity}: Uses Jensen-Shannon divergence for merging
#' }
#'
#' \strong{Comparison with Binary Methods:}
#'
#' \tabular{llll}{
#'   \strong{Aspect} \tab \strong{Binary} \tab \strong{Multinomial} \tab \strong{Extension} \cr
#'   Target Classes \tab 2 \tab C >= 2 \tab One-vs-rest \cr
#'   WoE Definition \tab \eqn{\ln(p/n)} \tab \eqn{\ln(P(c)/P(\neg c))} \tab Class-specific \cr
#'   IV Aggregation \tab Sum \tab Per-class \tab Vector-valued \cr
#'   Similarity \tab Chi-square \tab Jensen-Shannon \tab Distribution-based \cr
#'   Monotonicity \tab Global \tab Per-class \tab Multi-constraint
#' }
#'
#' \strong{Ties:} categories with equal event rates or WoE values are ordered
#' by ascending count, then by category name (byte-wise), and equal counts by
#' name, so the fitted bins do not depend on the row order of the data or on
#' the platform.
#'
#' @references
#' Siddiqi, N. (2006). \emph{Credit Risk Scorecards: Developing and Implementing
#' Intelligent Credit Scoring}. Wiley.
#'
#' Lin, J. (1991). Divergence measures based on the Shannon entropy.
#' \emph{IEEE Transactions on Information Theory}, 37(1), 145-151.
#' \doi{10.1109/18.61115}
#'
#' Cover, T. M., & Thomas, J. A. (2006). \emph{Elements of Information Theory}
#' (2nd ed.). Wiley-Interscience. \doi{10.1002/047174882X}
#'
#' Navas-Palencia, G. (2020). Optimal binning: mathematical programming
#' formulation. \emph{arXiv preprint} arXiv:2001.08025.
#' \doi{10.48550/arXiv.2001.08025}
#'
#' Good, I. J. (1965). \emph{The Estimation of Probabilities: An Essay on
#' Modern Bayesian Methods}. MIT Press.
#'
#' @seealso
#' \code{\link{ob_categorical_jedi}} for binary target JEDI algorithm,
#' \code{\link{ob_categorical_ivb}} for binary Information Value DP optimization,
#' \code{\link{ob_categorical_dp}} for general dynamic programming binning
#'
#' @examples
#' \donttest{
#' # Example 1: Basic multinomial JEDI-MWoE optimization
#' set.seed(42)
#' n_obs <- 1500
#'
#' # Simulate customer segments with 3 risk categories
#' segments <- c("Premium", "Standard", "Basic", "Economy")
#' # Class probabilities: 0=LowRisk, 1=MediumRisk, 2=HighRisk
#' risk_probs <- list(
#'   Premium = c(0.80, 0.15, 0.05), # Mostly LowRisk
#'   Standard = c(0.40, 0.40, 0.20), # Balanced
#'   Basic = c(0.15, 0.35, 0.50), # Mostly HighRisk
#'   Economy = c(0.05, 0.20, 0.75) # Almost all HighRisk
#' )
#'
#' cat_feature <- sample(segments, n_obs,
#'   replace = TRUE,
#'   prob = c(0.25, 0.35, 0.25, 0.15)
#' )
#'
#' # Generate multinomial target (classes 0, 1, 2)
#' multinom_target <- sapply(cat_feature, function(segment) {
#'   probs <- risk_probs[[segment]]
#'   sample(0:2, 1, prob = probs)
#' })
#'
#' # Apply JEDI-MWoE algorithm
#' result_mwoe <- ob_categorical_jedi_mwoe(
#'   cat_feature,
#'   multinom_target,
#'   min_bins = 2,
#'   max_bins = 3
#' )
#'
#' # Display results
#' cat("Number of classes:", result_mwoe$n_classes, "\n")
#' cat("Number of bins:", length(result_mwoe$bin), "\n")
#' cat("Converged:", result_mwoe$converged, "\n")
#' cat("Iterations:", result_mwoe$iterations, "\n\n")
#'
#' # Show bin details
#' for (i in seq_along(result_mwoe$bin)) {
#'   cat(sprintf("Bin %d (%s):\n", i, result_mwoe$bin[i]))
#'   cat("  Total count:", result_mwoe$count[i], "\n")
#'   cat("  Class counts:", result_mwoe$class_counts[i, ], "\n")
#'   cat("  Class rates:", round(result_mwoe$class_rates[i, ], 3), "\n")
#'
#'   # Show WoE and IV for each class
#'   for (class in 0:(result_mwoe$n_classes - 1)) {
#'     cat(sprintf(
#'       "  Class %d: WoE=%.3f, IV=%.4f\n",
#'       class,
#'       result_mwoe$woe[i, class + 1], # R is 1-indexed
#'       result_mwoe$iv[i, class + 1]
#'     ))
#'   }
#'   cat("\n")
#' }
#'
#' # Show total IV per class
#' cat("Total IV per class:\n")
#' for (class in 0:(result_mwoe$n_classes - 1)) {
#'   cat(sprintf("  Class %d: %.4f\n", class, result_mwoe$total_iv[class + 1]))
#' }
#'
#' # Example 2: High-cardinality multinomial problem
#' set.seed(123)
#' n_obs_hc <- 2000
#'
#' # Simulate product categories with 4 classes
#' products <- paste0("Product_", LETTERS[1:15])
#' cat_feature_hc <- sample(products, n_obs_hc, replace = TRUE)
#'
#' # Generate 4-class target
#' multinom_target_hc <- sample(0:3, n_obs_hc,
#'   replace = TRUE,
#'   prob = c(0.3, 0.25, 0.25, 0.2)
#' )
#'
#' result_mwoe_hc <- ob_categorical_jedi_mwoe(
#'   cat_feature_hc,
#'   multinom_target_hc,
#'   min_bins = 3,
#'   max_bins = 6,
#'   max_n_prebins = 15,
#'   bin_cutoff = 0.03
#' )
#'
#' cat("\nHigh-cardinality example:\n")
#' cat("Original categories:", length(unique(cat_feature_hc)), "\n")
#' cat("Final bins:", length(result_mwoe_hc$bin), "\n")
#' cat("Classes:", result_mwoe_hc$n_classes, "\n")
#' cat("Converged:", result_mwoe_hc$converged, "\n\n")
#'
#' # Show merged categories
#' for (i in seq_along(result_mwoe_hc$bin)) {
#'   n_merged <- length(strsplit(result_mwoe_hc$bin[i], "%;%")[[1]])
#'   if (n_merged > 1) {
#'     cat(sprintf("Bin %d: %d categories merged\n", i, n_merged))
#'   }
#' }
#'
#' # Example 3: Laplace smoothing demonstration
#' set.seed(789)
#' n_obs_smooth <- 500
#'
#' # Small sample with sparse categories
#' categories <- c("A", "B", "C", "D", "E")
#' cat_feature_smooth <- sample(categories, n_obs_smooth,
#'   replace = TRUE,
#'   prob = c(0.3, 0.25, 0.2, 0.15, 0.1)
#' )
#'
#' # Generate 3-class target with class imbalance
#' multinom_target_smooth <- sample(0:2, n_obs_smooth,
#'   replace = TRUE,
#'   prob = c(0.6, 0.3, 0.1)
#' ) # Class 0 dominant
#'
#' result_mwoe_smooth <- ob_categorical_jedi_mwoe(
#'   cat_feature_smooth,
#'   multinom_target_smooth,
#'   min_bins = 2,
#'   max_bins = 4,
#'   bin_cutoff = 0.02
#' )
#'
#' cat("\nLaplace smoothing demonstration:\n")
#' cat("Sample size:", n_obs_smooth, "\n")
#' cat("Classes:", result_mwoe_smooth$n_classes, "\n")
#' cat("Event distribution:", table(multinom_target_smooth), "\n\n")
#'
#' # Show how smoothing prevents extreme values
#' for (i in seq_along(result_mwoe_smooth$bin)) {
#'   cat(sprintf("Bin %d (%s):\n", i, result_mwoe_smooth$bin[i]))
#'   cat("  Counts per class:", result_mwoe_smooth$class_counts[i, ], "\n")
#'   cat("  WoE values:", round(result_mwoe_smooth$woe[i, ], 3), "\n")
#'   cat("  Note: Extreme WoE values prevented by Laplace smoothing\n\n")
#' }
#'
#' # Example 4: Class-wise monotonicity
#' set.seed(456)
#' n_obs_mono <- 1200
#'
#' # Feature with predictable class patterns
#' education <- c("PhD", "Master", "Bachelor", "College", "HighSchool")
#' # Each education level has a preferred class
#' preferred_classes <- c(2, 1, 0, 1, 2) # PhD→High(2), Bachelor→Low(0), etc.
#'
#' cat_feature_mono <- sample(education, n_obs_mono, replace = TRUE)
#'
#' # Generate target with preferred class bias
#' multinom_target_mono <- sapply(cat_feature_mono, function(edu) {
#'   pref_class <- preferred_classes[which(education == edu)]
#'   # Create probability vector with preference
#'   probs <- rep(0.1, 3) # Base probability
#'   probs[pref_class + 1] <- 0.8 # Preferred class gets high probability
#'   sample(0:2, 1, prob = probs / sum(probs))
#' })
#'
#' result_mwoe_mono <- ob_categorical_jedi_mwoe(
#'   cat_feature_mono,
#'   multinom_target_mono,
#'   min_bins = 3,
#'   max_bins = 5
#' )
#'
#' cat("Class-wise monotonicity example:\n")
#' cat("Education levels:", length(education), "\n")
#' cat("Final bins:", length(result_mwoe_mono$bin), "\n")
#' cat("Iterations:", result_mwoe_mono$iterations, "\n\n")
#'
#' # Check monotonicity for each class
#' for (class in 0:(result_mwoe_mono$n_classes - 1)) {
#'   woe_series <- result_mwoe_mono$woe[, class + 1]
#'   diffs <- diff(woe_series)
#'   is_mono <- all(diffs >= -1e-6) || all(diffs <= 1e-6)
#'   cat(sprintf("Class %d WoE monotonic: %s\n", class, is_mono))
#'   cat(sprintf("  WoE series: %s\n", paste(round(woe_series, 3), collapse = ", ")))
#' }
#'
#' # Example 5: Missing value handling
#' set.seed(321)
#' cat_feature_na <- cat_feature
#' na_indices <- sample(n_obs, 75) # 5% missing
#' cat_feature_na[na_indices] <- NA
#'
#' result_mwoe_na <- ob_categorical_jedi_mwoe(
#'   cat_feature_na,
#'   multinom_target,
#'   min_bins = 2,
#'   max_bins = 3
#' )
#'
#' # Locate missing value bin
#' missing_bin_idx <- grep("NA", result_mwoe_na$bin)
#' if (length(missing_bin_idx) > 0) {
#'   cat("\nMissing value handling:\n")
#'   cat("Missing value bin:", result_mwoe_na$bin[missing_bin_idx], "\n")
#'   cat("Missing value count:", result_mwoe_na$count[missing_bin_idx], "\n")
#'   cat(
#'     "Class distribution in missing bin:",
#'     result_mwoe_na$class_counts[missing_bin_idx, ], "\n"
#'   )
#'
#'   # Show class rates for missing bin
#'   for (class in 0:(result_mwoe_na$n_classes - 1)) {
#'     cat(sprintf(
#'       "  Class %d rate: %.3f\n", class,
#'       result_mwoe_na$class_rates[missing_bin_idx, class + 1]
#'     ))
#'   }
#' }
#'
#' # Example 6: Convergence behavior
#' set.seed(555)
#' n_obs_conv <- 1000
#'
#' departments <- c("Sales", "IT", "HR", "Finance", "Operations")
#' cat_feature_conv <- sample(departments, n_obs_conv, replace = TRUE)
#' multinom_target_conv <- sample(0:2, n_obs_conv, replace = TRUE)
#'
#' # Test different convergence thresholds
#' thresholds <- c(1e-3, 1e-6, 1e-9)
#'
#' for (thresh in thresholds) {
#'   result_conv <- ob_categorical_jedi_mwoe(
#'     cat_feature_conv,
#'     multinom_target_conv,
#'     min_bins = 2,
#'     max_bins = 4,
#'     convergence_threshold = thresh,
#'     max_iterations = 100
#'   )
#'
#'   cat(sprintf("\nThreshold %.0e:\n", thresh))
#'   cat("  Final bins:", length(result_conv$bin), "\n")
#'   cat("  Converged:", result_conv$converged, "\n")
#'   cat("  Iterations:", result_conv$iterations, "\n")
#'
#'   # Show total IV for each class
#'   cat("  Total IV per class:")
#'   for (class in 0:(result_conv$n_classes - 1)) {
#'     cat(sprintf(" %.4f", result_conv$total_iv[class + 1]))
#'   }
#'   cat("\n")
#' }
#' }
#'
#' @template engine-na-level
#' @export
ob_categorical_jedi_mwoe <- function(feature, target,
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
  # Report missing feature values; this engine treats them as a level "NA".
  .ob_engine_na_warning(feature, "ob_categorical_jedi_mwoe", "level")
  # Missing values become the category "NA", as in every categorical wrapper.
  feature[is.na(feature)] <- "NA"
  target <- .ob_integer_target(target)

  # Validate target classes are consecutive integers starting from 0
  unique_targets <- sort(unique(target))
  if (!identical(unique_targets, 0:(length(unique_targets) - 1))) {
    stop("Target must contain consecutive integers starting from 0")
  }

  # Invoke C++ implementation
  .Call("_OptimalBinningWoE_optimal_binning_categorical_jedi_mwoe",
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
