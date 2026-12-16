#' @title Greedy IV Merging with Monotonicity for Numerical Features (named mrblp)
#'
#' @description
#' Implements a greedy binning algorithm with monotonicity enforcement and
#' a \strong{trend chosen by merging in both directions}.
#' \emph{Important Note}: Despite the "Likelihood Ratio Pre-binning"
#' designation in the name, the algorithm uses \strong{equal-frequency pre-binning} without likelihood ratio statistics.
#' The algorithm is functionally a variant of Monotonic Optimal Binning (MOB) with
#' minor differences in merge strategies.
#'
#' This method is suitable for credit scoring applications requiring monotonic WoE
#' patterns, but users should be aware that it does not employ the statistical rigor
#' implied by "Likelihood Ratio" in the name.
#'
#' @param feature A numeric vector representing the continuous predictor variable.
#'   Missing values (\code{NA}/\code{NaN}) get a bin of their own (see
#'   "Missing values"); \code{-Inf} and \code{+Inf} fall in the first and last
#'   bin and never become a cutpoint.
#' @param target Integer vector of binary target values (must contain only 0 and 1).
#'   Must have the same length as \code{feature}.
#' @param min_bins Minimum number of bins to generate (default: 3). Must be at least 2.
#'   Acts as a hard constraint during monotonicity enforcement.
#' @param max_bins Maximum number of bins to generate (default: 5). Must be greater
#'   than or equal to \code{min_bins}.
#' @param bin_cutoff Minimum fraction of total observations required in each bin
#'   (default: 0.05). Bins with frequency below this threshold are merged. Must be
#'   in the range (0, 1).
#' @param max_n_prebins Maximum number of pre-bins before optimization (default: 20).
#'   Must be at least equal to \code{min_bins}.
#' @param convergence_threshold Convergence threshold (default: 1e-6). Must be
#'   positive; accepted for compatibility and not used. Merging stops when the WoE is monotonic,
#'   \code{min_bins} is reached or \code{max_iterations} is exhausted.
#' @param max_iterations Maximum number of iterations for bin merging and monotonicity
#'   enforcement (default: 1000). Prevents infinite loops.
#' @param laplace_smoothing Laplace smoothing parameter for WoE calculation (default: 0.5).
#'   Must be non-negative.
#'
#' @return A list containing:
#' \describe{
#'   \item{id}{Integer vector of bin identifiers (1-based indexing).}
#'   \item{bin}{Character vector of right-closed bin intervals \code{"(lower;upper]"}.}
#'   \item{woe}{Numeric vector of Weight of Evidence values. Monotonic unless
#'     \code{min_bins} or \code{max_iterations} stops the merging first.}
#'   \item{iv}{Numeric vector of Information Value contributions per bin.}
#'   \item{count}{Integer vector of total observations per bin.}
#'   \item{count_pos}{Integer vector of positive class counts per bin.}
#'   \item{count_neg}{Integer vector of negative class counts per bin.}
#'   \item{event_rate}{Numeric vector of event rates per bin.}
#'   \item{cutpoints}{Numeric vector of bin boundaries (excluding -Inf and +Inf).}
#'   \item{total_iv}{Total Information Value (sum of bin IVs).}
#'   \item{converged}{Logical flag; \code{FALSE} only when \code{max_iterations} was
#'     exhausted while merges were still pending.}
#'   \item{iterations}{Integer count of iterations performed.}
#' }
#'
#' @details
#' \strong{Algorithm Overview}
#'
#' The MRBLP algorithm executes in five phases:
#'
#' \strong{Phase 1: Equal-Frequency Pre-binning}
#'
#' Initial bins are created by dividing sorted data into approximately equal-sized
#' groups:
#'
#' \deqn{n_{\text{bin}} = \max\left(1, \left\lfloor \frac{N}{\text{max\_n\_prebins}} \right\rfloor\right)}
#'
#' \strong{Note}: Despite "Likelihood Ratio Pre-binning" in the name, no likelihood
#' ratio statistics are computed. A true likelihood ratio approach would compute:
#'
#' \deqn{\text{LR}(c) = \prod_{x \le c} \frac{P(x|y=1)}{P(x|y=0)} \times \prod_{x > c} \frac{P(x|y=1)}{P(x|y=0)}}
#'
#' and select cutpoints \eqn{c} that maximize \eqn{|\log \text{LR}(c)|}. This is
#' \strong{not implemented} in the current version.
#'
#' \strong{Phase 2: Rare Bin Merging}
#'
#' Bins with total count below \code{bin_cutoff} \eqn{\times N} are merged. The
#' merge direction (left or right) is chosen to minimize IV loss:
#'
#' \deqn{\text{direction} = \arg\min_{d \in \{\text{left}, \text{right}\}} \left( \text{IV}_i + \text{IV}_{i+d} - \text{IV}_{\text{merged}} \right)}
#'
#' \strong{Phase 2b: Evidence for Pure Bins}
#'
#' A bin with no events (or no non-events) has a large smoothed IV, so the IV
#' criterion alone would never merge it. Two rules apply after Phase 2, always
#' respecting \code{min_bins}:
#' \enumerate{
#'   \item adjacent pure bins of the same class are merged (the binomial
#'     likelihood is unchanged, \eqn{G^2 = 0});
#'   \item a pure bin with \eqn{n} rows stays alone only if the exact binomial
#'     test of zero occurrences under the overall event rate \eqn{r_0} rejects
#'     chance,
#'     \deqn{P_0 = (1 - r_0)^{n} \le 0.01}
#'     (\eqn{r_0^{n}} for a bin without non-events), roughly
#'     \eqn{n r_0 \ge 4.6}. Otherwise the least supported pure bin is merged with
#'     the neighbor whose merge keeps the largest total IV, and the test is
#'     repeated.
#' }
#' With rare events (a handful of training events) this keeps blocks that are
#' empty of events only by chance from staying as separate bins; a perfect
#' separator (\eqn{n r_0} large) is unaffected.
#'
#' \strong{Phase 3: Initial WoE/IV Calculation}
#'
#' Weight of Evidence for bin \eqn{i}:
#'
#' \deqn{\text{WoE}_i = \ln\left(\frac{n_i^{+} + \alpha}{n^{+} + k\alpha} \bigg/ \frac{n_i^{-} + \alpha}{n^{-} + k\alpha}\right)}
#'
#' where \eqn{\alpha = \text{laplace\_smoothing}} and \eqn{k} is the number of bins.
#'
#' \strong{Phase 4: Monotonicity Enforcement}
#'
#' The bins are merged twice from the same starting point, once toward an
#' increasing and once toward a decreasing WoE, and the better result is kept: the
#' one whose WoE reached its own direction; otherwise one that is monotone the
#' other way; at equal rank, the one with the larger total IV. The direction of the
#' majority of the WoE increments goes first and wins ties. A vote alone is easily
#' misled by noise, because many small increments can outnumber one large change.
#'
#' MOB and OSLP choose between the two results in the same way. \strong{MBLP} uses the Pearson correlation
#' between bin indices and WoE instead.
#'
#' Violations are detected as:
#' \deqn{\text{violation} = \begin{cases} \text{WoE}_i < \text{WoE}_{i-1} & \text{if increasing} \\ \text{WoE}_i > \text{WoE}_{i-1} & \text{if decreasing} \end{cases}}
#'
#' The bins \eqn{i-1} and \eqn{i} of the first violation are merged. If the merged
#' bin violates the order with the bin before it, those two are merged next, so
#' only bins that break the order are pooled.
#'
#' Merging stops when the WoE is monotonic or \code{min_bins} is reached.
#'
#' \strong{Phase 5: Bin Count Reduction}
#'
#' If the number of bins exceeds \code{max_bins}, the algorithm merges the
#' adjacent pair whose fusion keeps the \strong{largest total IV}:
#'
#' \deqn{\text{merge\_idx} = \arg\max_{i=0}^{k-2} \text{IV}_{\text{total}}\left(\text{bins after merging } i, i+1\right)}
#'
#' where the total is computed exactly as reported (\code{laplace_smoothing} per
#' bin, all \eqn{k-1} bins renormalized), i.e. a greedy step on the reported
#' objective. The pair is not chosen by the smallest
#' \eqn{|\text{IV}_i - \text{IV}_{i+1}|}, which is 0 for two bins with opposite WoE
#' and equal IV, the most distinct pair. The same IV change chooses the neighbor
#' of a rare bin in Phase 2.
#'
#' \strong{Theoretical Foundations}
#'
#' \itemize{
#'   \item \strong{Monotonicity Enforcement}: Based on Zeng (2014), ensuring stability
#'     under data distribution shifts.
#'   \item \strong{Likelihood Ratio (Theoretical)}: Neyman-Pearson lemma establishes
#'     likelihood ratio as the optimal test statistic for hypothesis testing. For
#'     binning, cutpoints maximizing LR would theoretically yield optimal class
#'     separation. \strong{However, this is not implemented}.
#'   \item \strong{Practical Equivalence}: The algorithm is functionally equivalent to
#'     MOB with minor differences in how rare and pure bins are merged.
#' }
#'
#' \strong{Comparison with Related Methods}
#'
#' \tabular{llll}{
#'   \strong{Method} \tab \strong{Pre-binning} \tab \strong{Direction Detection} \tab \strong{Merge Criterion} \cr
#'   MRBLP \tab Equal-frequency \tab Both tried \tab Min IV loss \cr
#'   MOB \tab Equal-frequency \tab Both tried \tab Min IV loss \cr
#'   MBLP \tab Quantile-based \tab Pearson correlation \tab Min IV loss \cr
#'   MDLP \tab Equal-frequency \tab N/A (optional) \tab MDL cost \cr
#' }
#'
#' \strong{Computational Complexity}
#'
#' Identical to MOB: \eqn{O(N \log N + k^2 \times \text{max\_iterations})}
#'
#' \strong{When to Use MRBLP vs Alternatives}
#'
#' \itemize{
#'   \item \strong{Use MRBLP}: If bins without events or without non-events should
#'     stay apart only when the data support them.
#'   \item \strong{Use MOB}: For the base algorithm without that rule.
#'   \item \strong{Use MBLP}: For a direction taken from the correlation.
#'   \item \strong{Use MDLP}: For merging by an MDL cost without mandatory
#'     monotonicity.
#' }
#'
#' @references
#' \itemize{
#'   \item Neyman, J., & Pearson, E. S. (1933). "On the Problem of the Most Efficient
#'     Tests of Statistical Hypotheses". \emph{Philosophical Transactions of the Royal
#'     Society A}, 231(694-706), 289-337. [Theoretical foundation for likelihood ratio,
#'     not implemented in code]
#'   \item Mironchyk, P., & Tchistiakov, V. (2017). "Monotone optimal binning algorithm
#'     for credit risk modeling". Working paper. \doi{10.13140/RG.2.2.31885.44003}
#'   \item Zeng, G. (2014). "A Necessary Condition for a Good Binning Algorithm in
#'     Credit Scoring". \emph{Applied Mathematical Sciences}, 8(65), 3229-3242.
#'   \item Siddiqi, N. (2006). \emph{Credit Risk Scorecards: Developing and Implementing
#'     Intelligent Credit Scoring}. Wiley.
#'   \item Anderson, R. (2007). \emph{The Credit Scoring Toolkit: Theory and Practice
#'     for Retail Credit Risk Management and Decision Automation}. Oxford University Press.
#'   \item Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). \emph{Applied
#'     Logistic Regression} (3rd ed.). Wiley.
#'   \item Clopper, C. J., & Pearson, E. S. (1934). "The use of confidence or
#'     fiducial limits illustrated in the case of the binomial". \emph{Biometrika},
#'     26(4), 404-413. [Exact binomial test behind the pure-bin rule]
#'   \item Hanley, J. A., & Lippman-Hand, A. (1983). "If nothing goes wrong, is
#'     everything all right? Interpreting zero numerators". \emph{JAMA}, 249(13),
#'     1743-1745.
#' }
#'
#' @examples
#' \donttest{
#' # Simulate credit scoring data
#' set.seed(2024)
#' n <- 10000
#' feature <- c(
#'   rnorm(4000, mean = 620, sd = 50),
#'   rnorm(4000, mean = 690, sd = 45),
#'   rnorm(2000, mean = 740, sd = 35)
#' )
#' target <- c(
#'   rbinom(4000, 1, 0.20),
#'   rbinom(4000, 1, 0.10),
#'   rbinom(2000, 1, 0.04)
#' )
#'
#' # Apply MRBLP
#' result <- ob_numerical_mrblp(
#'   feature = feature,
#'   target = target,
#'   min_bins = 3,
#'   max_bins = 5
#' )
#'
#' # Compare with MOB (should be very similar)
#' result_mob <- ob_numerical_mob(
#'   feature = feature,
#'   target = target,
#'   min_bins = 3,
#'   max_bins = 5
#' )
#'
#' # Compare results
#' data.frame(
#'   Method = c("MRBLP", "MOB"),
#'   N_Bins = c(length(result$woe), length(result_mob$woe)),
#'   Total_IV = c(result$total_iv, result_mob$total_iv),
#'   Iterations = c(result$iterations, result_mob$iterations)
#' )
#' }
#'
#' @author
#' Lopes, J. E.
#'
#' @seealso
#' \code{\link{ob_numerical_mob}} for the base monotonic binning algorithm,
#' \code{\link{ob_numerical_mblp}} for correlation-based direction detection,
#' \code{\link{ob_numerical_mdlp}} for information-theoretic binning.
#'
#' @template engine-na-num
#' @export
ob_numerical_mrblp <- function(feature,
                               target,
                               min_bins = 3,
                               max_bins = 5,
                               bin_cutoff = 0.05,
                               max_n_prebins = 20,
                               convergence_threshold = 1e-6,
                               max_iterations = 1000,
                               laplace_smoothing = 0.5) {
  if (!is.numeric(feature)) {
    stop("Feature must be a numeric vector.")
  }

  if (!is.vector(target) || !(is.integer(target) || is.numeric(target))) {
    stop("Target must be an integer or numeric vector.")
  }

  if (length(feature) != length(target)) {
    stop("Feature and target must have the same length.")
  }

  feature <- as.numeric(feature)
  target <- .ob_integer_target(target)

  if (anyNA(target)) {
    stop("Target contains missing values (NA).")
  }

  unique_target <- unique(target)
  if (!all(unique_target %in% c(0L, 1L)) || length(unique_target) != 2L) {
    stop("Target must contain exactly two classes: 0 and 1.")
  }

  # Same bound as every numerical wrapper: a binning needs at least two bins.
  if (min_bins < 2L) {
    stop("min_bins must be at least 2.")
  }

  if (max_bins < min_bins) {
    stop("max_bins must be greater than or equal to min_bins.")
  }

  if (bin_cutoff <= 0 || bin_cutoff >= 1) {
    stop("bin_cutoff must be in the range (0, 1).")
  }

  if (max_n_prebins < min_bins) {
    stop("max_n_prebins must be at least equal to min_bins.")
  }

  if (convergence_threshold <= 0) {
    stop("convergence_threshold must be positive.")
  }

  if (max_iterations < 1L) {
    stop("max_iterations must be at least 1.")
  }

  if (laplace_smoothing < 0) {
    stop("laplace_smoothing must be non-negative.")
  }

  # Missing values get a trailing bin of their own (.ob_engine_na_bin()).
  if (.ob_engine_has_na(feature, "numerical")) {
    return(.ob_engine_na_bin(ob_numerical_mrblp, environment(), "numerical"))
  }

  result <- .Call(
    "_OptimalBinningWoE_optimal_binning_numerical_mrblp",
    target,
    feature,
    as.integer(min_bins),
    as.integer(max_bins),
    as.numeric(bin_cutoff),
    as.integer(max_n_prebins),
    as.numeric(convergence_threshold),
    as.integer(max_iterations),
    as.numeric(laplace_smoothing),
    PACKAGE = "OptimalBinningWoE"
  )

  class(result) <- c("OptimalBinningMRBLP", "OptimalBinning", "list")

  return(result)
}
