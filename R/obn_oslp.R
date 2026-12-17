#' @title Greedy IV Merging for Numerical Variables (named oslp)
#'
#' @description
#' Implements a greedy binning algorithm with quantile-based pre-binning and
#' monotonicity enforcement. \strong{Important Note}: Despite "Optimal Supervised
#' Learning Partitioning" and "LP" in the name, the algorithm uses \strong{greedy
#' heuristics} without formal Linear Programming or convex optimization. The method
#' is functionally equivalent to \code{\link{ob_numerical_mrblp}} with minor
#' differences in pre-binning strategy and bin reduction criteria.
#'
#' For an exact search over contiguous partitions of numerical pre-bins, see
#' \code{\link{ob_numerical_orbe}}.
#'
#' @param feature A numeric vector representing the continuous predictor variable.
#'   Missing values (\code{NA}/\code{NaN}) get a bin of their own (see
#'   "Missing values"); \code{-Inf} and \code{+Inf} fall in the first and last
#'   bin and never become a cutpoint.
#' @param target Integer or numeric vector of binary target values (must contain only
#'   0 and 1). Must have the same length as \code{feature}. Unlike other binning
#'   methods, OSLP internally uses \code{double} for target, allowing implicit
#'   conversion from integer.
#' @param min_bins Minimum number of bins (default: 3). Must be at least 2.
#' @param max_bins Maximum number of bins (default: 5). Must be greater than or
#'   equal to \code{min_bins}.
#' @param bin_cutoff Minimum fraction of total observations per bin (default: 0.05).
#'   Must be in (0, 1).
#' @param max_n_prebins Maximum number of pre-bins (default: 20). Must be at least
#'   equal to \code{min_bins}.
#' @param convergence_threshold Convergence threshold (default: 1e-6). Must be
#'   positive; accepted for compatibility and not used. Monotonicity enforcement merges violations
#'   until none is left (or \code{min_bins} / \code{max_iterations} is reached).
#' @param max_iterations Maximum iterations (default: 1000).
#' @param laplace_smoothing Laplace smoothing parameter (default: 0.5). Must be
#'   non-negative.
#'
#' @return A list containing:
#' \describe{
#'   \item{id}{Integer bin identifiers (1-based).}
#'   \item{bin}{Character right-closed bin intervals \code{"(lower;upper]"}.}
#'   \item{woe}{Numeric WoE values (monotonic unless \code{min_bins} or
#'     \code{max_iterations} stops the merging first).}
#'   \item{iv}{Numeric IV contributions per bin.}
#'   \item{count}{Integer total observations per bin.}
#'   \item{count_pos}{Integer positive class counts.}
#'   \item{count_neg}{Integer negative class counts.}
#'   \item{event_rate}{Numeric event rates.}
#'   \item{cutpoints}{Numeric bin boundaries (excluding ±Inf).}
#'   \item{total_iv}{Total Information Value.}
#'   \item{converged}{Logical flag; \code{FALSE} only when \code{max_iterations} was
#'     exhausted while merges were still pending.}
#'   \item{iterations}{Integer iteration count.}
#' }
#'
#' @details
#' \strong{Algorithm Overview}
#'
#' OSLP executes in five phases:
#'
#' \strong{Phase 1: Quantile-Based Pre-binning}
#'
#' Unlike equal-frequency methods that ensure balanced bin sizes, OSLP places
#' cutpoints at quantiles of \strong{unique feature values}:
#'
#' \deqn{\text{edge}_i = \text{unique\_vals}\left[\left\lfloor p_i \times (n_{\text{unique}} - 1) \right\rfloor\right]}
#'
#' where \eqn{p_i = i / \text{max\_n\_prebins}}.
#'
#' \strong{Critique}: If unique values are clustered (e.g., many observations at
#' specific values), bins may have vastly different sizes, violating the equal-frequency
#' principle that ensures statistical stability.
#'
#' \strong{Phase 2: Rare Bin Merging}
#'
#' Bins with \eqn{n_i / N < \text{bin\_cutoff}} are merged. The merge direction
#' minimizes IV loss:
#'
#' \deqn{\Delta \text{IV} = \text{IV}_i + \text{IV}_{i+d} - \text{IV}_{\text{merged}}}
#'
#' where \eqn{d \in \{-1, +1\}} (left or right neighbor).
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
#' Standard WoE with Laplace smoothing:
#'
#' \deqn{\text{WoE}_i = \ln\left(\frac{n_i^{+} + \alpha}{n^{+} + k\alpha} \bigg/ \frac{n_i^{-} + \alpha}{n^{-} + k\alpha}\right)}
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
#' The bins \eqn{i-1} and \eqn{i} of the first violation are merged. If the merged
#' bin violates the order with the bin before it, those two are merged next, so
#' only bins that break the order are pooled.
#'
#' MRBLP uses the same rules.
#'
#' \strong{Phase 5: Bin Count Reduction}
#'
#' If \eqn{k > \text{max\_bins}}, merge the adjacent pair whose fusion keeps the
#' \strong{largest total IV}:
#'
#' \deqn{\text{merge\_idx} = \arg\max_{i=0}^{k-2} \text{IV}_{\text{total}}\left(\text{bins after merging } i, i+1\right)}
#'
#' where the total is computed exactly as reported (\code{laplace_smoothing} per
#' bin, all \eqn{k-1} bins renormalized), i.e. a greedy step on the reported
#' objective. The pair is not chosen by the smallest \emph{sum}
#' \eqn{\text{IV}_i + \text{IV}_{i+1}}, which never merges two neighbors with the
#' same extreme WoE. The same IV change chooses the neighbor of a rare bin in
#' Phase 2.
#'
#' \strong{Theoretical Foundations}
#'
#' Despite the name "Optimal Supervised Learning Partitioning", the algorithm lacks:
#' \itemize{
#'   \item \strong{Global optimality guarantees}: Greedy merging is myopic
#'   \item \strong{Formal loss function}: No explicit objective being minimized
#'   \item \strong{LP formulation}: No constraint matrix, simplex solver, or dual variables
#' }
#'
#' A true optimal partitioning approach would formulate the problem as:
#'
#' \deqn{\min_{\mathbf{z}, \mathbf{b}} \left\{ -\sum_{i=1}^{k} \text{IV}_i(\mathbf{b}) + \lambda k \right\}}
#'
#' subject to:
#' \deqn{\sum_{j=1}^{k} z_{ij} = 1 \quad \forall i \in \{1, \ldots, N\}}
#' \deqn{\text{WoE}_j \le \text{WoE}_{j+1} \quad \forall j}
#' \deqn{z_{ij} \in \{0, 1\}, \quad b_j \in \mathbb{R}}
#'
#' where \eqn{z_{ij}} indicates observation \eqn{i} assigned to bin \eqn{j}, and
#' \eqn{\lambda} is a complexity penalty. This requires MILP solvers (CPLEX, Gurobi)
#' and is intractable for \eqn{N > 10^4}.
#'
#' \strong{Comparison with Related Methods}
#'
#' \tabular{lllll}{
#'   \strong{Method} \tab \strong{Pre-binning} \tab \strong{Direction} \tab \strong{Merge (max_bins)} \tab \strong{Target Type} \cr
#'   OSLP \tab Quantile (unique vals) \tab Both tried \tab Min IV loss \tab double \cr
#'   MRBLP \tab Equal-frequency \tab Both tried \tab Min IV loss \tab int \cr
#'   MOB \tab Equal-frequency \tab Both tried \tab Min IV loss \tab int \cr
#'   MBLP \tab Quantile (data) \tab Correlation \tab Min IV loss \tab int \cr
#' }
#'
#' \strong{When to Use OSLP}
#'
#' \itemize{
#'   \item \strong{OSLP}: greedy merging of quantile pre-bins (monotone WoE
#'     with both directions tried, merges that keep the largest total IV),
#'     with results close to MRBLP. Not recommended when a globally optimal
#'     partition is required (each merge is chosen myopically) or when a
#'     linear-programming solution is expected from the name: no LP is solved.
#'   \item \strong{Use MBLP}: For a direction taken from the correlation.
#'   \item \strong{Use MDLP}: For information-theoretic stopping criteria.
#'   \item \strong{Use ORBE}: For an exact search over contiguous partitions
#'     of the pre-bins (\code{\link{ob_numerical_orbe}}).
#' }
#'
#' @references
#' \itemize{
#'   \item Mironchyk, P., & Tchistiakov, V. (2017). "Monotone optimal binning algorithm
#'     for credit risk modeling". Working paper. \doi{10.13140/RG.2.2.31885.44003}
#'   \item Zeng, G. (2014). "A Necessary Condition for a Good Binning Algorithm in
#'     Credit Scoring". \emph{Applied Mathematical Sciences}, 8(65), 3229-3242.
#'   \item Fayyad, U. M., & Irani, K. B. (1993). "Multi-Interval Discretization of
#'     Continuous-Valued Attributes". \emph{IJCAI}, pp. 1022-1027.
#'   \item Good, I. J. (1952). "Rational Decisions". \emph{Journal of the Royal
#'     Statistical Society B}, 14(1), 107-114.
#'   \item Siddiqi, N. (2006). \emph{Credit Risk Scorecards}. Wiley.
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
#' set.seed(123)
#' n <- 5000
#' feature <- c(
#'   rnorm(2000, 600, 50),
#'   rnorm(2000, 680, 40),
#'   rnorm(1000, 740, 30)
#' )
#' target <- c(
#'   rbinom(2000, 1, 0.25),
#'   rbinom(2000, 1, 0.10),
#'   rbinom(1000, 1, 0.03)
#' )
#'
#' result <- ob_numerical_oslp(
#'   feature = feature,
#'   target = target,
#'   min_bins = 3,
#'   max_bins = 5
#' )
#'
#' print(result$woe)
#' print(result$total_iv)
#'
#' # Compare with MRBLP (should be nearly identical)
#' result_mrblp <- ob_numerical_mrblp(
#'   feature = feature,
#'   target = target,
#'   min_bins = 3,
#'   max_bins = 5
#' )
#'
#' data.frame(
#'   Method = c("OSLP", "MRBLP"),
#'   Total_IV = c(result$total_iv, result_mrblp$total_iv),
#'   N_Bins = c(length(result$woe), length(result_mrblp$woe))
#' )
#' }
#'
#' @author
#' Lopes, J. E.
#'
#' @seealso
#' \code{\link{ob_numerical_mrblp}} for nearly identical algorithm with better pre-binning,
#' \code{\link{ob_numerical_mblp}} for correlation-based direction detection,
#' \code{\link{ob_numerical_mdlp}} for merging by an MDL cost.
#'
#' @template engine-na-num
#' @export
ob_numerical_oslp <- function(feature,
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
    return(.ob_engine_na_bin(ob_numerical_oslp, environment(), "numerical"))
  }

  result <- .Call(
    "_OptimalBinningWoE_optimal_binning_numerical_oslp",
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

  class(result) <- c("OptimalBinningOSLP", "OptimalBinning", "list")

  return(result)
}
