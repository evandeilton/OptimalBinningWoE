#' Optimal Binning for Numerical Variables using Order-Restricted Bayesian Evidence
#'
#' Chooses the cutpoints and the number of bins by a Bayesian score of a
#' piecewise-constant event rate. A dynamic program maximizes the score
#' exactly for each number of bins, with the shape of the Weight of Evidence
#' (monotone, peak or valley) as a constraint of the search. Reports
#' posterior-mean WoE with credible intervals.
#'
#' @param feature A numeric vector of feature values. \code{NA} and \code{NaN}
#'   rows are excluded from the fit. \code{-Inf} and \code{+Inf} are kept and
#'   fall in the first and last bin.
#' @param target A binary vector (0/1 or logical) with the same length as
#'   \code{feature}. Missing values are an error.
#' @param min_bins Minimum number of bins (default: 2). It is honored whenever
#'   a partition with that many bins satisfies the shape and \code{bin_cutoff};
#'   otherwise the largest feasible number of bins is returned. With
#'   \code{min_bins = 1} a single bin is returned when the score does not
#'   support any cut.
#' @param max_bins Maximum number of bins (default: 10). The number of bins is
#'   selected by the score between \code{min_bins} and \code{max_bins}. When
#'   the event rate changes smoothly with the feature, the score of either
#'   criterion can keep rising up to \code{max_bins} in large samples, so the
#'   fit then has \code{max_bins} bins; a positive \code{bin_penalty} gives
#'   fewer.
#' @param bin_cutoff Minimum fraction of the non-missing rows in a bin, in
#'   \eqn{[0, 1)} (default: 0.05). It is a constraint of the optimization.
#' @param max_n_prebins Maximum number of atoms, the candidate units the bins
#'   are built from (default: 200). A feature with at most this many distinct
#'   values is searched over every boundary between distinct values. Above it,
#'   adjacent distinct values are grouped into atoms of about equal frequency,
#'   which restricts the candidate cutpoints. Values above 1000 are treated as
#'   1000, and the limit is lowered further when \code{max_bins} is large, to
#'   bound memory.
#' @param monotonic_trend Shape of the WoE across bins: \code{"auto"}
#'   (default; ascending or descending, whichever has the larger score),
#'   \code{"ascending"}, \code{"descending"}, \code{"peak"} (increasing then
#'   decreasing), \code{"valley"} (decreasing then increasing) or
#'   \code{"none"}. A fit with a single bin reports \code{"none"}.
#' @param prior_strength Weight of the prior, in pseudo-events of the minority
#'   class (default: 1). Larger values shrink the WoE of small bins more
#'   strongly toward zero. The prior is worth
#'   \eqn{a + b = \mathtt{prior\_strength} / \min(\pi_0, 1 - \pi_0)} rows,
#'   so it is strong when events are rare: with \eqn{\pi_0 = 0.002} and the
#'   default it is \eqn{\mathrm{Beta}(1, 499)}, worth 500 rows.
#' @param credible_level Probability content of the WoE credible intervals, in
#'   \eqn{(0, 1)} (default: 0.95).
#' @param bin_penalty Cost of each bin beyond the first, in units of the log
#'   score, at most 1e6 (default: 0). Positive values give fewer bins and
#'   guard against splitting a feature unrelated to the target.
#' @param criterion Score of a bin: \code{"predictive"} (default), the
#'   leave-one-out log predictive probability of its rows, or
#'   \code{"evidence"}, its log marginal likelihood. The predictive score
#'   behaves like AIC: it favors out-of-sample accuracy and tends to use more
#'   bins, and it does not settle on the bins of constant event rate as the
#'   sample grows. The evidence charges more for each bin in large
#'   samples and, under the conditions in Details, recovers the bins of
#'   constant event rate (the coarsest such partition) with probability
#'   tending to one. Under a
#'   monotone or unimodal shape the evidence includes an order term that
#'   grows with the number of bins, so it does not always return fewer bins
#'   than the predictive score.
#' @param se_rule Tolerance of the selection of the number of bins, in standard
#'   errors, in \eqn{[0, 10^6]} (default: 0). With \code{se_rule = 0} the
#'   partition with the best score is returned. With a positive value, the
#'   partition with the fewest bins among those whose score is within
#'   \code{se_rule} standard errors of the best score is returned (the
#'   one-standard-error rule). Used only with \code{criterion = "predictive"}.
#'   See Details.
#'
#' @return A list with one element per bin in the vectors below:
#' \describe{
#'   \item{id}{Bin identifiers (1-based).}
#'   \item{bin}{Interval labels, e.g. \code{"(-Inf;1.500000]"}.}
#'   \item{woe}{Posterior-mean Weight of Evidence.}
#'   \item{iv}{Information Value contribution,
#'     \eqn{(p_i - q_i) \, \mathrm{WoE}_i}, with \eqn{p_i} and \eqn{q_i} the
#'     observed shares of events and non-events.}
#'   \item{count, count_pos, count_neg}{Rows, events and non-events.}
#'   \item{event_rate}{Observed event rate.}
#'   \item{woe_se}{Posterior standard deviation of the WoE.}
#'   \item{woe_lower, woe_upper}{Limits of the equal-tailed credible interval
#'     of the WoE.}
#' }
#' and the following:
#' \describe{
#'   \item{cutpoints}{Upper limits of all bins but the last.}
#'   \item{total_iv}{Sum of \code{iv}.}
#'   \item{total_iv_corrected}{Plug-in IV of the bins,
#'     \eqn{\sum_i (p_i - q_i) \log(p_i / q_i)} with the observed shares,
#'     minus its second-order sampling bias for fixed bins, floored at zero.
#'     When a bin has no events or no non-events, 1/2 is added to every count
#'     first. The bias from choosing the bins on the same data is not
#'     removed. See Details.}
#'   \item{log_score}{Score of the selected partition.}
#'   \item{log_score_by_bins}{Score of the best partition with
#'     \eqn{1, 2, \ldots} bins under the selected shape; \code{NA} where no
#'     partition is feasible.}
#'   \item{criterion}{The criterion used.}
#'   \item{monotonic_trend}{Shape of the selected model; \code{"none"} for a
#'     single bin.}
#'   \item{order_probability}{Posterior probability that the bin event rates
#'     follow the selected shape.}
#'   \item{converged}{Always \code{TRUE}.}
#'   \item{iterations}{Number of bin counts evaluated.}
#' }
#'
#' @details
#' \strong{Model.} Let bin \eqn{i} hold \eqn{n_i} rows and \eqn{e_i} events,
#' and let \eqn{\pi_0} be the overall event rate. The event rates of the bins
#' are independent \eqn{\mathrm{Beta}(a, b)} with mean \eqn{\pi_0} and
#' \eqn{\min(a, b)} equal to \code{prior_strength}, which is the uniform prior
#' when \eqn{\pi_0 = 0.5}. Its weight, \eqn{a + b =
#' \mathtt{prior\_strength} / \min(\pi_0, 1 - \pi_0)} rows, grows as
#' events become rare, which shrinks small bins strongly toward \eqn{\pi_0}.
#' Write \eqn{A_i = a + e_i} and \eqn{B_i = b + n_i - e_i}.
#'
#' \strong{Criterion.} A partition is scored by \eqn{\sum_i f(n_i, e_i)}
#' minus \code{bin_penalty} for each bin beyond the first. With
#' \code{criterion = "predictive"}, \eqn{f} is the leave-one-out log
#' predictive probability of the rows of the bin, each row predicted from the
#' posterior given the other rows of its bin:
#' \deqn{f(n_i, e_i) = e_i \log\frac{A_i - 1}{A_i + B_i - 1} +
#'   (n_i - e_i) \log\frac{B_i - 1}{A_i + B_i - 1} .}
#' With \code{criterion = "evidence"}, \eqn{f} is the log marginal likelihood
#' \deqn{f(n_i, e_i) = \log \frac{B(A_i, B_i)}{B(a, b)} .}
#' Both scores fall when a bin is split into bins with equal observed event
#' rates: by about one unit for the predictive score, as in AIC, and by an
#' amount that grows as \eqn{\frac{1}{2}\log n_i} for the evidence, as in
#' BIC. The evidence therefore returns fewer bins in large samples. Let the
#' true bins be the coarsest partition of the distinct values into runs of
#' constant event rate (rates 0.1, 0.3, 0.1 give three bins). With a fixed
#' set of distinct values, a number of true bins between \code{min_bins} and
#' \code{max_bins}, a shape that the true event rates satisfy strictly and a
#' \code{bin_cutoff} below the smallest true bin share, the evidence selects
#' the true bins with probability tending to one as \eqn{N \to \infty}; the
#' predictive score keeps a positive probability of extra bins. With a
#' continuous feature the event rate is rarely piecewise constant, and both
#' scores use more bins as the sample grows. The cutpoints are chosen among
#' many candidates, so with \code{bin_penalty = 0} a feature unrelated to the
#' target can still be split, more often under \code{"predictive"}. A
#' positive \code{bin_penalty} controls this. With the evidence it multiplies
#' the prior weight of a partition by \eqn{e^{-\mathrm{penalty}}} for each
#' additional bin; with the predictive score it is a cost per bin with no
#' prior interpretation.
#'
#' \strong{Optimization.} For each number of bins \eqn{K}, a dynamic program
#' finds the partition into contiguous bins that maximizes the additive score
#' \eqn{\sum_i f(n_i, e_i)} subject to \code{bin_cutoff} and the shape. The
#' state of the dynamic program is the last bin of a partial partition, and a
#' bin may follow another only when its posterior WoE respects the shape, so
#' the reported WoE satisfies the shape strictly. The search is exact over the
#' atoms and takes \eqn{O(K u^2 \log u)} time for \eqn{u} atoms.
#'
#' \strong{Order restriction.} With \code{criterion = "evidence"}, restricting
#' \eqn{K} exchangeable rates to an order multiplies the marginal likelihood
#' by the ratio of the posterior to the prior probability of that order
#' (Klugkist et al., 2005). The prior probability is \eqn{1/K!} for a given
#' monotone direction, \eqn{2/K!} for \code{"auto"} and \eqn{2^{K-1}/K!} for a
#' peak or a valley. The logarithm of this ratio is added to the score of the
#' best partition of each size, found by the dynamic program, before the
#' number of bins and, for \code{"auto"}, the direction are selected; it does
#' not enter the search within a size. The predictive score is not a marginal
#' likelihood, so this term is not added to it. \code{order_probability} is
#' the posterior probability of the order, reported for both criteria.
#'
#' \strong{Selection.} Let \eqn{S_K} be the score of the best partition with
#' \eqn{K} bins and \eqn{K^*} the
#' number of bins with the largest score between \code{min_bins} and
#' \code{max_bins}. With \code{criterion = "predictive"} and a positive
#' \code{se_rule}, the partition returned is the one with the smallest
#' \eqn{K \ge} \code{min_bins} such that
#' \eqn{S_K \ge S_{K^*} - \mathtt{se\_rule} \times \mathrm{se}}, where
#' \eqn{\mathrm{se} = \sqrt{N}\, \mathrm{sd}(d)} and \eqn{d_1, \ldots, d_N}
#' are the row-wise differences between the leave-one-out log predictive
#' probabilities of the two partitions (Breiman et al., 1984; Vehtari et al.,
#' 2017). The bin penalty enters \eqn{S_K} but not the standard error, which
#' ignores that both partitions are chosen from the same data. For
#' \code{"auto"} the best partition of each direction is a candidate for
#' each \eqn{K}, the one with the larger score first, and the direction
#' returned is that of the selected partition.
#'
#' \strong{WoE.} The reported WoE is the posterior mean
#' \deqn{\mathrm{WoE}_i = \psi(A_i) - \psi(B_i) - \log\frac{\pi_0}{1 - \pi_0},}
#' where \eqn{\psi} is the digamma function. Its posterior variance is
#' \eqn{\psi'(A_i) + \psi'(B_i)} and the interval limits are the logits of the
#' Beta quantiles. The WoE is finite for bins without events or without
#' non-events. The baseline \eqn{\pi_0} is held fixed at the observed rate,
#' and the credible intervals are conditional on the selected bins.
#'
#' \strong{IV.} \code{total_iv} uses the posterior-mean WoE. For fixed bins
#' the plug-in IV \eqn{g(\hat p, \hat q) = \sum_i (\hat p_i - \hat q_i)
#' \log(\hat p_i / \hat q_i)}, with \eqn{\hat p_i = e_i / E} and
#' \eqn{\hat q_i = (n_i - e_i) / (N - E)}, has second-order bias
#' \deqn{\sum_i \frac{(1 - p_i)(1 + q_i / p_i)}{2E} +
#'   \sum_i \frac{(1 - q_i)(1 + p_i / q_i)}{2(N - E)} ,}
#' which is \eqn{(K - 1)(1/E + 1/(N - E))} when the feature is unrelated to
#' the target. \code{total_iv_corrected} subtracts this bias, evaluated at
#' the observed shares, from \eqn{g}. The expansion needs several events and
#' non-events in every bin; with fewer it can overcorrect. It does not remove
#' the upward bias from choosing the bins on the same data.
#'
#' @references
#' \enc{Boullé}{Boulle}, M. (2006). MODL: A Bayes optimal discretization
#' method for continuous attributes. \emph{Machine Learning}, 65(1), 131-165.
#'
#' Geisser, S., & Eddy, W. F. (1979). A predictive approach to model
#' selection. \emph{Journal of the American Statistical Association},
#' 74(365), 153-160.
#'
#' Barlow, R. E., Bartholomew, D. J., Bremner, J. M., & Brunk, H. D. (1972).
#' \emph{Statistical inference under order restrictions}. John Wiley & Sons.
#'
#' Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984).
#' \emph{Classification and regression trees}. Wadsworth.
#'
#' Klugkist, I., Kato, B., & Hoijtink, H. (2005). Bayesian model selection
#' using encompassing priors. \emph{Statistica Neerlandica}, 59(1), 57-69.
#'
#' Vehtari, A., Gelman, A., & Gabry, J. (2017). Practical Bayesian model
#' evaluation using leave-one-out cross-validation and WAIC.
#' \emph{Statistics and Computing}, 27(5), 1413-1432.
#'
#' @seealso \code{\link{ob_categorical_orbe}} for categorical features,
#'   \code{\link{ob_numerical_ir}} for isotonic regression binning and
#'   \code{\link{ob_numerical_mdlp}} for entropy-based binning.
#'
#' @examples
#' set.seed(123)
#' feature <- rnorm(2000)
#' target <- rbinom(2000, 1, plogis(-2 + 0.8 * feature))
#'
#' fit <- ob_numerical_orbe(feature, target)
#'
#' # Bins, posterior-mean WoE and its credible interval
#' data.frame(
#'   bin = fit$bin, count = fit$count,
#'   woe = round(fit$woe, 3),
#'   lower = round(fit$woe_lower, 3),
#'   upper = round(fit$woe_upper, 3)
#' )
#'
#' # Score of the best partition for each number of bins
#' round(fit$log_score_by_bins, 1)
#' fit$monotonic_trend
#'
#' # Fewer bins: the evidence with a cost per bin
#' fit_ev <- ob_numerical_orbe(feature, target,
#'   criterion = "evidence", bin_penalty = 2
#' )
#' length(fit_ev$bin)
#'
#' # A non-monotone relationship
#' target2 <- rbinom(2000, 1, plogis(-1 - feature^2))
#' fit2 <- ob_numerical_orbe(feature, target2, monotonic_trend = "peak")
#' round(fit2$woe, 3)
#'
#' @export
ob_numerical_orbe <- function(feature, target, min_bins = 2, max_bins = 10,
                              bin_cutoff = 0.05, max_n_prebins = 200,
                              monotonic_trend = "auto", prior_strength = 1,
                              credible_level = 0.95, bin_penalty = 0,
                              criterion = "predictive", se_rule = 0) {
  # Type validation and coercion
  if (!is.numeric(feature)) {
    warning("Feature converted to numeric for processing.")
    feature <- as.numeric(feature)
  }
  target <- .ob_integer_target(target)
  if (!is.character(criterion) || length(criterion) != 1L || is.na(criterion)) {
    stop("'criterion' must be \"predictive\" or \"evidence\".")
  }

  if (length(feature) != length(target)) {
    stop("Length of 'feature' and 'target' must match.")
  }

  .Call("_OptimalBinningWoE_optimal_binning_numerical_orbe",
    target,
    feature,
    as.integer(min_bins),
    as.integer(max_bins),
    as.numeric(bin_cutoff),
    as.integer(max_n_prebins),
    as.character(monotonic_trend),
    as.numeric(prior_strength),
    as.numeric(credible_level),
    as.numeric(bin_penalty),
    as.character(criterion),
    as.numeric(se_rule),
    PACKAGE = "OptimalBinningWoE"
  )
}
