#' Optimal Binning for Numerical Variables using Order-Restricted Bayesian Evidence
#'
#' Chooses the cutpoints and the number of bins by a Bayesian score of a
#' piecewise-constant event rate: the leave-one-out predictive score of the
#' Beta-Binomial model (default) or its evidence. A dynamic program maximizes
#' the score exactly for each number of bins, with the shape of the Weight of
#' Evidence (monotone, peak or valley) as a constraint of the search. Reports
#' posterior-mean WoE with credible intervals.
#'
#' @param feature A numeric vector representing the continuous predictor variable.
#'   Missing values (\code{NA}/\code{NaN}) get a bin of their own (see
#'   "Missing values"); \code{-Inf} and \code{+Inf} fall in the first and last
#'   bin and never become a cutpoint.
#' @param target A binary vector (0/1 or logical) with the same length as
#'   \code{feature}. Missing values are an error.
#' @param min_bins Minimum number of bins (default: 2). When no partition
#'   into \code{min_bins} bins (or one bin per atom, if there are fewer
#'   atoms) satisfies the shape and \code{bin_cutoff}, the minimum bin size
#'   is lowered: the fit is redone with the most bins, up to \code{min_bins},
#'   that the shape admits at any size, at the largest number of rows per bin
#'   that admits them. The shape takes precedence over \code{min_bins} above
#'   two bins (a rate that rises and falls over three values gives two bins
#'   under \code{"auto"}). When the shape admits no split at all (two values
#'   with equal posterior WoE, or a fixed direction against the data), two
#'   bins are returned without a shape, \code{monotonic_trend} is
#'   \code{"none"} and a warning is issued. A feature with at least two atoms
#'   therefore gets at least two bins when \code{min_bins >= 2}; the atoms are
#'   the distinct finite values, \code{-Inf} counted with the smallest finite
#'   value, grouped above \code{max_n_prebins}. With \code{min_bins = 1}
#'   nothing is relaxed; a single bin is returned when the score does not
#'   support any cut, which under the predictive score happens for a minority
#'   of features unrelated to the target.
#' @param max_bins Maximum number of bins (default: 10). The number of bins is
#'   selected by the score between \code{min_bins} and \code{max_bins}. When
#'   the event rate changes smoothly with the feature, the score of either
#'   criterion can keep rising with the sample size, up to \code{max_bins}; a
#'   positive \code{bin_penalty} gives fewer bins.
#' @param bin_cutoff Minimum fraction of the non-missing rows in a bin, in
#'   \eqn{[0, 1)} (default: 0.05). It is a constraint of the optimization
#'   unless \code{min_bins} bins cannot meet it; then it is lowered as
#'   described under \code{min_bins}, and the bins may hold fewer rows.
#' @param max_n_prebins Maximum number of atoms, the candidate units the bins
#'   are built from (default: 200). A feature with at most this many distinct
#'   values is searched over every boundary between distinct values. Above it,
#'   adjacent distinct values are grouped into atoms of about equal frequency,
#'   which restricts the candidate cutpoints. A value holding most of the
#'   rows can absorb its neighbors, so groups are then split until there are
#'   at least \code{min_bins} atoms. Values above 1000 are
#'   treated as 1000, and the limit is lowered further when \code{max_bins} is
#'   large, to bound memory.
#' @param monotonic_trend Shape of the WoE across bins: \code{"auto"}
#'   (default; monotone, ascending or descending, whichever the data
#'   support), \code{"auto_unimodal"} (ascending, descending, peak or valley,
#'   whichever the data support), \code{"ascending"}, \code{"descending"},
#'   \code{"peak"} (increasing then decreasing), \code{"valley"} (decreasing
#'   then increasing) or \code{"none"}. \code{"auto"} never returns a peak or
#'   a valley. A peak or a valley may have an empty side, so it includes the
#'   monotone shapes. Use \code{"auto_unimodal"} with
#'   \code{criterion = "evidence"}: the predictive score has no charge for
#'   the turn, so with four candidate shapes it tends to add one. The shape
#'   is kept when it allows fewer bins than \code{min_bins}, except that two
#'   bins without a shape are returned, with a warning, when it admits no
#'   split (see \code{min_bins}). A fit with a single bin, or with two bins
#'   for that reason, reports \code{"none"}. See Details.
#' @param prior_strength Strength of the Beta prior of the bin event rates,
#'   in pseudo-events of the minority class (default: 1): \eqn{\min(a, b)}
#'   equals \code{prior_strength} \eqn{= s}, with mean \eqn{\pi_0}. On the
#'   WoE scale its prior standard deviation lies between
#'   \eqn{\sqrt{\psi'(s)}} and \eqn{\sqrt{2\psi'(s)}} for every
#'   \eqn{\pi_0} (1.28 to 1.81 for the default \eqn{s = 1}), where
#'   \eqn{\psi'} is the trigamma function. Larger values shrink the WoE of
#'   small bins more strongly toward zero.
#' @param credible_level Probability content of the WoE credible intervals, in
#'   \eqn{(0, 1)} (default: 0.95).
#' @param bin_penalty Additional cost of each bin beyond the first, in units
#'   of the log score, at most 1e6 (default: 0). Positive values give fewer
#'   bins.
#' @param criterion Score of a partition: \code{"predictive"} (default), the
#'   leave-one-out log predictive probability of the rows, or
#'   \code{"evidence"}, its log marginal likelihood plus the log prior of the
#'   partition (see \code{partition_prior}). The predictive score behaves
#'   like AIC: it favors out-of-sample accuracy, uses more bins, and does not
#'   settle on the bins of constant event rate as the sample grows. The
#'   evidence returns a single bin for a feature unrelated to the target with
#'   high probability (with \code{min_bins = 1}) and, under the conditions in
#'   Details, recovers the bins of constant event rate with probability
#'   tending to one; in small samples it keeps fewer bins.
#' @param se_rule Tolerance of the selection of the number of bins under
#'   \code{criterion = "predictive"}, in standard errors, in
#'   \eqn{[0, 10^6]} (default: 0, the best score). The partition with the
#'   fewest bins among those whose score is within \code{se_rule} standard
#'   errors of the best score is returned; \code{se_rule = 1} is the
#'   one-standard-error rule. Ignored by the evidence. See Details.
#' @param partition_prior Prior over the partitions, used with
#'   \code{criterion = "evidence"}: \code{"bins"} (default) gives a partition
#'   with \eqn{k} bins a prior weight inversely proportional to the number of
#'   partitions of the atoms into at most \eqn{k} bins, which makes the
#'   numbers of bins about equally likely a priori when they are small
#'   relative to the number of atoms, and charges for the many candidate
#'   cutpoints; \code{"uniform"} makes every partition equally
#'   likely, which favors more bins. See Details.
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
#'   \item{log_score}{Score of the selected partition, including the prior
#'     over partitions and the order term under the evidence.}
#'   \item{log_score_by_bins}{Score of the best partition with
#'     \eqn{1, 2, \ldots} bins under the selected shape; \code{NA} where no
#'     partition is feasible and, when \code{min_bins} lowers the minimum bin
#'     size, above the number of bins returned; the other entries are then
#'     the scores at the lowered size.}
#'   \item{criterion}{The criterion used.}
#'   \item{monotonic_trend}{Shape of the selected model; \code{"none"} for a
#'     single bin and for two bins returned without a shape (see
#'     \code{min_bins}).}
#'   \item{order_probability}{Posterior probability that the bin event rates
#'     follow the selected shape. The bins and the shape are chosen from the
#'     same data, so it describes the fit and is not a test.}
#'   \item{converged}{Always \code{TRUE}.}
#'   \item{iterations}{Number of bin counts evaluated.}
#' }
#'
#' @details
#' \strong{Model.} Let bin \eqn{i} hold \eqn{n_i} rows and \eqn{e_i} events,
#' and let \eqn{\pi_0} be the overall event rate. The event rates of the bins
#' are independent \eqn{\mathrm{Beta}(a, b)} with mean \eqn{\pi_0} and
#' \eqn{\min(a, b) = s}, \code{prior_strength}; this is the uniform prior
#' when \eqn{\pi_0 = 0.5} and \eqn{s = 1}. The prior counts
#' \eqn{a + b = s / \min(\pi_0, 1 - \pi_0)} rows, but the WoE has prior
#' variance \eqn{\psi'(a) + \psi'(b)}, between \eqn{\psi'(s)} and
#' \eqn{2\psi'(s)} whatever \eqn{\pi_0}, so its spread on the WoE scale
#' changes little with the prevalence. Write \eqn{A_i = a + e_i} and
#' \eqn{B_i = b + n_i - e_i}.
#'
#' \strong{Prior over partitions.} Let \eqn{u} be the number of atoms and
#' \eqn{M_k = \sum_{j=1}^{k} \binom{u - 1}{j - 1}} the number of partitions
#' of the atoms into at most \eqn{k} bins. With \code{partition_prior =
#' "bins"} a partition with \eqn{k} bins has prior weight proportional to
#' \eqn{1 / M_k}. The weight decreases with \eqn{k}, the induced prior on the
#' number of bins is close to uniform when \eqn{k} is small relative to
#' \eqn{u}. When \eqn{k} is small relative to \eqn{u}, the \eqn{k}-th bin
#' costs about \eqn{\log((u - k + 1)/(k - 1))}, which accounts for the number
#' of candidate cutpoints, similar to MODL (\enc{Boullé}{Boulle}, 2006). With
#' \code{"uniform"} every partition has the same weight; a feature unrelated
#' to the target is then often split, more so when events are rare.
#'
#' \strong{Criterion.} A partition is scored by \eqn{\sum_i f(n_i, e_i)}
#' minus \code{bin_penalty} for each bin beyond the first and, for the
#' evidence, minus \eqn{\log M_k} under \code{partition_prior = "bins"}. With
#' \code{criterion = "predictive"}, \eqn{f} is the leave-one-out log
#' predictive probability of the rows of the bin, each row predicted from the
#' posterior given the other rows of its bin:
#' \deqn{f(n_i, e_i) = e_i \log\frac{A_i - 1}{A_i + B_i - 1} +
#'   (n_i - e_i) \log\frac{B_i - 1}{A_i + B_i - 1} .}
#' With \code{criterion = "evidence"}, \eqn{f} is the log marginal likelihood
#' \deqn{f(n_i, e_i) = \log \frac{B(A_i, B_i)}{B(a, b)} .}
#' Both scores fall when a bin is split into bins with equal observed event
#' rates: by about one unit for the predictive score, as in AIC, and for the
#' evidence by about \eqn{\frac{1}{2}\log(m/s)} plus a constant, where
#' \eqn{m} is the number of minority-class rows of the bin, as in BIC. The
#' evidence therefore returns fewer bins in large samples. Let the
#' true bins be the coarsest partition of the distinct values into runs of
#' constant event rate (rates 0.1, 0.3, 0.1 give three bins). With a fixed
#' set of distinct values, a number of true bins between \code{min_bins} and
#' \code{max_bins}, a shape that the true event rates satisfy strictly and a
#' \code{bin_cutoff} below the smallest true bin share, the evidence selects
#' the true bins with probability tending to one as \eqn{N \to \infty}; the
#' predictive score keeps a positive probability of extra bins. With a
#' continuous feature the event rate is rarely piecewise constant, and both
#' scores use more bins as the sample grows. The cutpoints are chosen among
#' many candidates; with the evidence the prior over partitions accounts for
#' them, and with the predictive score a positive \code{se_rule} limits the
#' extra bins.
#' With the evidence \code{bin_penalty} multiplies the prior weight of a
#' partition by \eqn{e^{-\mathrm{penalty}}} for each additional bin; with
#' the predictive score it is a cost per bin with no prior interpretation.
#'
#' \strong{Optimization.} For each number of bins \eqn{K}, a dynamic program
#' finds the partition into contiguous bins that maximizes the additive score
#' \eqn{\sum_i f(n_i, e_i)} subject to \code{bin_cutoff} and the shape. The
#' prior over partitions depends on a partition only through \eqn{K}, so it
#' is added to the best score of each size and the search stays exact. The
#' state of the dynamic program is the last bin of a partial partition, and a
#' bin may follow another only when its posterior WoE respects the shape, so
#' the reported WoE satisfies the shape strictly, except for the two bins
#' without a shape that \code{min_bins} can require (see Minimum number of
#' bins), whose WoE can tie or go against it. The search is exact over the
#' atoms and takes \eqn{O(K u^2 \log u)} time for \eqn{u} atoms.
#'
#' \strong{Order restriction.} With \code{criterion = "evidence"}, restricting
#' \eqn{K} exchangeable rates to an order multiplies the marginal likelihood
#' by the ratio of the posterior to the prior probability of that order
#' (Klugkist et al., 2005). The prior probability is \eqn{1/K!} for a given
#' monotone direction and \eqn{2^{K-1}/K!} for a peak or a valley. With
#' \code{"auto"} (two shapes) or \code{"auto_unimodal"} (four shapes) each
#' shape has the same prior probability, so for \code{"auto"} the prior
#' probability of the order is \eqn{2/K!}. The logarithm of the ratio is added
#' to the score of the best partition of each size, found by the dynamic
#' program, before the number of bins and the shape are selected; it does not
#' enter the search within a size. A peak includes the monotone orders and
#' has the larger prior probability, so it is selected over a monotone shape
#' only when the data support the turn. The predictive score is not a
#' marginal likelihood, so this term is not added to it; under
#' \code{"auto_unimodal"} the predictive score then prefers a peak or a
#' valley whenever it fits slightly better, so \code{"auto_unimodal"} is
#' meant for the evidence. \code{order_probability} is the posterior
#' probability of the order of the selected bins, reported for both criteria;
#' it is computed after the selection, which separates the rates, so it is
#' high even for a feature unrelated to the target.
#'
#' \strong{Selection.} Let \eqn{S_K} be the score of the best partition with
#' \eqn{K} bins and \eqn{K^*} the
#' number of bins with the largest score between \code{min_bins} and
#' \code{max_bins}. The partition with \eqn{K^*} bins is returned by the
#' evidence and by the predictive score with the default \code{se_rule = 0}.
#' With \code{criterion = "predictive"} and a positive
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
#' \strong{Minimum number of bins.} \code{bin_cutoff} gives a minimum of
#' \eqn{m} rows per bin, its product with \eqn{N} rounded up. Let \eqn{k_t}
#' be the smaller of \code{min_bins} and the number of atoms \eqn{u}. When
#' the selection above returns fewer than \eqn{k_t} bins, let \eqn{k^*} be
#' the largest number of bins, at most \eqn{k_t}, that a candidate shape
#' admits with one row per bin. If \eqn{k^* \ge 2} adds bins, the fit is
#' redone with exactly \eqn{k^*} bins and the largest minimum \eqn{m' < m}
#' that admits them, found by bisection: lowering the minimum only adds
#' candidate bins, so feasibility is monotone in it. Fixing the number of
#' bins keeps the bins below \code{bin_cutoff} to those \code{min_bins}
#' needs. If \eqn{k^* = 1} and \code{min_bins} is at least 2, no shape
#' admits a split (tied posterior WoE, or an \code{"ascending"} or
#' \code{"descending"} trend against the data); the fit is then redone with
#' two bins, no shape and the largest minimum, at most \eqn{m}, that admits
#' them, and a warning is issued. Through \code{\link{obwoe}()}, bins below
#' \code{bin_cutoff} are flagged in the summary (\code{n_bins_below_cutoff},
#' \code{constraints_met}).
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
#' # A feature unrelated to the target gives a single bin under the evidence
#' noise <- runif(2000)
#' fit0 <- ob_numerical_orbe(noise, target, min_bins = 1, criterion = "evidence")
#' length(fit0$bin)
#'
#' # The evidence and the one-standard-error rule keep fewer bins
#' length(ob_numerical_orbe(feature, target, criterion = "evidence")$bin)
#' length(ob_numerical_orbe(feature, target, se_rule = 1)$bin)
#'
#' # A value with less than bin_cutoff of the rows still gets a bin of its own
#' flag <- rep(c(0, 1), c(1950, 50))
#' ob_numerical_orbe(flag, target, bin_cutoff = 0.05)$count
#'
#' # A non-monotone relationship: the evidence chooses among the four shapes
#' target2 <- rbinom(2000, 1, plogis(-1 - feature^2))
#' fit2 <- ob_numerical_orbe(feature, target2,
#'   monotonic_trend = "auto_unimodal", criterion = "evidence"
#' )
#' fit2$monotonic_trend
#' round(fit2$woe, 3)
#'
#' @template engine-na-num
#' @export
ob_numerical_orbe <- function(feature, target, min_bins = 2, max_bins = 10,
                              bin_cutoff = 0.05, max_n_prebins = 200,
                              monotonic_trend = "auto", prior_strength = 1,
                              credible_level = 0.95, bin_penalty = 0,
                              criterion = "predictive", se_rule = 0,
                              partition_prior = "bins") {
  # Type validation and coercion
  if (!is.numeric(feature)) {
    warning("Feature converted to numeric for processing.")
    feature <- as.numeric(feature)
  }
  target <- .ob_integer_target(target)
  if (!is.character(criterion) || length(criterion) != 1L || is.na(criterion)) {
    stop("'criterion' must be \"evidence\" or \"predictive\".")
  }
  if (!is.character(partition_prior) || length(partition_prior) != 1L ||
    is.na(partition_prior)) {
    stop("'partition_prior' must be \"bins\" or \"uniform\".")
  }

  if (length(feature) != length(target)) {
    stop("Length of 'feature' and 'target' must match.")
  }

  # Missing values get a trailing bin of their own (.ob_engine_na_bin()).
  if (.ob_engine_has_na(feature, "numerical")) {
    return(.ob_engine_na_bin(ob_numerical_orbe, environment(), "numerical"))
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
    as.character(partition_prior),
    PACKAGE = "OptimalBinningWoE"
  )
}
