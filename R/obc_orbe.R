#' Optimal Binning for Categorical Variables using Order-Restricted Bayesian Evidence
#'
#' Groups the categories of a feature by a Bayesian score of a constant event
#' rate per group, the leave-one-out predictive score of the Beta-Binomial
#' model (default) or its evidence, searched by dynamic programming over
#' groupings contiguous in the order of the observed event rates. Reports
#' posterior-mean WoE with credible intervals.
#'
#' @param feature A character vector or factor representing the categorical
#'   predictor variable. Missing values (\code{NA} and the level \code{"NA"})
#'   get a bin of their own (see "Missing values").
#' @param target A binary vector (0/1 or logical) with the same length as
#'   \code{feature}. Missing values are an error.
#' @param min_bins Minimum number of bins (default: 2). It takes precedence
#'   over \code{bin_cutoff}: when no grouping into \code{min_bins} bins (or
#'   one bin per atom, if there are fewer atoms) satisfies \code{bin_cutoff},
#'   the fit is redone with exactly that many bins at the largest number of
#'   rows per bin that admits them. A feature with at least \code{min_bins}
#'   categories among the non-missing rows therefore gets at least
#'   \code{min_bins} bins (up to the number of atoms, see
#'   \code{max_n_prebins}). With \code{min_bins = 1} nothing is relaxed; a
#'   single bin is returned when the score does not support any split, which
#'   under the predictive score is rare for a feature with many categories.
#' @param max_bins Maximum number of bins (default: 10). The number of bins is
#'   selected by the score between \code{min_bins} and \code{max_bins}.
#' @param bin_cutoff Minimum fraction of the non-missing rows in a bin, in
#'   \eqn{[0, 1)} (default: 0.05). It is a constraint of the optimization
#'   unless \code{min_bins} bins cannot meet it; then it is lowered as
#'   described under \code{min_bins}, and the bins may hold fewer rows. With
#'   \code{bin_cutoff = 0} rare categories are merged only by the score.
#' @param max_n_prebins Maximum number of atoms, the candidate units the bins
#'   are built from (default: 200). A feature with at most this many
#'   categories is searched over every boundary between categories in the
#'   order of their observed event rates. Above it, categories adjacent in
#'   that order are grouped into atoms of about equal frequency. A category
#'   holding most of the rows can absorb its neighbors, so groups are then
#'   split until there are at least \code{min_bins} atoms.
#'   Values above 1000 are treated as 1000, and the limit is lowered further
#'   when \code{max_bins} is large, to bound memory.
#' @param bin_separator String placed between the categories of a merged bin
#'   in its label (default: \code{"\%;\%"}). A warning is issued when it
#'   occurs inside a category name.
#' @param prior_strength Strength of the Beta prior of the group event rates,
#'   in pseudo-events of the minority class (default: 1): \eqn{\min(a, b)}
#'   equals \code{prior_strength}, with mean \eqn{\pi_0}. Its prior standard
#'   deviation on the WoE scale is between 1.28 and 1.81 for the default,
#'   whatever \eqn{\pi_0}. Larger values shrink rare categories more strongly
#'   toward the overall event rate.
#' @param credible_level Probability content of the WoE credible intervals, in
#'   \eqn{(0, 1)} (default: 0.95).
#' @param bin_penalty Additional cost of each bin beyond the first, in units
#'   of the log score, at most 1e6 (default: 0). Positive values give fewer
#'   bins.
#' @param criterion Score of a grouping: \code{"predictive"} (default), the
#'   leave-one-out log predictive probability of the rows, or
#'   \code{"evidence"}, its log marginal likelihood plus the log prior of the
#'   grouping (see \code{partition_prior}). The predictive score behaves like
#'   AIC: it favors out-of-sample accuracy and keeps more groups. The evidence
#'   returns a single group for a feature unrelated to the target with high
#'   probability (with \code{min_bins = 1}). The categories are ordered by
#'   their observed rates on the same rows that are scored, and only the
#'   evidence charges for that choice, so with many categories and no signal
#'   the predictive score forms spurious groups:
#'   \code{criterion = "evidence"} is the choice to test whether a feature
#'   has any signal. With the evidence, \code{bin_cutoff = 0},
#'   \code{min_bins = 1} and at most \code{max_n_prebins} categories, its
#'   best grouping is found over all groupings of the categories (see
#'   Details).
#' @param se_rule Tolerance of the selection of the number of bins under
#'   \code{criterion = "predictive"}, in standard errors, in
#'   \eqn{[0, 10^6]} (default: 0, the best score). Among the groupings whose
#'   score is within \code{se_rule} standard errors of the best score, the
#'   one with the fewest bins is returned; \code{se_rule = 1} is the
#'   one-standard-error rule. Ignored by the evidence. See Details.
#' @param partition_prior Prior over the groupings, used with
#'   \code{criterion = "evidence"}: \code{"bins"} (default) gives a grouping
#'   into \eqn{k} groups a prior weight inversely proportional to the number
#'   of groupings of the categories into at most \eqn{k} groups;
#'   \code{"uniform"} makes every grouping equally likely, which favors more
#'   groups. See Details.
#'
#' @return A list with one element per bin in the vectors below, in increasing
#'   order of WoE:
#' \describe{
#'   \item{id}{Bin identifiers (1-based).}
#'   \item{bin}{Bin labels: the categories joined by \code{bin_separator}.}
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
#'   \item{total_iv}{Sum of \code{iv}.}
#'   \item{total_iv_corrected}{Plug-in IV of the bins,
#'     \eqn{\sum_i (p_i - q_i) \log(p_i / q_i)} with the observed shares,
#'     minus its second-order sampling bias for fixed bins, floored at zero.
#'     When a bin has no events or no non-events, 1/2 is added to every count
#'     first. The bias from choosing the groups on the same data is not
#'     removed. See \code{\link{ob_numerical_orbe}}.}
#'   \item{log_score}{Score of the grouping returned, including the prior over
#'     groupings under the evidence.}
#'   \item{log_score_by_bins}{Score of the best grouping with
#'     \eqn{1, 2, \ldots} bins; \code{NA} where no grouping is feasible and,
#'     when \code{min_bins} lowers the minimum bin size, above the number of
#'     bins returned; the other entries are then the scores at the lowered
#'     size.}
#'   \item{criterion}{The criterion used.}
#'   \item{order_probability}{Posterior probability that the event rates of
#'     the bins are in the reported order. The order is taken from the same
#'     data, so it is a description of the fit, not a test.}
#'   \item{converged}{Always \code{TRUE}.}
#'   \item{iterations}{Number of bin counts evaluated.}
#' }
#'
#' @details
#' \strong{Model.} The event rates of the groups are independent
#' \eqn{\mathrm{Beta}(a, b)} with mean equal to the overall event rate
#' \eqn{\pi_0} and \eqn{\min(a, b)} equal to \code{prior_strength}. For a
#' group with \eqn{n_i} rows and \eqn{e_i} events, write \eqn{A_i = a + e_i}
#' and \eqn{B_i = b + n_i - e_i}.
#'
#' \strong{Prior over groupings.} Let \eqn{u} be the number of categories
#' of the non-missing rows, and
#' \eqn{M_k = \sum_{j=1}^{k} S(u, j)} the number of groupings of the
#' categories into at most \eqn{k} groups, where \eqn{S(u, j)} is the
#' Stirling number of the second kind. With \code{partition_prior = "bins"} a
#' grouping into \eqn{k} groups has prior weight proportional to
#' \eqn{1 / M_k}. The count is over all groupings of the categories, not only
#' those contiguous in the order of the observed rates and not only those of
#' the atoms pooled above \code{max_n_prebins}, because both the order and the
#' pooling are chosen from the data. With \eqn{u} categories the second group
#' costs \eqn{(u - 1)\log 2}, so a feature with many categories needs
#' stronger evidence before it is split.
#' With \code{"uniform"} every grouping has the same weight.
#'
#' \strong{Criterion.} A grouping is scored by \eqn{\sum_i f(n_i, e_i)} minus
#' \code{bin_penalty} for each group beyond the first and, for the evidence,
#' minus \eqn{\log M_k} under \code{partition_prior = "bins"}. With
#' \code{criterion = "predictive"}, \eqn{f} is the leave-one-out log
#' predictive probability of the rows of the group,
#' \deqn{f(n_i, e_i) = e_i \log\frac{A_i - 1}{A_i + B_i - 1} +
#'   (n_i - e_i) \log\frac{B_i - 1}{A_i + B_i - 1} ,}
#' and with \code{criterion = "evidence"} it is the log marginal likelihood
#' \deqn{f(n_i, e_i) = \log \frac{B(A_i, B_i)}{B(a, b)} .}
#' Both scores fall when a group is split into groups with equal observed
#' event rates: by about one unit for the predictive score, as in AIC, and by
#' an amount that grows as \eqn{\frac{1}{2}\log n_i} for the evidence, as in
#' BIC, which therefore returns fewer groups in large samples. The grouping is
#' chosen among many candidates; with the evidence the prior over groupings
#' accounts for them, and with the predictive score a positive
#' \code{se_rule} limits the extra groups. With the evidence
#' \code{bin_penalty} multiplies the prior weight of a grouping by
#' \eqn{e^{-\mathrm{penalty}}} for each additional group; with the
#' predictive score it is a cost per group.
#'
#' \strong{Selection.} Let \eqn{S_K} be the score of the best grouping with
#' \eqn{K} bins and \eqn{K^*} the number of bins with the largest score
#' between \code{min_bins} and \code{max_bins}. The grouping with \eqn{K^*}
#' bins is returned by the evidence and by the predictive score with the
#' default \code{se_rule = 0}. With
#' \code{criterion = "predictive"} the score is, apart from the bin penalty,
#' a sum over the rows, so the difference between the scores of two groupings
#' is a sum of row-wise differences \eqn{d_1, \ldots, d_N} with standard
#' error \eqn{\sqrt{N}\, \mathrm{sd}(d)} (Vehtari et al., 2017). The
#' grouping returned is the one with the smallest \eqn{K \ge}
#' \code{min_bins} such that
#' \deqn{S_K \ge S_{K^*} - \mathtt{se\_rule} \times
#'   \mathrm{se}(S_K - S_{K^*}) ,}
#' the one-standard-error rule of Breiman et al. (1984) for
#' \code{se_rule = 1}: groupings whose scores differ by less than the
#' sampling error of the difference are treated as equally good, and the
#' simplest one is kept. \code{log_score} is the score of the grouping
#' returned, which can be below \code{max(log_score_by_bins)}. The standard
#' error is large in small samples, where the rule merges more categories,
#' and it ignores that both groupings are chosen from the same data.
#'
#' \strong{Minimum number of bins.} \code{bin_cutoff} gives a minimum of
#' \eqn{m} rows per bin, its product with \eqn{N} rounded up. Let \eqn{k_t}
#' be the smaller of \code{min_bins} and the number of atoms. When no
#' grouping into \eqn{k_t} bins has at least \eqn{m} rows per bin, the fit
#' is redone with exactly \eqn{k_t} bins and the largest minimum
#' \eqn{m' < m} that admits them, found by bisection (lowering the minimum
#' only adds candidate groups). Fixing the number of bins keeps the bins
#' below \code{bin_cutoff} to those \code{min_bins} needs. A category below
#' \code{bin_cutoff} can thus keep a bin of its own: with two categories and
#' \code{min_bins = 2} there are always two bins. Through
#' \code{\link{obwoe}()}, bins below \code{bin_cutoff} are flagged in the
#' summary (\code{n_bins_below_cutoff}, \code{constraints_met}).
#'
#' \strong{Search.} Categories are ordered by their observed event rate
#' \eqn{e/n}. Ties are broken by count and then by name, compared byte by
#' byte, so the result does not depend on the row order or the locale. The
#' engine then finds, by dynamic programming, the grouping into bins
#' contiguous in that order that maximizes the score, subject to
#' \code{bin_cutoff} and the limits on the number of bins. The groups are
#' returned in increasing order of posterior WoE. The evidence is a convex
#' function of the event and non-event counts of a group and the prior
#' weight of a grouping does not increase with the number of groups, so the
#' best of all groupings of the categories into at most \code{max_bins}
#' groups is contiguous in the order of the observed rates (categories with
#' equal rates together). Hence, with \code{criterion = "evidence"},
#' \code{bin_cutoff = 0}, \code{min_bins = 1} and each category an atom of
#' its own (see \code{max_n_prebins}), the search is exact over all
#' groupings.
#' Otherwise (a positive \code{bin_cutoff}, a binding \code{min_bins}, or the
#' predictive score, which is not convex) it is exact among groupings
#' contiguous in that order, and a grouping that is not contiguous can score
#' higher.
#'
#' \strong{Rare categories.} Merging two groups changes the score by
#' \eqn{f(n_g + n_h, e_g + e_h) - f(n_g, e_g) - f(n_h, e_h)}. Under the
#' evidence a category with few rows rarely raises the score as a group of
#' its own, so with \code{bin_cutoff = 0} it is merged by the score, not by a
#' frequency threshold. The predictive score usually merges a category of one
#' row, which it predicts from the prior, but two or more rows with an extreme
#' rate can score higher alone. With the predictive score, a positive
#' \code{se_rule} merges further when the loss in score is within the
#' tolerance.
#'
#' \strong{WoE.} As in \code{\link{ob_numerical_orbe}},
#' \deqn{\mathrm{WoE}_i = \psi(A_i) - \psi(B_i) - \log\frac{\pi_0}{1 - \pi_0},}
#' with posterior variance \eqn{\psi'(A_i) + \psi'(B_i)}. The credible
#' intervals are conditional on the selected bins.
#'
#' @references
#' \enc{Boullé}{Boulle}, M. (2005). A Bayes optimal approach for partitioning
#' the values of categorical attributes. \emph{Journal of Machine Learning
#' Research}, 6, 1431-1452.
#'
#' Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984).
#' \emph{Classification and regression trees}. Wadsworth.
#'
#' Geisser, S., & Eddy, W. F. (1979). A predictive approach to model
#' selection. \emph{Journal of the American Statistical Association},
#' 74(365), 153-160.
#'
#' Vehtari, A., Gelman, A., & Gabry, J. (2017). Practical Bayesian model
#' evaluation using leave-one-out cross-validation and WAIC.
#' \emph{Statistics and Computing}, 27(5), 1413-1432.
#'
#' @seealso \code{\link{ob_numerical_orbe}} for numerical features and
#'   \code{\link{ob_categorical_dp}} for dynamic programming on the
#'   Information Value.
#'
#' @examples
#' set.seed(123)
#' levels <- c(paste0("region_", 1:8), "rare_a", "rare_b")
#' prob <- c(rep(0.1, 8), 0.01, 0.01)
#' feature <- sample(levels, 3000, replace = TRUE, prob = prob)
#' rate <- c(0.05, 0.06, 0.10, 0.11, 0.20, 0.21, 0.35, 0.36, 0.15, 0.15)
#' target <- rbinom(3000, 1, rate[match(feature, levels)])
#'
#' # bin_cutoff = 0 leaves the rare categories to the score
#' fit <- ob_categorical_orbe(feature, target, bin_cutoff = 0)
#'
#' data.frame(
#'   bin = fit$bin, count = fit$count,
#'   woe = round(fit$woe, 3),
#'   lower = round(fit$woe_lower, 3),
#'   upper = round(fit$woe_upper, 3)
#' )
#'
#' # The evidence and the one-standard-error rule merge more groups
#' fit_e <- ob_categorical_orbe(feature, target,
#'   bin_cutoff = 0, criterion = "evidence"
#' )
#' length(fit_e$bin)
#' length(ob_categorical_orbe(feature, target, bin_cutoff = 0, se_rule = 1)$bin)
#'
#' @template engine-na-cat
#' @export
ob_categorical_orbe <- function(feature, target, min_bins = 2, max_bins = 10,
                                bin_cutoff = 0.05, max_n_prebins = 200,
                                bin_separator = "%;%", prior_strength = 1,
                                credible_level = 0.95, bin_penalty = 0,
                                criterion = "predictive", se_rule = 0,
                                partition_prior = "bins") {
  # Input preprocessing
  if (!is.character(feature)) {
    feature <- as.character(feature)
  }
  target <- .ob_integer_target(target)
  if (!is.character(criterion) || length(criterion) != 1L || is.na(criterion)) {
    stop("'criterion' must be \"evidence\" or \"predictive\".")
  }
  if (!is.character(partition_prior) || length(partition_prior) != 1L ||
    is.na(partition_prior)) {
    stop("'partition_prior' must be \"bins\" or \"uniform\".")
  }

  # Missing values get a trailing bin of their own (.ob_engine_na_bin()).
  if (.ob_engine_has_na(feature, "categorical")) {
    return(.ob_engine_na_bin(ob_categorical_orbe, environment(), "categorical"))
  }

  .Call("_OptimalBinningWoE_optimal_binning_categorical_orbe",
    target,
    feature,
    as.integer(min_bins),
    as.integer(max_bins),
    as.numeric(bin_cutoff),
    as.integer(max_n_prebins),
    as.character(bin_separator),
    as.numeric(prior_strength),
    as.numeric(credible_level),
    as.numeric(bin_penalty),
    as.character(criterion),
    as.numeric(se_rule),
    as.character(partition_prior),
    PACKAGE = "OptimalBinningWoE"
  )
}
