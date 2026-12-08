#' @title Unified Optimal Binning and Weight of Evidence Transformation
#'
#' @description
#' Master interface for optimal discretization and Weight of Evidence (WoE)
#' computation across numerical and categorical predictors. This function serves
#' as the primary entry point for the \strong{OptimalBinningWoE} package, providing
#' automatic feature type detection, a default algorithm chosen from the target
#' type (\code{"auto"}), and unified output structures for seamless integration
#' into credit scoring and predictive modeling workflows.
#'
#' @param data A \code{data.frame} containing the predictor variables (features)
#'   and the response variable (target). All features to be binned must be present
#'   in this data frame. The data frame should not contain list-columns.
#' @param target Character string specifying the column name of the response
#'   variable. Accepted codings:
#'   \itemize{
#'     \item numeric \code{0}/\code{1}: binary, \code{1} is the event
#'       (\code{event_level} has no effect);
#'     \item numeric \code{0, 1, ..., K-1} with \eqn{K \ge 3}: multinomial;
#'     \item factor, character or logical with two distinct values: binary,
#'       the event chosen by \code{event_level}. Factor levels keep their
#'       order (unused levels are dropped), character values are ordered as
#'       \code{sort(unique(target))} (the order \code{factor()} uses, which
#'       follows the collation of the current locale), and logical values are
#'       ordered \code{FALSE}, \code{TRUE};
#'     \item factor or character with three or more distinct values:
#'       multinomial, coded \code{0, ..., K-1} in level order.
#'   }
#'   Any other numeric coding (for example \code{1}/\code{2}, \code{0}/\code{2}
#'   or non-integer values) is an error, and so are missing values in the
#'   target. For a factor or character target, \code{obwoe()} reports the
#'   event level in a message, which \code{suppressMessages()} silences.
#' @param feature Optional character vector specifying which columns to process.
#'   If \code{NULL} (default), all columns except \code{target} are processed.
#'   A feature whose binning fails (for example one with only missing values,
#'   or one the algorithm does not support) is kept with \code{error = TRUE},
#'   and one warning per call names every such feature and the reason:
#'   \code{"Binning failed for <k> feature(s): <feature> (<reason>), ..."}
#'   (condition class \code{"obwoe_binning_failed"}; the reason for a
#'   feature with only missing values is \code{"all values missing"}).
#' @param min_bins Integer specifying the minimum number of bins. Must satisfy
#'   \eqn{2 \le} \code{min_bins} \eqn{\le} \code{max_bins}. Algorithms may
#'   produce fewer bins if the data has insufficient unique values. Default is 2.
#'
#'   Read as a floor, but it frequently behaves as the binding constraint rather
#'   than a safety net. Several algorithms stop merging as soon as their own
#'   criterion is satisfied, which can be well before \code{max_bins}, so
#'   \code{min_bins} ends up setting the partition. On the German Credit
#'   \code{amount} variable with \code{max_bins = 5}, the default binning
#'   returns two bins and an IV of 0.0016; requesting \code{min_bins = 4}
#'   returns an IV of 0.0824 on the same data and the same algorithm. Raising it
#'   is a legitimate way to ask for a finer partition, and worth trying when a
#'   continuous predictor collapses to two bins under a larger
#'   \code{max_bins}.
#' @param max_bins Integer specifying the maximum number of bins. Controls the
#'   granularity of discretization. Higher values capture more detail but risk
#'   overfitting. Typical values range from 5 to 10 for credit scoring applications.
#'   Default is 7.
#' @param algorithm Character string specifying the binning algorithm.
#'   Use \code{"auto"} (default) for automatic selection based on target type:
#'   \code{"jedi"} for binary targets, \code{"jedi_mwoe"} for multinomial. This is
#'   a fixed rule, not a search: no algorithm is compared or chosen by IV.
#'   \code{"jedi_mwoe"} with a binary target is an error.
#'   See Details for the complete algorithm taxonomy.
#' @param control A list of control parameters created by
#'   \code{\link{control.obwoe}}, or a plain named list of its arguments
#'   (validated by \code{control.obwoe()}). Sets the bin cutoff, pre-binning,
#'   convergence limits and the requested monotonic trend (see "Monotonic
#'   trend and engine arguments" in Details).
#' @param event_level Which of the two ordered values of a factor, character
#'   or logical binary target is the event (coded 1): \code{"second"}
#'   (default) or \code{"first"}. Ignored for numeric \code{0}/\code{1} and
#'   multinomial targets. The tidymodels package \pkg{yardstick} treats the
#'   first level as the event by default; use \code{event_level = "first"} to
#'   match it.
#' @param algorithm_args Named list of further arguments of the engine
#'   function (\code{ob_numerical_<algorithm>()} or
#'   \code{ob_categorical_<algorithm>()}), for example
#'   \code{list(divergence_method = "kl")} with \code{algorithm = "dmiv"}.
#'   Names are checked once per call against the formal arguments of the
#'   engine functions of \code{algorithm}: a name that neither function has is
#'   an error, and a name that only the function of the other feature type has
#'   is dropped for this type. Arguments that \code{obwoe()} sets itself
#'   (\code{feature}, \code{target}, \code{min_bins}, \code{max_bins},
#'   \code{bin_cutoff}, \code{max_n_prebins}, \code{convergence_threshold},
#'   \code{max_iterations}, \code{bin_separator}) are rejected with a pointer
#'   to the argument that sets them. When \code{control$monotonic_trend} is not
#'   \code{"engine"}, setting the engine's shape argument here as well is an
#'   error. Default \code{list()}.
#'
#' @return An S3 object of class \code{"obwoe"} containing:
#' \describe{
#'   \item{\code{results}}{Named list where each element contains the binning
#'     result for a single feature, including:
#'     \describe{
#'       \item{\code{id}}{Bin index, \code{1, ..., J}}
#'       \item{\code{bin}}{Character vector of bin labels: intervals
#'         \code{"(-Inf;7]"}, \code{"(7;10]"}, ..., \code{"(39;+Inf]"} for a
#'         numerical feature, the categories of the bin joined by
#'         \code{bin_separator} for a categorical one,
#'         \code{"special:<value>"} for a special-value bin, and \code{"NA"}
#'         for the missing-value bin}
#'       \item{\code{woe}}{Numeric vector of Weight of Evidence per bin (see
#'         "Weight of evidence and information value" in Details); a bins x
#'         classes matrix for a multinomial target}
#'       \item{\code{iv}}{Information Value contribution per bin, shaped as
#'         \code{woe}}
#'       \item{\code{total_iv}}{Sum of \code{iv} (over bins and classes)}
#'       \item{\code{count}}{Integer vector of observation counts per bin}
#'       \item{\code{count_pos}}{Integer vector of positive (event) counts
#'         per bin (binary target)}
#'       \item{\code{count_neg}}{Integer vector of negative (non-event)
#'         counts per bin (binary target)}
#'       \item{\code{event_rate}}{\code{count_pos / count} (binary target)}
#'       \item{\code{class_counts}, \code{class_rates}}{Bins x classes
#'         matrices of counts and within-bin class shares (multinomial
#'         target)}
#'       \item{\code{woe_engine}, \code{iv_engine}}{WoE and IV per bin as
#'         the engine computed them, \code{NA} in the special-value and
#'         missing-value bins. For
#'         categorical \code{dmiv}, \code{woe_engine} is the engine's log odds
#'         (\code{bin_method = "woe1"}; see "Weight of evidence and
#'         information value" in Details)}
#'       \item{\code{total_iv_engine}}{The engine's total IV: its own
#'         \code{total_iv} when it reports one, otherwise the sum of
#'         \code{iv_engine}}
#'       \item{\code{cutpoints}}{Numeric vector of bin boundaries (numerical
#'         only); the special-value and missing-value bins have no cut
#'         point}
#'       \item{\code{is_na_bin}}{Logical vector, \code{TRUE} only for the
#'         missing-value bin (see "Missing and special values" in Details)}
#'       \item{\code{neutral_na_bin}}{Logical vector, \code{TRUE} only for a
#'         missing-value bin with fewer than \code{min_level_count} rows,
#'         whose WoE and IV are 0}
#'       \item{\code{is_special_bin}}{Logical vector, \code{TRUE} only for
#'         the special-value bins}
#'       \item{\code{special_value}}{Numeric vector, the special code of each
#'         special-value bin and \code{NA} for the other bins}
#'       \item{\code{pooled_levels}}{Character vector of the levels pooled
#'         into \code{other_label} (categorical only; empty when none)}
#'       \item{\code{other_label}}{Label of the pooled level, usually
#'         \code{"(other)"}, or \code{NA} when no level was pooled
#'         (categorical only)}
#'       \item{\code{below_cutoff}}{Logical vector, \code{TRUE} for the
#'         bins holding less than \code{bin_cutoff} of the rows (always
#'         \code{FALSE} for the special-value and missing-value bins; see
#'         "Binning constraints"
#'         in Details)}
#'       \item{\code{n_post_merges}}{Number of bins merged after the search
#'         by \code{control.obwoe(enforce_constraints = TRUE)}; \code{0}
#'         otherwise}
#'       \item{\code{converged}}{Logical indicating algorithm convergence}
#'       \item{\code{iterations}}{Integer count of optimization iterations}
#'     }
#'     Other per-bin fields of an engine (for example \code{woe_se},
#'     \code{woe_lower} and \code{woe_upper} of \code{orbe}, or
#'     \code{divergence} of \code{dmiv}) are kept as the engine returned
#'     them, with \code{NA} for the special-value and missing-value bins.
#'   }
#'   \item{\code{summary}}{Data frame with one row per feature containing:
#'     \code{feature} (name), \code{type} (numerical/categorical),
#'     \code{algorithm} (used), \code{n_bins} (count, the special-value and
#'     missing-value bins included), \code{total_iv} (sum of \code{iv}), \code{converged},
#'     \code{iterations}, \code{error} (logical flag), \code{n_obs} (rows),
#'     \code{n_na} (missing values), \code{na_pct} (share of missing
#'     values, \code{n_na / n_obs}), \code{n_special} (rows holding a
#'     special value), \code{total_iv_engine}, and the
#'     constraint diagnostics \code{min_bin_count}, \code{min_bin_pct}
#'     (the smallest bin other than the special-value and missing-value
#'     bins, as a share of the rows that are neither missing nor special),
#'     \code{n_bins_below_cutoff}, \code{n_empty_cells}, \code{monotonic},
#'     \code{n_monotonic_violations}, \code{n_equal_adjacent},
#'     \code{n_post_merges} and \code{constraints_met} (see "Binning
#'     constraints" in Details; \code{NA} for a feature whose binning
#'     failed)}
#'   \item{\code{target}}{Name of the target column}
#'   \item{\code{target_type}}{Detected type: \code{"binary"} or \code{"multinomial"}}
#'   \item{\code{event_level}}{Label of the event of a binary target (the
#'     factor, character or logical value coded 1, or \code{"1"} for a numeric
#'     0/1 target); \code{NA} for a multinomial target}
#'   \item{\code{target_levels}}{Class labels in code order (\code{0, 1, ...})}
#'   \item{\code{n_features}}{Number of features processed}
#'   \item{\code{algorithm_args}}{The validated \code{algorithm_args}}
#'   \item{\code{call}}{The matched function call for reproducibility}
#' }
#'
#' @details
#' \subsection{Theoretical Foundation}{
#'
#' Weight of Evidence (WoE) transformation is a staple of credit scoring methodology,
#' originating from information theory and the concept of evidential support
#' (Good, 1950; Kullback, 1959). For a bin \eqn{i}, the WoE is defined as:
#'
#' \deqn{WoE_i = \ln\left(\frac{p_i}{n_i}\right) = \ln\left(\frac{N_{i,1}/N_1}{N_{i,0}/N_0}\right)}
#'
#' where:
#' \itemize{
#'   \item \eqn{N_{i,1}} = number of events (target=1) in bin \eqn{i}
#'   \item \eqn{N_{i,0}} = number of non-events (target=0) in bin \eqn{i}
#'   \item \eqn{N_1}, \eqn{N_0} = total events and non-events, respectively
#'   \item \eqn{p_i = N_{i,1}/N_1} = proportion of events in bin \eqn{i}
#'   \item \eqn{n_i = N_{i,0}/N_0} = proportion of non-events in bin \eqn{i}
#' }
#'
#' The Information Value (IV) quantifies the total predictive power of a binning:
#'
#' \deqn{IV = \sum_{i=1}^{k} (p_i - n_i) \times WoE_i = \sum_{i=1}^{k} (p_i - n_i) \times \ln\left(\frac{p_i}{n_i}\right)}
#'
#' where \eqn{k} is the number of bins. IV is the symmetrized
#' Kullback-Leibler divergence (Jeffreys divergence) between the event and
#' non-event distributions. The values \code{obwoe()} reports add a smoothing
#' constant to these shares; see the next section.
#' }
#'
#' \subsection{Weight of evidence and information value}{
#'
#' Every algorithm searches the partition with its own criterion, but the
#' reported WoE and IV follow one convention, computed after the search from
#' the final bins and the data. With \eqn{b_j} events and \eqn{g_j}
#' non-events in bin \eqn{j = 1, \dots, J} (\eqn{J} counts the
#' special-value bins and the missing-value bin when there are any), \eqn{B = \sum_j b_j},
#' \eqn{G = \sum_j g_j} and the smoothing constant
#' \eqn{a} = \code{control.obwoe(woe_smoothing = 0.5)}:
#'
#' \deqn{p_j = \frac{b_j + a}{B + aJ}, \qquad q_j = \frac{g_j + a}{G + aJ},}{
#'   p_j = (b_j + a) / (B + a J),  q_j = (g_j + a) / (G + a J),}
#' \deqn{WoE_j = \ln(p_j / q_j), \qquad IV_j = (p_j - q_j)\, WoE_j,
#'   \qquad \mathrm{total\_iv} = \sum_j IV_j.}{
#'   WoE_j = ln(p_j / q_j),  IV_j = (p_j - q_j) WoE_j,  total_iv = sum_j IV_j.}
#'
#' A positive WoE marks a bin whose event rate is above the overall rate.
#' The event is the target value 1, or the level chosen by
#' \code{event_level}. Counts are recounted from the data, with numerical
#' bins taken as the intervals \eqn{(c_{j-1}, c_j]} of the cut points, as
#' \code{\link{obwoe_apply}} and \code{\link{obwoe_sql}} apply them. With
#' \code{woe_smoothing = 0} the shares are unsmoothed; a bin without events
#' or without non-events then has \code{NA} WoE and IV, \code{total_iv} is
#' \code{NA}, and a warning names the feature.
#'
#' The values each engine computes for itself, under its own smoothing, are
#' kept in \code{woe_engine}, \code{iv_engine} and \code{total_iv_engine}
#' (for \code{orbe}, \code{woe_engine} is the posterior-mean WoE that goes
#' with \code{woe_lower} and \code{woe_upper}). \code{obwoe()} runs
#' numerical \code{dmiv} with \code{bin_method = "woe"} and categorical
#' \code{dmiv} with \code{bin_method = "woe1"}: the categorical engine
#' orders its bins by its own WoE before merging, so \code{bin_method} can
#' change its groups, and \code{"woe1"} keeps the engine's partition. Its
#' \code{woe_engine} is then a log odds; the reported \code{woe} follows the
#' convention above in every case. \code{algorithm_args = list(bin_method = )}
#' overrides the choice.
#'
#' For a multinomial target (\code{jedi_mwoe}), class \eqn{k} is taken as
#' the event and all other classes as non-events, which gives bins x classes
#' matrices \code{woe} and \code{iv}; \code{total_iv} is the sum over bins
#' and classes. \code{jedi_mwoe} requires a target with three or more
#' classes.
#' }
#'
#' \subsection{Algorithm Taxonomy}{
#'
#' The package provides 29 algorithm identifiers (22 numerical and 17
#' categorical implementations). Several engines are named after methods they
#' do not run; the Mechanism column states what the code does, in the
#' vocabulary of the \code{mechanism_numerical} and
#' \code{mechanism_categorical} columns of \code{\link{obwoe_algorithms}},
#' and "exact" marks the searches that find the best contiguous partition of
#' the ordered pre-bins under the engine's own objective. The algorithm
#' reference vignette
#' (\code{vignette("algorithms", package = "OptimalBinningWoE")}) describes
#' each engine.
#'
#' \strong{Universal Algorithms} (both numerical and categorical):
#' \tabular{lll}{
#'   \strong{ID} \tab \strong{Name} \tab \strong{Mechanism} \cr
#'   \code{jedi} \tab JEDI (no entropy is computed) \tab Greedy merging under an IV criterion \cr
#'   \code{jedi_mwoe} \tab JEDI for K > 2 classes \tab Greedy merging under a one-vs-rest IV criterion summed over classes \cr
#'   \code{cm} \tab ChiMerge \tab Statistical merging (chi-square) \cr
#'   \code{dp} \tab Dynamic Programming \tab Exact dynamic programming over levels ordered by event rate (categorical); greedy merging under a WoE criterion, no DP table (numerical) \cr
#'   \code{dmiv} \tab Metric Divergence Measures \tab Divergence-driven merging (nine measures) \cr
#'   \code{fetb} \tab Fisher's Exact Test \tab Statistical merging (Fisher p-value) \cr
#'   \code{mob} \tab Monotonic Optimal Binning \tab Greedy merging under an IV (numerical) or WoE (categorical) criterion \cr
#'   \code{orbe} \tab Order-Restricted Bayesian Evidence \tab Exact Bayesian score maximization (Beta-Binomial evidence or predictive score); selects the number of bins; shape constraint inside the search (numerical) \cr
#'   \code{sketch} \tab Sketching \tab Exact dynamic programming over quantile-sketch candidate cuts (numerical); Count-Min heavy hitters, then greedy IV merging (categorical) \cr
#'   \code{udt} \tab UDT (no tree) \tab Recursive entropy partitioning into candidate cuts, then greedy merging (numerical); Jensen-Shannon divergence-driven merging (categorical)
#' }
#'
#' \strong{Numerical-Only Algorithms}:
#' \tabular{ll}{
#'   \strong{ID} \tab \strong{Mechanism} \cr
#'   \code{bb} \tab Greedy minimum-IV merging (named Branch and Bound; no search tree) \cr
#'   \code{ewb} \tab Distribution-based initialization: equal-width start, then greedy IV merging \cr
#'   \code{fast_mdlp} \tab Recursive entropy partitioning (Fayyad-Irani MDLP) \cr
#'   \code{ir} \tab Isotonic regression (PAVA) on pre-bin event rates \cr
#'   \code{kmb} \tab Distribution-based initialization: evenly spaced centroids, i.e. equal width (named K-Means; no k-means iteration) \cr
#'   \code{ldb} \tab Density-based: cuts at local minima of a kernel density \cr
#'   \code{lpdb} \tab Density-based: cuts at extrema and inflection points of a kernel density (no polynomial is fitted) \cr
#'   \code{mblp} \tab Greedy merging under an IV criterion with monotonicity (named LP; no linear program is solved) \cr
#'   \code{mdlp} \tab Bottom-up merging by an MDL cost \cr
#'   \code{mrblp} \tab Greedy merging under an IV criterion with monotonicity (no likelihood-ratio pre-binning) \cr
#'   \code{oslp} \tab Greedy merging under an IV criterion (named LP; no linear program is solved) \cr
#'   \code{ubsd} \tab Distribution-based initialization: mean and standard-deviation edges, then greedy IV merging
#' }
#'
#' \strong{Categorical-Only Algorithms}:
#' \tabular{ll}{
#'   \strong{ID} \tab \strong{Mechanism} \cr
#'   \code{gmb} \tab Greedy merging under an IV criterion \cr
#'   \code{ivb} \tab Exact dynamic programming over levels ordered by event rate \cr
#'   \code{mba} \tab Greedy merging under an IV criterion \cr
#'   \code{milp} \tab Greedy merging under an IV criterion (named MILP; no integer program is solved) \cr
#'   \code{sab} \tab Exact dynamic programming over levels ordered by shrunk event rate (named simulated annealing; no annealing is run) \cr
#'   \code{sblp} \tab Exact dynamic programming over levels ordered by event rate, with its own smoothing \cr
#'   \code{swb} \tab Divergence-driven merging (Jensen-Shannon; no sliding window)
#' }
#' }
#'
#' \subsection{Automatic Type Detection}{
#'
#' Feature types are detected as follows:
#' \itemize{
#'   \item \strong{Numerical}: \code{numeric} or \code{integer} vectors not of class \code{factor}
#'   \item \strong{Categorical}: \code{character}, \code{factor}, or \code{logical} vectors
#' }
#'
#' When \code{algorithm = "auto"}, the function selects:
#' \itemize{
#'   \item \code{"jedi"} for binary targets (recommended for most use cases)
#'   \item \code{"jedi_mwoe"} for multinomial targets (K > 2 classes)
#' }
#' }
#'
#' \subsection{Missing and special values}{
#'
#' Missing values never reach the binning engine. \code{NA} and \code{NaN},
#' and for categorical features also the level \code{"NA"} (with a warning
#' naming the feature), are set aside, and the engine bins the other rows.
#' When a feature has missing values, they form one more bin, labeled
#' \code{"NA"}, placed last and flagged by \code{is_na_bin}. It is never
#' merged with another bin, its WoE uses the smoothing of
#' \code{control.obwoe(woe_smoothing = )} with the event and non-event
#' totals of all rows, and \code{cutpoints} hold only the interval
#' boundaries. A missing-value bin with fewer rows than
#' \code{control.obwoe(min_level_count = )} (default 20, the threshold that
#' pools rare levels) is too small for an estimate of its own: it keeps its
#' counts, but its WoE and IV are 0, it is flagged by \code{neutral_na_bin},
#' and it adds nothing to \code{total_iv}. The other bins keep the WoE they
#' have with it in \eqn{J}, \eqn{B} and \eqn{G}. \code{min_level_count = 0}
#' turns this off. \code{\link{obwoe_apply}}, \code{\link{obwoe_sql}},
#' \code{\link{step_obwoe}} and \code{\link{obwoe_scorecard}} score missing
#' values with that bin, so a neutral bin scores them at WoE 0. The SQL of \code{obwoe_sql()} reads \code{NULL} as
#' missing; a \code{NaN} stored in a database column is not \code{NULL}
#' (except where the database stores it as \code{NULL}, as SQLite does), so
#' convert it to \code{NULL} before scoring. A feature without missing values
#' at fit time has no such bin; missing values met at scoring time then get
#' \code{na_woe}, with a warning.
#'
#' Special values are codes of a numerical feature that carry a meaning of
#' their own (for example \code{-1} for "not applicable"), declared with
#' \code{control.obwoe(special_values = )}: one numeric vector for every
#' numerical feature, or a named list by feature. Rows whose value equals a
#' declared code (exact equality of doubles) are set aside like missing
#' values, so the engine and its cut points see only the other rows. Each
#' code present in the data gets one bin, labeled \code{"special:<value>"}
#' (the code with the fewest significant digits, 15 to 17, that read back as
#' the identical double),
#' flagged by \code{is_special_bin} and holding the code in
#' \code{special_value}. The special-value bins follow the interval bins in
#' increasing order of their codes and come before the missing-value bin;
#' they are never merged, take part in \eqn{J}, \eqn{B} and \eqn{G} of the
#' WoE and IV, and are left out of the size and monotonicity checks. A
#' special-value bin always gets the WoE estimated from its own rows,
#' however few they are. At
#' scoring time a value equal to the code of a special-value bin goes to that
#' bin before any interval is tried, in \code{obwoe_apply()},
#' \code{step_obwoe()}, \code{obwoe_scorecard()} and \code{obwoe_sql()}
#' (\code{WHEN col = <value>} branches after the \code{IS NULL} branch). A
#' declared code absent from the training data gets no bin, and at scoring
#' time it falls in its interval like any other value. Special values do not
#' apply to categorical features.
#' }
#'
#' \subsection{Rare levels and sample size}{
#'
#' Levels of a categorical feature with fewer than
#' \code{control.obwoe(min_level_count = )} non-missing rows (default 20) are
#' pooled into one level, \code{"(other)"}, before the engine runs, and take
#' part in the search as one level. The result lists them in
#' \code{pooled_levels}; at scoring time they, and levels never seen, go to
#' the bin that holds \code{"(other)"}. When fewer than two distinct levels
#' remain, the feature is reported with one bin (plus the missing-value bin)
#' and a warning. \code{obwoe()} also warns when the events or non-events
#' are fewer than \code{5 * max_bins}, and when a categorical feature has more
#' than \code{max(50, n / 20)} levels.
#' }
#'
#' \subsection{Binning constraints}{
#'
#' After fitting, each feature is checked against the requested bin range,
#' \code{bin_cutoff} and \code{monotonic_trend}. Sizes are shares of the
#' rows the engine binned (neither missing nor special); the special-value
#' and missing-value bins are never merged, so they are left out of every
#' check below except \code{n_empty_cells}, which counts every bin whose
#' WoE is estimated from its rows. Event rates
#' \eqn{b_j / n_j} are compared as exact fractions, and bins without rows are
#' skipped in the rate checks. The summary reports:
#' \itemize{
#'   \item \code{min_bin_count}, \code{min_bin_pct}: rows of the smallest
#'     bin, and their share of the rows the engine binned;
#'   \item \code{n_bins_below_cutoff}: bins holding less than
#'     \code{bin_cutoff} of the rows (flagged per bin in \code{below_cutoff});
#'   \item \code{n_empty_cells}: bins, the special-value and missing-value
#'     bins included,
#'     without events or without non-events (for a multinomial target, bins
#'     where some class has no rows); a neutral missing-value bin
#'     (\code{neutral_na_bin}) has WoE 0 by rule and is not counted;
#'   \item \code{monotonic}: \code{TRUE} when the event rate is weakly
#'     monotone across the bins in cut order (numerical features with a
#'     binary target; \code{NA} otherwise);
#'   \item \code{n_monotonic_violations}: adjacent steps against the overall
#'     direction, which is the direction from the first to the last bin
#'     (ascending when their rates are equal); \code{0} exactly when
#'     \code{monotonic} is \code{TRUE};
#'   \item \code{n_equal_adjacent}: adjacent bins with the same event rate, in
#'     cut order for a numerical feature and in order of event rate for a
#'     categorical one (there, the number of bins minus the number of
#'     distinct rates); \code{NA} for a multinomial target;
#'   \item \code{n_post_merges}: bins merged by
#'     \code{control.obwoe(enforce_constraints = TRUE)};
#'   \item \code{constraints_met}: \code{TRUE} when the number of bins lies
#'     in \code{[min_bins, max_bins]}, no bin is below \code{bin_cutoff}, and,
#'     for a numerical feature with a binary target and a requested
#'     \code{monotonic_trend} other than \code{"engine"} and \code{"none"},
#'     the event rate follows it: non-decreasing for \code{"ascending"},
#'     non-increasing for \code{"descending"}, either for \code{"auto"}, no
#'     rise after a fall for \code{"peak"} and no fall after a rise for
#'     \code{"valley"} (a monotone profile is both a peak and a valley). A
#'     feature with a single bin does not meet the constraints.
#' }
#' One warning per call (condition class
#' \code{"obwoe_constraints_not_met"}) names the features with
#' \code{constraints_met = FALSE}, and a second one (class
#' \code{"obwoe_trend_not_met"}) names those whose event rate does not follow
#' the requested \code{monotonic_trend}. Engines treat \code{bin_cutoff} in
#' their own ways, and some return bins below it. With
#' \code{control.obwoe(enforce_constraints = TRUE)} such bins are merged
#' after the search (see \code{\link{control.obwoe}}); by default the
#' engine's partition is kept.
#' }
#'
#' \subsection{Monotonic trend and engine arguments}{
#'
#' \code{control.obwoe(monotonic_trend = )} requests a shape of the WoE
#' across bins and is translated into each engine's own argument, as below.
#' \code{"engine"} (default) passes nothing, so the engine's default applies.
#' A dash means the engine cannot honor the value: \code{obwoe()} then stops
#' with an error listing the engines that can, before any feature is binned.
#' No request is replaced by a different one; for example \code{ir} with
#' \code{auto_monotonicity = FALSE} fits an increasing trend, so it honors
#' \code{"ascending"} but not \code{"none"}. Engines absent from the table
#' (among them the default \code{jedi}, every categorical engine except
#' \code{dp}, and \code{jedi_mwoe}) honor only \code{"engine"}. In the
#' table, "num" and "cat" mark the numerical and categorical engines.
#'
#' \tabular{llllllll}{
#'   \strong{Engine} \tab \strong{Argument (default)} \tab \code{"auto"} \tab \code{"ascending"} \tab \code{"descending"} \tab \code{"none"} \tab \code{"peak"} \tab \code{"valley"} \cr
#'   \code{bb} (num) \tab \code{is_monotonic} (\code{TRUE}) \tab \code{TRUE} \tab - \tab - \tab \code{FALSE} \tab - \tab - \cr
#'   \code{dmiv} (num) \tab \code{is_monotonic} (\code{TRUE}) \tab \code{TRUE} \tab - \tab - \tab \code{FALSE} \tab - \tab - \cr
#'   \code{dp} (cat) \tab \code{monotonic_trend} (\code{"auto"}) \tab \code{"auto"} \tab \code{"ascending"} \tab \code{"descending"} \tab \code{"none"} \tab - \tab - \cr
#'   \code{dp} (num) \tab \code{monotonic_trend} (\code{"auto"}) \tab \code{"auto"} \tab \code{"ascending"} \tab \code{"descending"} \tab \code{"none"} \tab - \tab - \cr
#'   \code{ewb} (num) \tab \code{is_monotonic} (\code{TRUE}) \tab \code{TRUE} \tab - \tab - \tab \code{FALSE} \tab - \tab - \cr
#'   \code{fast_mdlp} (num) \tab \code{force_monotonicity} (\code{TRUE}) \tab \code{TRUE} \tab - \tab - \tab \code{FALSE} \tab - \tab - \cr
#'   \code{ir} (num) \tab \code{auto_monotonicity} (\code{TRUE}) \tab \code{TRUE} \tab \code{FALSE} \tab - \tab - \tab - \tab - \cr
#'   \code{kmb} (num) \tab \code{enforce_monotonic} (\code{TRUE}) \tab \code{TRUE} \tab - \tab - \tab \code{FALSE} \tab - \tab - \cr
#'   \code{ldb} (num) \tab \code{enforce_monotonic} (\code{TRUE}) \tab \code{TRUE} \tab - \tab - \tab \code{FALSE} \tab - \tab - \cr
#'   \code{lpdb} (num) \tab \code{enforce_monotonic} (\code{TRUE}) \tab \code{TRUE} \tab - \tab - \tab \code{FALSE} \tab - \tab - \cr
#'   \code{mblp} (num) \tab \code{force_monotonic_direction} (\code{0}) \tab \code{0} \tab \code{1} \tab \code{-1} \tab - \tab - \tab - \cr
#'   \code{orbe} (num) \tab \code{monotonic_trend} (\code{"auto"}) \tab \code{"auto"} \tab \code{"ascending"} \tab \code{"descending"} \tab \code{"none"} \tab \code{"peak"} \tab \code{"valley"} \cr
#'   \code{sketch} (num) \tab \code{monotonic} (\code{TRUE}) \tab \code{TRUE} \tab - \tab - \tab \code{FALSE} \tab - \tab - \cr
#'   \code{udt} (num) \tab \code{monotonicity_direction} (\code{"none"}) \tab \code{"auto"} \tab \code{"increasing"} \tab \code{"decreasing"} \tab \code{"none"} \tab - \tab - \cr
#' }
#'
#' Any other argument of an engine function goes through
#' \code{algorithm_args}, for example
#' \code{obwoe(data, "y", algorithm = "orbe", algorithm_args =
#' list(criterion = "predictive"))}.
#' }
#'
#' \subsection{IV Interpretation Guidelines}{
#'
#' The package grades IV with the usual rule-of-thumb bands. The cut-offs 0.02,
#' 0.10 and 0.30 are usually credited to Siddiqi (2006); the top band is a common
#' extension that Navas-Palencia (2020, Table 3) labels "over-prediction". The
#' bands are conventions, not statistical tests. IV is computed in sample:
#' it grows with the number of bins and, for categorical features, with the
#' number of levels, so it overstates the predictive value of fine partitions
#' and high-cardinality features. Check them on held-out data.
#' \tabular{ll}{
#'   \strong{IV Range} \tab \strong{Predictive Power} \cr
#'   < 0.02 \tab Unpredictive \cr
#'   0.02 - 0.10 \tab Weak \cr
#'   0.10 - 0.30 \tab Medium \cr
#'   0.30 - 0.50 \tab Strong \cr
#'   >= 0.50 \tab Suspicious (look for leakage or overfitting)
#' }
#' }
#'
#' \subsection{Computational Considerations}{
#'
#' Time complexity varies by algorithm:
#' \itemize{
#'   \item \strong{JEDI, ChiMerge, MOB}: \eqn{O(n \log n + k^2 m)} where \eqn{n} = observations, \eqn{k} = bins, \eqn{m} = iterations
#'   \item \strong{Dynamic programming over ordered levels}, with \eqn{L} =
#'     pre-bins left after pre-binning and \eqn{k} bins: \code{ivb} solves
#'     one program for every \eqn{k \le} \code{max_bins} in \eqn{O(K L^2)}
#'     in total (\eqn{K} = \code{max_bins}); \code{sblp} and \code{sab} cost
#'     \eqn{O(k L^2)} and categorical \code{dp} \eqn{O(k L^3)} for each
#'     \eqn{k} in \code{[min_bins, max_bins]}
#'   \item \strong{Numerical sketch}: \eqn{O(k C^3)} for each \eqn{k}, over
#'     \eqn{C \le 36} candidate cut points, plus \eqn{O(n \log C)} to assign
#'     the rows to the intervals between candidates
#'   \item \strong{Equal Width}: \eqn{O(n)} (fastest, but unsupervised start)
#'   \item \strong{MILP, numerical DP}: greedy merging; no integer program is
#'     solved and no DP table is built
#' }
#'
#' For large datasets (\eqn{n > 10^6}), consider:
#' \enumerate{
#'   \item Using \code{algorithm = "sketch"}, which for numerical features
#'     searches a fixed grid of quantile-sketch candidates, so the search cost
#'     does not grow with \eqn{n} (the data still have to fit in memory)
#'   \item Reducing \code{max_n_prebins} via \code{control.obwoe()}
#'   \item Sampling the data before binning
#' }
#' }
#'
#' @references
#' Good, I. J. (1950). Probability and the Weighing of Evidence.
#' \emph{Griffin, London}.
#'
#' Kullback, S. (1959). Information Theory and Statistics.
#' \emph{Wiley, New York}.
#'
#' Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
#' Intelligent Credit Scoring. \emph{John Wiley & Sons}.
#' \doi{10.1002/9781119201731}
#'
#' Thomas, L. C., Edelman, D. B., & Crook, J. N. (2002). Credit Scoring
#' and Its Applications. \emph{SIAM Monographs on Mathematical Modeling
#' and Computation}. \doi{10.1137/1.9780898718317}
#'
#' Navas-Palencia, G. (2020). Optimal Binning: Mathematical Programming
#' Formulation. \emph{arXiv preprint arXiv:2001.08025}.
#' \doi{10.48550/arXiv.2001.08025}
#'
#' Zeng, G. (2014). A Necessary Condition for a Good Binning Algorithm
#' in Credit Scoring. \emph{Applied Mathematical Sciences}, 8(65), 3229-3242.
#'
#' @seealso
#' \code{\link{control.obwoe}} for control parameters and the monotonic trend,
#' \code{\link{obwoe_algorithms}} to list all available algorithms with capabilities,
#' \code{\link{print.obwoe}} for display methods,
#' \code{\link{ob_apply_woe_num}} and \code{\link{ob_apply_woe_cat}} to apply
#' WoE transformations to new data.
#'
#' For individual algorithms with full parameter control:
#' \code{\link{ob_numerical_jedi}}, \code{\link{ob_categorical_jedi}},
#' \code{\link{ob_numerical_mdlp}}, \code{\link{ob_categorical_ivb}}.
#'
#' @examples
#' \donttest{
#' # =============================================================================
#' # Example 1: Basic Usage with Mixed Feature Types
#' # =============================================================================
#' set.seed(42)
#' n <- 2000
#'
#' # Simulate credit scoring data
#' df <- data.frame(
#'   # Numerical features
#'   age = pmax(18, pmin(80, rnorm(n, 45, 15))),
#'   income = exp(rnorm(n, 10, 0.8)),
#'   debt_ratio = rbeta(n, 2, 5),
#'   credit_history_months = rpois(n, 60),
#'
#'   # Categorical features
#'   education = sample(c("High School", "Bachelor", "Master", "PhD"),
#'     n,
#'     replace = TRUE, prob = c(0.35, 0.40, 0.20, 0.05)
#'   ),
#'   employment = sample(c("Employed", "Self-Employed", "Unemployed", "Retired"),
#'     n,
#'     replace = TRUE, prob = c(0.60, 0.20, 0.10, 0.10)
#'   ),
#'
#'   # Binary target (default probability varies by features)
#'   target = rbinom(n, 1, 0.15)
#' )
#'
#' # Process all features with automatic algorithm selection
#' result <- obwoe(df, target = "target")
#' print(result)
#'
#' # View detailed summary
#' print(result$summary)
#'
#' # Access results for a specific feature
#' age_bins <- result$results$age
#' print(data.frame(
#'   bin = age_bins$bin,
#'   woe = round(age_bins$woe, 3),
#'   iv = round(age_bins$iv, 4),
#'   count = age_bins$count
#' ))
#'
#' # =============================================================================
#' # Example 2: Using a Specific Algorithm
#' # =============================================================================
#'
#' # Use MDLP for numerical features (entropy-based)
#' result_mdlp <- obwoe(df,
#'   target = "target",
#'   feature = c("age", "income"),
#'   algorithm = "mdlp",
#'   min_bins = 3,
#'   max_bins = 6
#' )
#'
#' cat("\nMDLP Results:\n")
#' print(result_mdlp$summary)
#'
#' # =============================================================================
#' # Example 3: Custom Control Parameters
#' # =============================================================================
#'
#' # Fine-tune algorithm behavior
#' ctrl <- control.obwoe(
#'   bin_cutoff = 0.02, # Minimum 2% per bin
#'   max_n_prebins = 30, # Allow more initial bins
#'   convergence_threshold = 1e-8
#' )
#'
#' result_custom <- obwoe(df,
#'   target = "target",
#'   feature = "debt_ratio",
#'   algorithm = "jedi",
#'   control = ctrl
#' )
#'
#' cat("\nCustom JEDI Result:\n")
#' print(result_custom$results$debt_ratio$bin)
#'
#' # =============================================================================
#' # Example 4: Comparing Multiple Algorithms
#' # =============================================================================
#'
#' algorithms <- c("jedi", "mdlp", "ewb", "mob")
#' iv_comparison <- sapply(algorithms, function(algo) {
#'   tryCatch(
#'     {
#'       res <- obwoe(df, target = "target", feature = "income", algorithm = algo)
#'       res$summary$total_iv
#'     },
#'     error = function(e) NA_real_
#'   )
#' })
#'
#' cat("\nAlgorithm Comparison (IV for 'income'):\n")
#' print(sort(iv_comparison, decreasing = TRUE))
#'
#' # =============================================================================
#' # Example 5: Feature Selection Based on IV
#' # =============================================================================
#'
#' # Process all features and select those with IV > 0.02
#' result_all <- obwoe(df, target = "target")
#'
#' strong_features <- result_all$summary[
#'   result_all$summary$total_iv >= 0.02 & !result_all$summary$error,
#'   c("feature", "total_iv", "n_bins")
#' ]
#' strong_features <- strong_features[order(-strong_features$total_iv), ]
#'
#' cat("\nFeatures with IV >= 0.02 (predictive):\n")
#' print(strong_features)
#'
#' # =============================================================================
#' # Example 6: Handling Algorithm Compatibility
#' # =============================================================================
#'
#' # MDLP only works for numerical - will fail for categorical
#' result_mixed <- obwoe(df,
#'   target = "target",
#'   algorithm = "mdlp"
#' )
#'
#' # Check for errors
#' cat("\nCompatibility check:\n")
#' print(result_mixed$summary[, c("feature", "type", "error")])
#' }
#'
#' @importFrom graphics abline axis barplot legend lines matplot mtext par plot.new segments text title
#' @importFrom stats median quantile sd
#' @export
obwoe <- function(data,
                  target,
                  feature = NULL,
                  min_bins = 2,
                  max_bins = 7,
                  algorithm = "auto",
                  control = control.obwoe(),
                  event_level = c("second", "first"),
                  algorithm_args = list()) {
  call <- match.call()

  # Input validation
  if (!is.data.frame(data)) {
    stop("'data' must be a data.frame.")
  }

  if (!is.character(target) || length(target) != 1) {
    stop("'target' must be a single character string.")
  }

  if (!target %in% names(data)) {
    stop(sprintf("Target column '%s' not found in data.", target))
  }

  # Validate feature argument
  if (!is.null(feature)) {
    if (!is.character(feature)) {
      stop("'feature' must be NULL or a character vector.")
    }
    missing_cols <- setdiff(feature, names(data))
    if (length(missing_cols) > 0) {
      stop(sprintf(
        "Feature column(s) not found: %s",
        paste(missing_cols, collapse = ", ")
      ))
    }
    feature <- setdiff(feature, target)
  } else {
    feature <- setdiff(names(data), target)
  }

  if (length(feature) == 0) {
    stop("No feature columns to process.")
  }

  # Validate bins
  min_bins <- as.integer(min_bins)
  max_bins <- as.integer(max_bins)

  if (min_bins < 2) stop("'min_bins' must be at least 2.")
  if (max_bins < min_bins) stop("'max_bins' must be >= 'min_bins'.")

  # Validate algorithm
  algorithm <- tolower(as.character(algorithm))

  # Validate control; a plain list is read as control.obwoe() arguments.
  control <- .ob_as_control(control)

  # Resolve the target into integer codes (0/1 binary, 0..K-1 multinomial)
  # and record which value is the event.
  event_level <- match.arg(event_level)
  tgt <- .ob_resolve_target(data[[target]],
    name = target,
    event_level = event_level, announce = TRUE
  )
  target_vec <- tgt$y
  target_type <- tgt$type

  # Select algorithm
  if (algorithm == "auto") {
    algorithm <- if (target_type == "multinomial") "jedi_mwoe" else "jedi"
  }

  # Feature types, then the engine arguments, checked once for the call.
  feat_types <- vapply(feature, function(col) {
    v <- data[[col]]
    if (is.numeric(v) && !is.factor(v)) "numerical" else "categorical"
  }, character(1), USE.NAMES = FALSE)
  algorithm_args <- .ob_check_engine_options(
    algorithm_args, algorithm, feat_types, control$monotonic_trend
  )
  specials <- .ob_feature_specials(
    .ob_control_value(control, "special_values"), feature, feat_types
  )

  # Process each feature
  results <- list()
  # One single-row data.frame per feature, stacked once at the end. Growing
  # the summary with rbind() inside the loop copied every earlier row on each
  # iteration, which is quadratic in the number of features and dominated the
  # R-side cost of binning a wide base.
  summary_rows <- vector("list", length(feature))
  summary_data <- data.frame(
    id = integer(),
    feature = character(),
    type = character(),
    algorithm = character(),
    n_bins = integer(),
    total_iv = numeric(),
    converged = logical(),
    iterations = integer(),
    error = logical(),
    n_obs = integer(),
    n_na = integer(),
    na_pct = numeric(),
    n_special = integer(),
    total_iv_engine = numeric(),
    min_bin_count = integer(),
    min_bin_pct = numeric(),
    n_bins_below_cutoff = integer(),
    n_empty_cells = integer(),
    monotonic = logical(),
    n_monotonic_violations = integer(),
    n_equal_adjacent = integer(),
    n_post_merges = integer(),
    constraints_met = logical(),
    stringsAsFactors = FALSE
  )
  no_check <- list(
    min_bin_count = NA_integer_, min_bin_pct = NA_real_,
    n_bins_below_cutoff = NA_integer_, n_empty_cells = NA_integer_,
    monotonic = NA, n_monotonic_violations = NA_integer_,
    n_equal_adjacent = NA_integer_, constraints_met = NA
  )

  min_level_count <- .ob_control_value(control, "min_level_count")
  woe_smoothing <- .ob_control_value(control, "woe_smoothing")
  n_classes <- length(tgt$levels)
  algo_info <- .get_algorithm_registry()[[algorithm]]
  # Two mirrored class columns would count the same information twice.
  if (identical(algorithm, "jedi_mwoe") && identical(target_type, "binary")) {
    stop(.ob_mwoe_binary_message(), call. = FALSE)
  }
  # A single-level categorical feature gets one bin only where the algorithm
  # could bin it; otherwise the dispatcher reports the incompatibility.
  single_ok <- isTRUE(algo_info$categorical) &&
    (!identical(target_type, "multinomial") || isTRUE(algo_info$multinomial))
  n_rows <- length(target_vec)
  many_levels <- integer(0)
  single_bin <- stats::setNames(character(0), character(0))
  undefined_woe <- character(0)
  failed <- character(0)
  unmet <- character(0)
  trend_unmet <- character(0)
  enforce <- isTRUE(.ob_control_value(control, "enforce_constraints"))
  k_classes <- if (identical(target_type, "multinomial")) n_classes else 2L

  for (feat_i in seq_along(feature)) {
    col <- feature[feat_i]
    feat_type <- feat_types[feat_i]

    # Missing values (and the literal level "NA") and special codes never
    # reach the engine; rare levels of a categorical feature are pooled
    # before it does.
    prep <- .ob_prepare_feature(
      data[[col]], feat_type, min_level_count, specials[[col]]
    )
    n_special <- sum(prep$special$id > 0L)
    if (prep$literal_na) {
      .ob_warn(sprintf(
        "Feature '%s': the level \"NA\" is treated as a missing value.", col
      ), "obwoe_literal_na")
    }
    if (feat_type == "categorical" &&
      prep$n_levels > max(50, n_rows / 20)) {
      many_levels[col] <- prep$n_levels
    }
    y_obs <- target_vec[prep$regular]
    n_distinct <- length(unique(prep$x))

    # Route to appropriate function
    result <- if (length(prep$x) == 0L) {
      list(error = if (n_special > 0L) {
        "all values missing or special"
      } else {
        "all values missing"
      })
    } else if (feat_type == "categorical" && n_distinct < 2L && single_ok) {
      # Cause: one level in the data, or one level left after pooling.
      single_bin[col] <- if (prep$n_levels < 2L) "data" else "pooled"
      .ob_single_bin(prep$x[1L], y_obs)
    } else {
      tryCatch(
        {
          .dispatch_algorithm(
            feat_type = feat_type,
            algorithm = algorithm,
            target_vec = y_obs,
            feat_vec = prep$x,
            min_bins = min_bins,
            max_bins = max_bins,
            control = control,
            target_type = target_type,
            algorithm_args = algorithm_args
          )
        },
        error = function(e) {
          list(error = e$message)
        }
      )
    }

    has_error <- !is.null(result$error)
    if (!has_error) {
      # Counts, labels, WoE and IV of the final partition, from the raw rows.
      x_all <- if (feat_type == "numerical") {
        rep(NA_real_, n_rows)
      } else {
        rep(NA_character_, n_rows)
      }
      x_all[prep$regular] <- prep$x
      engine_res <- result
      result <- .ob_finalize_bins(
        result, x_all, target_vec, feat_type, control,
        algorithm = algorithm, n_classes = k_classes, special = prep$special
      )
      # Bins below bin_cutoff merged after the search, when requested.
      n_merges <- 0L
      if (enforce) {
        mg <- .ob_merge_small_bins(
          engine_res, result, feat_type, control, min_bins, k_classes
        )
        n_merges <- mg$n_merges
        if (n_merges > 0L) {
          result <- .ob_finalize_bins(
            mg$result, x_all, target_vec, feat_type, control,
            algorithm = algorithm, n_classes = k_classes,
            special = prep$special
          )
        }
      }
      result$n_post_merges <- n_merges
      chk <- .ob_constraint_check(
        result, feat_type, control, min_bins, max_bins, k_classes
      )
      result$below_cutoff <- chk$below_cutoff
      if (!isTRUE(chk$summary$constraints_met)) unmet <- c(unmet, col)
      if (isFALSE(chk$trend_met)) trend_unmet <- c(trend_unmet, col)
      if (woe_smoothing == 0 && anyNA(result$woe)) {
        undefined_woe <- c(undefined_woe, col)
      }
      if (feat_type == "categorical") {
        result$pooled_levels <- prep$pooled_levels
        result$other_label <- prep$other_label
      }
    }

    # Add metadata
    result$feature <- col
    result$type <- feat_type
    result$algorithm <- algorithm

    results[[col]] <- result

    if (has_error) failed[col] <- result$error
    n_na <- sum(prep$miss)
    diag <- if (has_error) no_check else chk$summary
    summary_rows[[feat_i]] <- data.frame(
      feature = col,
      type = feat_type,
      algorithm = algorithm,
      n_bins = if (!has_error) length(result$bin) else NA_integer_,
      total_iv = if (!has_error) result$total_iv else NA_real_,
      converged = if (!has_error && !is.null(result$converged)) result$converged else NA,
      iterations = if (!has_error && !is.null(result$iterations)) result$iterations else NA_integer_,
      error = has_error,
      n_obs = n_rows,
      n_na = n_na,
      na_pct = if (n_rows > 0L) n_na / n_rows else NA_real_,
      n_special = n_special,
      total_iv_engine = if (!has_error) result$total_iv_engine else NA_real_,
      min_bin_count = diag$min_bin_count,
      min_bin_pct = diag$min_bin_pct,
      n_bins_below_cutoff = diag$n_bins_below_cutoff,
      n_empty_cells = diag$n_empty_cells,
      monotonic = diag$monotonic,
      n_monotonic_violations = diag$n_monotonic_violations,
      n_equal_adjacent = diag$n_equal_adjacent,
      n_post_merges = if (has_error) NA_integer_ else n_merges,
      constraints_met = diag$constraints_met,
      stringsAsFactors = FALSE
    )
  }

  .ob_failure_warning(failed)
  .ob_constraint_warnings(unmet, trend_unmet, control$monotonic_trend)

  if (length(undefined_woe) > 0L) {
    .ob_warn(sprintf(
      paste(
        "woe_smoothing = 0 leaves WoE undefined in bins without events or",
        "non-events for: %s. Use woe_smoothing > 0."
      ),
      paste(undefined_woe, collapse = ", ")
    ), "obwoe_undefined_woe", features = undefined_woe)
  }

  .ob_sample_warnings(
    target_vec, target_type, max_bins, many_levels, single_bin,
    min_level_count
  )

  # The empty template goes first, so the stacked table keeps its columns and
  # types even when no feature produced a row.
  summary_data <- do.call(rbind, c(list(summary_data), summary_rows))

  # Build output
  #
  # The fitted object records the configuration it was fitted with, so the
  # separator, cut-off and bin limits are read from it downstream. `call` is
  # not a substitute: it holds only the arguments typed, not the defaults.
  out <- list(
    results = results,
    summary = summary_data,
    target = target,
    target_type = target_type,
    event_level = tgt$event_level,
    target_levels = tgt$levels,
    n_features = length(feature),
    control = control,
    min_bins = min_bins,
    max_bins = max_bins,
    algorithm = algorithm,
    algorithm_args = algorithm_args,
    call = call
  )

  class(out) <- "obwoe"
  return(out)
}

#' Resolve a target column into integer class codes
#'
#' @param y The raw target column.
#' @param name Column name, used in messages.
#' @param event_level \code{"second"} or \code{"first"}: which of the two
#'   ordered values of a factor, character or logical target is the event.
#' @param announce Logical. Emit the event-level message for factor and
#'   character binary targets?
#'
#' @details
#' Accepted codings:
#' \itemize{
#'   \item factor: unused levels are dropped; two levels give a binary target
#'     whose event is chosen by \code{event_level}, three or more give a
#'     multinomial target coded \code{0, ..., K-1} in level order;
#'   \item character: as a factor with levels \code{sort(unique(y))};
#'   \item logical: binary, levels ordered \code{FALSE}, \code{TRUE};
#'   \item numeric: binary when the distinct values are exactly
#'     \code{{0, 1}} (event \code{1}, \code{event_level} has no effect),
#'     multinomial when they are exactly \code{0, 1, ..., K-1} with
#'     \eqn{K \ge 3}; anything else is an error.
#' }
#' Missing values are an error.
#'
#' @return A list with \code{y} (integer codes), \code{type}
#'   (\code{"binary"} or \code{"multinomial"}), \code{event_level} (label of
#'   the event; \code{NA_character_} for a multinomial target) and
#'   \code{levels} (class labels in code order).
#' @keywords internal
#' @noRd
.ob_resolve_target <- function(y, name = "target",
                               event_level = c("second", "first"),
                               announce = FALSE) {
  event_level <- match.arg(event_level)

  if (anyNA(y)) {
    stop(sprintf(
      "Target column '%s' contains missing values, which are not permitted.",
      name
    ), call. = FALSE)
  }

  # Factor, character and logical targets carry labels; numeric ones carry codes.
  if (is.factor(y) || is.character(y) || is.logical(y)) {
    lev <- if (is.factor(y)) {
      levels(droplevels(y))
    } else if (is.logical(y)) {
      c("FALSE", "TRUE")[c(FALSE, TRUE) %in% y]
    } else {
      sort(unique(y))
    }
    if (length(lev) < 2L) {
      stop(sprintf(
        "Target '%s' must have at least two distinct values; found only %s.",
        name, if (length(lev) == 1L) sQuote(lev, FALSE) else "none"
      ), call. = FALSE)
    }
    codes <- match(as.character(y), lev) - 1L

    if (length(lev) == 2L) {
      # Recode so that the chosen level is 1 (event) and the other is 0.
      event_idx <- if (event_level == "second") 2L else 1L
      event <- lev[event_idx]
      yi <- as.integer(codes == (event_idx - 1L))
      if (announce && !is.logical(y)) {
        .ob_event_message(sprintf(
          "Target '%s': event level is '%s' (event_level = \"%s\").",
          name, event, event_level
        ))
      }
      return(list(
        y = yi, type = "binary", event_level = event,
        levels = c(setdiff(lev, event), event)
      ))
    }
    return(list(
      y = as.integer(codes), type = "multinomial",
      event_level = NA_character_, levels = lev
    ))
  }

  if (!is.numeric(y)) {
    stop(sprintf(
      "Target '%s' must be a factor, character, logical or numeric vector; found class '%s'.",
      name, class(y)[1L]
    ), call. = FALSE)
  }

  vals <- sort(unique(as.vector(y)))
  k <- length(vals)
  # Exact comparison: codes must be the integers 0, 1, ..., K-1.
  if (k >= 2L && isTRUE(all(vals == seq.int(0L, k - 1L)))) {
    yi <- as.integer(y)
    if (k == 2L) {
      return(list(y = yi, type = "binary", event_level = "1", levels = c("0", "1")))
    }
    return(list(
      y = yi, type = "multinomial", event_level = NA_character_,
      levels = as.character(seq.int(0L, k - 1L))
    ))
  }
  stop(sprintf(
    "Target '%s' must be coded 0/1 (binary) or 0, 1, ..., K-1 (multinomial); found values %s.",
    name, paste(as.character(utils::head(vals, 5L)), collapse = ", ")
  ), call. = FALSE)
}


#' Emit the event-level message as a classed condition
#'
#' @param text Message text.
#'
#' @details
#' The class \code{"obwoe_event_message"} lets callers that resolve the target
#' themselves (\code{step_obwoe()}, \code{obwoe_scorecard()}) muffle the copy
#' emitted by an inner \code{obwoe()} call.
#'
#' @return \code{NULL}, invisibly.
#' @keywords internal
#' @noRd
.ob_event_message <- function(text) {
  cond <- structure(
    class = c("obwoe_event_message", "message", "condition"),
    list(message = paste0(text, "\n"), call = NULL)
  )
  message(cond)
  invisible(NULL)
}


#' Evaluate an expression without the event-level message
#'
#' @param expr Expression to evaluate.
#'
#' @return The value of \code{expr}.
#' @keywords internal
#' @noRd
.ob_quiet_event <- function(expr) {
  withCallingHandlers(expr, obwoe_event_message = function(m) {
    invokeRestart("muffleMessage")
  })
}


#' Encode a scoring sample's target with the training event
#'
#' @param y The raw target column of the sample.
#' @param name Column name, used in messages.
#' @param event_level The event label recorded at fit time.
#' @param levels The training class labels.
#' @param sample Sample name, used in messages.
#'
#' @details
#' A sample may hold only one class, so the event is matched by label rather
#' than re-derived from the values present. Every non-missing value must be
#' one of the training labels, so a relabeled or recoded sample stops instead
#' of being scored against the wrong event.
#'
#' @return Integer vector: 1 for the event, 0 otherwise, \code{NA} where
#'   \code{y} is missing.
#' @keywords internal
#' @noRd
.ob_encode_event <- function(y, name, event_level, levels, sample = "sample") {
  if (!(is.factor(y) || is.character(y) || is.logical(y) || is.numeric(y))) {
    stop(sprintf(
      "Sample '%s': target '%s' must be a factor, character, logical or numeric vector; found class '%s'.",
      sample, name, class(y)[1L]
    ), call. = FALSE)
  }
  lab <- as.character(y)
  unseen <- unique(lab[!is.na(lab) & !lab %in% levels])
  if (length(unseen) > 0L) {
    stop(sprintf(
      "Sample '%s': target '%s' has value(s) %s not among the training levels %s.",
      sample, name,
      paste(sQuote(utils::head(unseen, 5L), FALSE), collapse = ", "),
      paste(sQuote(levels, FALSE), collapse = ", ")
    ), call. = FALSE)
  }
  as.integer(lab == event_level)
}


#' Read the bin separator a model was fitted with
#'
#' @param obj An \code{obwoe} object.
#' @param default Separator to assume when the object does not carry one.
#'
#' @details
#' Objects without a \code{control} element fall back to the default, so they
#' stay readable instead of erroring on a missing field.
#'
#' @return A length-one character string.
#' @keywords internal
#' @noRd
.ob_bin_separator <- function(obj, default = "%;%") {
  sep <- obj$control$bin_separator
  if (is.null(sep) || !is.character(sep) || length(sep) != 1L || is.na(sep)) {
    return(default)
  }
  sep
}


#' Split merged categorical bin labels back into their categories
#'
#' @param x Character vector of bin labels.
#' @param sep The separator the categories were joined with.
#'
#' @details
#' The binning engines join the original category strings with the separator
#' and add no padding, so the pieces are the categories byte for byte and are
#' never trimmed. \code{strsplit()} alone is not an exact inverse of that join:
#' it returns \code{character(0)} for the empty label and drops a trailing empty
#' piece, so the empty-string category -- which several categorical algorithms
#' keep as a category of its own -- silently vanished from the lookup and every
#' observation carrying it fell back to \code{na_woe}. The trailing piece is
#' restored here.
#'
#' @return A list of character vectors, one per label.
#' @keywords internal
#' @noRd
.ob_split_categories <- function(x, sep) {
  x <- as.character(x)
  parts <- strsplit(x, sep, fixed = TRUE)
  if (length(sep) != 1L || is.na(sep) || !nzchar(sep)) {
    return(parts)
  }
  tail_empty <- which(!is.na(x) & (!nzchar(x) | endsWith(x, sep)))
  for (i in tail_empty) {
    parts[[i]] <- c(parts[[i]], "")
  }
  parts
}


#' Position of the missing-value bin a numerical binner appended
#'
#' @param bins Character vector of bin labels.
#' @param cutpoints Numeric cut points of the same binning.
#'
#' @details
#' Some numerical algorithms (e.g. \code{\link{ob_numerical_udt}}) give missing
#' values a bin of their own, labeled \code{"NA"} and placed last, so the bins
#' outnumber the cut-point intervals by one. Every interval-based consumer
#' (\code{obwoe_apply()}, the SQL generators, the interval columns of
#' \code{obwoe_select()}) must then map the intervals to the other bins and
#' route missing values to this one; treating the extra bin as a mismatch made
#' \code{obwoe_apply()} score every row at the mean WoE.
#'
#' @return The index of that bin, or \code{NA_integer_} when there is none.
#' @keywords internal
#' @noRd
.ob_numeric_na_bin <- function(bins, cutpoints) {
  k <- length(bins)
  cp <- if (is.null(cutpoints)) numeric(0) else unique(as.numeric(cutpoints))
  cp <- cp[!is.na(cp)]
  if (k >= 2L && k == length(cp) + 2L &&
    isTRUE(as.character(bins[k]) %in% c("NA", "NaN", "Missing"))) {
    return(k)
  }
  NA_integer_
}


#' Reported bins of one fitted binary feature
#'
#' @param res One entry of \code{obj$results}.
#' @param summary_iv The feature's \code{total_iv} in \code{obj$summary},
#'   used when \code{res} stores no total.
#'
#' @details
#' Results carrying \code{is_na_bin} hold the WoE, IV and total IV of the
#' reporting convention, read as they are. Results without it report their
#' stored \code{woe}, \code{iv} and total IV
#' (\code{res$total_iv}, else \code{summary_iv}, else the sum of \code{iv});
#' their missing-value bin is a trailing numerical \code{"NA"} bin or a
#' categorical bin labeled \code{"NA"}.
#'
#' @return A list with \code{id}, \code{bin}, \code{count},
#'   \code{count_pos}, \code{count_neg}, \code{woe}, \code{iv},
#'   \code{is_na_bin}, \code{neutral_na_bin} and \code{is_special_bin}
#'   (\code{FALSE} when not stored), \code{special_value} (\code{NA} outside special-value bins;
#'   all one per bin, in stored order) and \code{total_iv}.
#' @keywords internal
#' @noRd
.ob_reported_bins <- function(res, summary_iv = NULL) {
  bins <- as.character(res$bin)
  k <- length(bins)
  per_bin <- function(v) {
    if (length(v) == k && !is.matrix(v)) as.numeric(v) else rep(NA_real_, k)
  }
  iv <- per_bin(res$iv)
  flag <- res$is_na_bin
  if (length(flag) == k) {
    flag <- as.logical(flag)
  } else if (identical(res$type, "numerical")) {
    flag <- seq_len(k) %in% .ob_numeric_na_bin(bins, res$cutpoints)
  } else {
    flag <- bins == "NA"
  }
  sp <- res$is_special_bin
  sp <- if (length(sp) == k) as.logical(sp) else rep(FALSE, k)
  nb <- res$neutral_na_bin
  nb <- if (length(nb) == k) as.logical(nb) else rep(FALSE, k)
  sv <- res$special_value
  sv <- if (length(sv) == k) as.numeric(sv) else rep(NA_real_, k)
  list(
    id = if (length(res$id) == k) as.numeric(res$id) else as.numeric(seq_len(k)),
    bin = bins,
    count = per_bin(res$count),
    count_pos = per_bin(res$count_pos),
    count_neg = per_bin(res$count_neg),
    woe = per_bin(res$woe),
    iv = iv,
    is_na_bin = flag,
    neutral_na_bin = nb,
    is_special_bin = sp,
    special_value = sv,
    total_iv = .ob_total_iv(res, summary_iv)
  )
}


#' Total IV of one fitted feature
#'
#' @param res One entry of \code{obj$results} or of a step's results.
#' @param summary_iv The feature's \code{total_iv} in \code{obj$summary}.
#'
#' @return The stored scalar \code{res$total_iv}, else \code{summary_iv},
#'   else the sum of the stored \code{iv} (bins and classes), \code{NA}
#'   when any term is undefined or nothing is stored.
#' @keywords internal
#' @noRd
.ob_total_iv <- function(res, summary_iv = NULL) {
  if (is.numeric(res$total_iv) && length(res$total_iv) == 1L) {
    return(as.numeric(res$total_iv))
  }
  if (is.numeric(summary_iv) && length(summary_iv) == 1L) {
    return(as.numeric(summary_iv))
  }
  if (length(res$iv) == 0L) {
    return(NA_real_)
  }
  sum(as.numeric(res$iv))
}


#' Split a feature into the values the engine sees and the missing rows
#'
#' @param x The raw feature column.
#' @param feat_type \code{"numerical"} or \code{"categorical"}.
#' @param min_level_count Levels of a categorical feature with fewer
#'   non-missing rows than this are pooled; \code{0} disables pooling.
#' @param special Sorted special codes of a numerical feature.
#'
#' @details
#' \code{NA} and \code{NaN} are missing. For a categorical feature the
#' literal level \code{"NA"} is missing as well, so that it cannot be grouped
#' with other levels. Pooled levels are replaced by one label,
#' \code{"(other)"}, or \code{"(other).1"}, \code{"(other).2"}, ... when a
#' real level already has that label. Numerical values equal to a special
#' code are set aside like missing values.
#'
#' @return A list with \code{x} (values passed to the engine, character for
#'   a categorical feature), \code{miss} (logical, one per row),
#'   \code{regular} (logical, one per row: the rows in \code{x}),
#'   \code{special} (a list with the codes \code{values} and, per row, the
#'   index \code{id} of the code it equals, \code{0} for none),
#'   \code{literal_na} (was the level \code{"NA"} present?), \code{n_levels}
#'   (distinct non-missing levels before pooling), \code{pooled_levels} and
#'   \code{other_label} (\code{NA} when nothing was pooled).
#' @keywords internal
#' @noRd
.ob_prepare_feature <- function(x, feat_type, min_level_count = 0L,
                                special = numeric(0)) {
  if (feat_type == "numerical") {
    x <- as.numeric(x)
    miss <- is.na(x)
    special <- as.numeric(special)
    # Exact equality on the double; NA and NaN match no code.
    sid <- if (length(special) > 0L) match(x, special, nomatch = 0L) else integer(length(x))
    sid[miss] <- 0L
    regular <- !miss & sid == 0L
    return(list(
      x = x[regular], miss = miss, regular = regular,
      special = list(values = special, id = sid),
      literal_na = FALSE, n_levels = NA_integer_,
      pooled_levels = character(0), other_label = NA_character_
    ))
  }
  # The engines read bytes, so every level is passed as UTF-8.
  xc <- enc2utf8(as.character(x))
  literal <- !is.na(xc) & xc == "NA"
  miss <- is.na(xc) | literal
  xs <- xc[!miss]
  lev <- unique(xs)
  n_lev <- tabulate(match(xs, lev), length(lev))

  pooled <- character(0)
  other <- NA_character_
  rare <- n_lev < min_level_count
  if (any(rare)) {
    pooled <- sort(lev[rare], method = "radix")
    other <- .ob_other_label(lev)
    xs[xs %in% pooled] <- other
  }
  list(
    x = xs, miss = miss, regular = !miss,
    special = list(values = numeric(0), id = integer(length(xc))),
    literal_na = any(literal), n_levels = length(lev),
    pooled_levels = pooled, other_label = other
  )
}


# Label of the pooled rare levels: "(other)", with a numeric suffix when a
# real level already uses it.
.ob_other_label <- function(levels) {
  label <- "(other)"
  i <- 0L
  while (label %in% levels) {
    i <- i + 1L
    label <- paste0("(other).", i)
  }
  label
}


#' WoE and IV of the reporting convention
#'
#' @param b,g Event and non-event counts of the bins to evaluate.
#' @param a Smoothing constant (\code{woe_smoothing}).
#' @param B,G Event and non-event totals of the feature.
#' @param J Number of bins of the feature, the missing-value bin included.
#'
#' @details
#' \eqn{p = (b + a)/(B + aJ)}, \eqn{q = (g + a)/(G + aJ)},
#' \eqn{WoE = \log(p/q)}, \eqn{IV = (p - q) WoE}. With \code{a = 0} a bin
#' without events or without non-events has \code{NA} WoE and IV.
#'
#' @return A list with numeric vectors \code{woe} and \code{iv}.
#' @keywords internal
#' @noRd
.ob_woe_iv <- function(b, g, a, B = sum(b), G = sum(g), J = length(b)) {
  b <- as.numeric(b)
  g <- as.numeric(g)
  p <- (b + a) / (B + a * J)
  q <- (g + a) / (G + a * J)
  woe <- log(p / q)
  iv <- (p - q) * woe
  if (a == 0) {
    undefined <- b == 0 | g == 0
    woe[undefined] <- NA_real_
    iv[undefined] <- NA_real_
  }
  list(woe = woe, iv = iv)
}


#' One-bin result for a categorical feature with a single level
#'
#' @param label The only level left after pooling.
#' @param y Target codes of the non-missing rows.
#'
#' @return An engine-like result with one bin and no engine WoE or IV;
#'   counts, WoE and IV are filled in by \code{.ob_finalize_bins()}.
#' @keywords internal
#' @noRd
.ob_single_bin <- function(label, y) {
  list(
    id = 1L, bin = label, woe = NA_real_, iv = NA_real_, count = length(y),
    converged = TRUE, iterations = 0L
  )
}


# Engine per-bin fields passed through unchanged, with NA for the
# missing-value bin. Counts, rates, WoE and IV are recomputed instead.
.ob_engine_bin_fields <- function() {
  c(
    "rate", "divergence", "woe_se", "woe_lower", "woe_upper",
    "bin_lower", "bin_upper", "centroids"
  )
}


# Bin of each value for the intervals (lower, upper] of sorted cut points:
# 1 for (-Inf, cp[1]], length(cp) + 1 for (cp[k], +Inf). Shared by fitting
# and scoring so that both place a value in the same bin.
.ob_interval_index <- function(v, cutpoints) {
  findInterval(v, cutpoints, left.open = TRUE) + 1L
}


#' Labels of the numerical bins
#'
#' @param cutpoints Sorted, distinct, finite cut points.
#'
#' @details
#' Bins are labeled \code{"(-Inf;c1]"}, \code{"(c1;c2]"}, ...,
#' \code{"(ck;+Inf]"}. Each cut point is printed with
#' \code{format(digits = 15, drop0trailing = TRUE, trim = TRUE)}; when two
#' cut points print alike, the digits are raised (up to 17, which tells any
#' two doubles apart) for every cut point of the feature. A fixed
#' scientific-notation penalty of 10 (in place of the \code{scipen} option)
#' keeps ordinary magnitudes such as \code{1e5} or \code{0.0001} in fixed
#' notation and leaves extreme ones such as \code{1e-20} scientific.
#'
#' @return A character vector of \code{length(cutpoints) + 1} labels.
#' @keywords internal
#' @noRd
.ob_interval_labels <- function(cutpoints) {
  s <- .ob_format_numbers(cutpoints)
  sprintf("(%s;%s]", c("-Inf", s), c(s, "+Inf"))
}


# Numbers of bin labels: 15 significant digits, raised to 17 when two
# distinct values would print alike; fixed notation unless it is more than
# 10 characters wider than scientific.
.ob_format_numbers <- function(v) {
  fmt <- function(d) {
    vapply(v, format, character(1),
      digits = d, drop0trailing = TRUE, trim = TRUE, scientific = 10L
    )
  }
  s <- character(0)
  for (d in 15:17) {
    s <- fmt(d)
    if (!anyDuplicated(s)) break
  }
  s
}


# Each number with the fewest significant digits (15 to 17) that read back
# as the identical double, so that the text identifies the value exactly.
.ob_format_exact <- function(v) {
  out <- character(length(v))
  for (i in seq_along(v)) {
    for (d in 15:17) {
      out[i] <- format(v[i],
        digits = d, drop0trailing = TRUE, trim = TRUE, scientific = 10L
      )
      if (identical(as.numeric(out[i]), v[i])) break
    }
  }
  out
}


# Labels of the special-value bins, "special:<value>", exact for each code.
.ob_special_labels <- function(values) {
  if (length(values) == 0L) {
    return(character(0))
  }
  paste0("special:", .ob_format_exact(as.numeric(values)))
}


# Internal error for an engine result that does not describe a partition.
.ob_engine_bug <- function(algorithm, feat_type, detail) {
  cond <- structure(
    class = c("obwoe_internal_error", "error", "condition"),
    list(
      message = sprintf(
        "Internal error in %s(): %s. Please report this as a bug.",
        .ob_engine_name(algorithm, feat_type), detail
      ),
      call = NULL
    )
  )
  stop(cond)
}


#' Final reporting pass of one fitted feature
#'
#' @param result Engine result for the non-missing rows, or the result of
#'   \code{.ob_single_bin()}.
#' @param x Feature values of all rows as the engine received them (pooled
#'   levels as one level), \code{NA} for the missing rows.
#' @param y Target codes of all rows.
#' @param feat_type \code{"numerical"} or \code{"categorical"}.
#' @param control A \code{control.obwoe()} object.
#' @param algorithm Algorithm id, used in error messages.
#' @param n_classes Number of target classes; three or more give bins x
#'   classes matrices.
#' @param special Special codes of a numerical feature: a list with the
#'   sorted codes \code{values} and, per row, the index \code{id} of the code
#'   the row equals (\code{0} for none), as \code{.ob_prepare_feature()}
#'   returns it. Rows of special values are \code{NA} in \code{x}.
#'
#' @details
#' The partition is read from the engine output and never changed:
#' numerical bins are the intervals \code{(lower, upper]} of
#' \code{cutpoints}, categorical bins the level sets of the labels split by
#' \code{bin_separator}. A result whose bins do not match its cut points, or
#' whose labels do not partition the training levels, is an internal error.
#' Counts are recounted from \code{x} and \code{y}; one bin per special
#' code present in the rows, labeled \code{"special:<value>"} in increasing
#' order of value, follows the engine's bins, and a missing-value bin labeled
#' \code{"NA"} is appended last when \code{x} has missing values.
#' WoE and IV follow the reporting convention (\code{.ob_woe_iv()}) over all
#' \eqn{J} bins, one class against the rest for a multinomial target, and
#' \code{total_iv} is their sum (over bins and classes). A missing-value bin
#' with fewer than \code{min_level_count} rows (when that is positive) keeps
#' its counts but gets WoE 0 and IV 0, and is flagged by
#' \code{neutral_na_bin}; the other bins keep the values computed over all
#' \eqn{J} bins. The engine's own
#' values are kept as \code{woe_engine}, \code{iv_engine} and
#' \code{total_iv_engine}; the engine fields of
#' \code{.ob_engine_bin_fields()} pass through with \code{NA} for the
#' special-value and missing-value bins.
#'
#' @return The finalized result.
#' @keywords internal
#' @noRd
.ob_finalize_bins <- function(result, x, y, feat_type, control,
                              algorithm = "", n_classes = 2L, special = NULL) {
  a <- .ob_control_value(control, "woe_smoothing")
  sep <- .ob_control_value(control, "bin_separator")
  multi <- n_classes > 2L
  sid <- if (is.null(special)) integer(length(x)) else as.integer(special$id)
  # Special codes present in the rows, in increasing order of value.
  sp_present <- which(tabulate(sid, length(special$values)) > 0L)
  sp_values <- as.numeric(special$values)[sp_present]
  S <- length(sp_present)
  miss <- is.na(x) & sid == 0L
  regular <- !is.na(x)
  xo <- x[regular]
  J0 <- length(result$bin)

  # Partition of the non-missing rows, as scoring will apply it.
  if (feat_type == "numerical") {
    cp <- if (is.null(result$cutpoints)) numeric(0) else as.numeric(result$cutpoints)
    if (!all(is.finite(cp)) || is.unsorted(cp, strictly = TRUE)) {
      .ob_engine_bug(algorithm, feat_type, "cut points are not finite and strictly increasing")
    }
    if (J0 != length(cp) + 1L) {
      .ob_engine_bug(algorithm, feat_type, sprintf(
        "%d bins for %d cut points", J0, length(cp)
      ))
    }
    idx <- .ob_interval_index(xo, cp)
    labels <- .ob_interval_labels(cp)
  } else {
    labels <- as.character(result$bin)
    parts <- .ob_split_categories(labels, sep)
    keys <- unlist(parts, use.names = FALSE)
    owner <- rep.int(seq_len(J0), lengths(parts))
    lev <- unique(xo)
    if (any(grepl(sep, lev, fixed = TRUE))) {
      stop(sprintf(
        "Levels contain the bin separator '%s'; set another one with control.obwoe(bin_separator = ).",
        sep
      ), call. = FALSE)
    }
    dup <- unique(keys[duplicated(keys)])
    if (length(dup) > 0L) {
      .ob_engine_bug(algorithm, feat_type, sprintf(
        "level(s) %s in more than one bin", paste(sQuote(dup, FALSE), collapse = ", ")
      ))
    }
    lost <- setdiff(lev, keys)
    if (J0 == 0L || length(lost) > 0L) {
      .ob_engine_bug(algorithm, feat_type, sprintf(
        "level(s) %s in no bin", paste(sQuote(utils::head(lost, 5L), FALSE), collapse = ", ")
      ))
    }
    idx <- owner[match(xo, keys)]
  }

  # Recount every bin, then the special-value and missing-value bins, from
  # the raw rows.
  has_na <- any(miss)
  J <- J0 + S + has_na
  bin_of <- integer(length(x))
  bin_of[regular] <- idx
  if (S > 0L) {
    is_sp <- sid > 0L
    bin_of[is_sp] <- J0 + match(sid[is_sp], sp_present)
  }
  bin_of[miss] <- J
  count <- tabulate(bin_of, J)

  # Engine fields have no value in the bins the engine did not see.
  n_extra <- S + has_na
  pad <- function(v) c(v, rep(NA, n_extra))
  pad_rows <- function(m) {
    if (n_extra == 0L) m else rbind(m, matrix(NA, n_extra, ncol(m)))
  }

  # Engine values, kept beside the reported ones (NA in the missing-value
  # bin); the engine total is its scalar total_iv, else the sum of its IV.
  te <- result$total_iv
  if (multi) {
    shape <- function(m) {
      if (is.null(m) || length(m) != J0 * n_classes) {
        return(matrix(NA_real_, J0, n_classes))
      }
      matrix(as.numeric(m), J0, n_classes)
    }
    woe_engine <- shape(result$woe)
    iv_engine <- shape(result$iv)
  } else {
    vec <- function(v) {
      if (is.null(v) || length(v) != J0) rep(NA_real_, J0) else as.numeric(v)
    }
    woe_engine <- vec(result$woe)
    iv_engine <- vec(result$iv)
  }
  total_iv_engine <- if (is.numeric(te) && length(te) == 1L) {
    as.numeric(te)
  } else if (multi && is.numeric(te) && length(te) == n_classes) {
    sum(te)
  } else {
    sum(iv_engine)
  }

  out <- result
  out$id <- seq_len(J)
  out$bin <- c(labels, .ob_special_labels(sp_values), if (has_na) "NA")
  out$count <- count
  if (multi) {
    cc <- vapply(seq_len(n_classes), function(k) {
      tabulate(bin_of[y == k - 1L], J)
    }, numeric(J))
    cc <- matrix(cc, J, n_classes)
    out$count_pos <- NULL
    out$count_neg <- NULL
    out$event_rate <- NULL
    out$class_counts <- cc
    out$class_rates <- cc / ifelse(count > 0L, count, NA_real_)
    woe <- iv <- matrix(NA_real_, J, n_classes)
    for (k in seq_len(n_classes)) {
      w <- .ob_woe_iv(cc[, k], count - cc[, k], a)
      woe[, k] <- w$woe
      iv[, k] <- w$iv
    }
  } else {
    b <- tabulate(bin_of[y == 1L], J)
    g <- count - b
    out$count_pos <- b
    out$count_neg <- g
    out$event_rate <- ifelse(count > 0L, b / count, NA_real_)
    w <- .ob_woe_iv(b, g, a)
    woe <- w$woe
    iv <- w$iv
  }
  # A missing-value bin with fewer than min_level_count rows carries no
  # estimate of its own: its rows score at WoE 0 and it adds no IV.
  min_na <- .ob_control_value(control, "min_level_count")
  neutral <- has_na && min_na > 0 && count[J] < min_na
  if (neutral) {
    if (multi) {
      woe[J, ] <- 0
      iv[J, ] <- 0
    } else {
      woe[J] <- 0
      iv[J] <- 0
    }
  }
  out$woe <- woe
  out$iv <- iv
  out$total_iv <- sum(iv)
  out$woe_engine <- if (multi) pad_rows(woe_engine) else pad(woe_engine)
  out$iv_engine <- if (multi) pad_rows(iv_engine) else pad(iv_engine)
  out$total_iv_engine <- total_iv_engine
  for (f in intersect(.ob_engine_bin_fields(), names(result))) {
    v <- result[[f]]
    if (is.matrix(v) && nrow(v) == J0) {
      out[[f]] <- pad_rows(v)
    } else if (!is.matrix(v) && length(v) == J0) {
      out[[f]] <- pad(v)
    }
  }
  out$is_na_bin <- c(rep(FALSE, J0 + S), if (has_na) TRUE)
  out$neutral_na_bin <- c(rep(FALSE, J0 + S), if (has_na) neutral)
  out$is_special_bin <- c(rep(FALSE, J0), rep(TRUE, S), if (has_na) FALSE)
  out$special_value <- c(rep(NA_real_, J0), sp_values, if (has_na) NA_real_)
  out
}


# Bins outside the engine's partition: the missing-value bin and the
# special-value bins (results without is_special_bin have none).
.ob_set_aside_bins <- function(res) {
  out <- as.logical(res$is_na_bin)
  sp <- res$is_special_bin
  if (length(sp) == length(out)) out <- out | as.logical(sp)
  out
}


# Sign of b1/n1 - b2/n2, exact for counts below 2^31: each cross product is
# split at 2^16 so that every partial product is an exact double, and the
# rounding of the last sum cannot change its sign.
.ob_rate_cmp <- function(b1, n1, b2, n2) {
  h1 <- floor(b1 / 65536)
  h2 <- floor(b2 / 65536)
  l1 <- b1 - h1 * 65536
  l2 <- b2 - h2 * 65536
  sign((h1 * n2 - h2 * n1) * 65536 + (l1 * n2 - l2 * n1))
}


# Greatest common divisor of whole numbers, elementwise (Euclid).
.ob_gcd <- function(a, b) {
  a <- abs(a)
  b <- abs(b)
  while (any(b > 0)) {
    k <- b > 0
    r <- a[k] %% b[k]
    a[k] <- b[k]
    b[k] <- r
  }
  a
}


#' Constraint diagnostics of one finalized feature
#'
#' @param res A result of \code{.ob_finalize_bins()}.
#' @param feat_type \code{"numerical"} or \code{"categorical"}.
#' @param control A \code{control.obwoe()} object.
#' @param min_bins,max_bins Requested range of the number of bins.
#' @param n_classes Number of target classes.
#'
#' @details
#' Bin sizes are shares of the rows the engine binned (neither missing nor
#' special); the size checks skip the missing-value and special-value bins.
#' \code{n_empty_cells} counts every bin with an estimated WoE, so it
#' includes the special-value bins and the missing-value bin unless that bin
#' is neutral (\code{neutral_na_bin}).
#' Event rates are compared as
#' exact fractions \eqn{b_j / n_j}. \code{monotonic},
#' \code{n_monotonic_violations} and the trend check apply to numerical
#' features with a binary target and use the non-empty engine bins in
#' cut order. A violation is an adjacent step against the overall direction,
#' the direction from the first to the last of those bins (ascending when
#' their rates are equal). \code{n_equal_adjacent} counts adjacent bins with
#' the same event rate: in cut order for a numerical feature, in order of
#' event rate for a categorical one (the number of bins minus the number of
#' distinct rates).
#'
#' @return A list with \code{below_cutoff} (logical, one per bin, always
#'   \code{FALSE} for the missing-value and special-value bins),
#'   \code{trend_met} (\code{NA}
#'   when no trend is checked) and \code{summary}, a list of the summary
#'   columns.
#' @keywords internal
#' @noRd
.ob_constraint_check <- function(res, feat_type, control, min_bins, max_bins,
                                 n_classes = 2L) {
  cutoff <- .ob_control_value(control, "bin_cutoff")
  trend <- .ob_control_value(control, "monotonic_trend")
  multi <- n_classes > 2L
  count <- as.numeric(res$count)
  in_order <- !.ob_set_aside_bins(res)
  cnt <- count[in_order]
  # Sizes are shares of the rows the engine binned.
  n <- sum(cnt)
  below <- in_order & count / n < cutoff
  n_bins <- sum(in_order)

  # Bins with an estimated WoE where one side has no rows (any class, one
  # against the rest, for a multinomial target); a neutral missing-value bin
  # has no estimated WoE and is not counted.
  neutral <- res$neutral_na_bin
  neutral <- if (length(neutral) == length(count)) as.logical(neutral) else rep(FALSE, length(count))
  if (multi) {
    cc <- as.matrix(res$class_counts)
    empty <- rowSums(cc == 0) > 0
  } else {
    b_all <- as.numeric(res$count_pos)
    empty <- b_all == 0 | count - b_all == 0
  }
  n_empty <- sum(empty & !neutral)

  monotonic <- NA
  n_viol <- NA_integer_
  n_equal <- NA_integer_
  trend_met <- NA
  if (!multi) {
    b <- as.numeric(res$count_pos)[in_order]
    nz <- cnt > 0
    b <- b[nz]
    m <- cnt[nz]
    k <- length(m)
    if (feat_type == "numerical") {
      s <- if (k >= 2L) .ob_rate_cmp(b[-1L], m[-1L], b[-k], m[-k]) else numeric(0)
      up <- sum(s > 0)
      down <- sum(s < 0)
      monotonic <- up == 0L || down == 0L
      rising <- k < 2L || .ob_rate_cmp(b[k], m[k], b[1L], m[1L]) >= 0
      n_viol <- as.integer(if (rising) down else up)
      n_equal <- as.integer(sum(s == 0))
      # Peak: no rise after a fall; valley: no fall after a rise.
      steps <- s[s != 0]
      fell <- cumsum(steps < 0) > 0
      rose <- cumsum(steps > 0) > 0
      trend_met <- switch(trend,
        auto = monotonic,
        ascending = down == 0L,
        descending = up == 0L,
        peak = !any(steps > 0 & fell),
        valley = !any(steps < 0 & rose),
        NA
      )
    } else {
      # Rates as reduced fractions, so equal rates compare equal exactly.
      d <- .ob_gcd(b, m)
      n_equal <- as.integer(k - nrow(unique(cbind(b / d, m / d))))
    }
  }

  met <- n_bins >= min_bins && n_bins <= max_bins && sum(below) == 0L &&
    !isFALSE(trend_met)
  list(
    below_cutoff = below,
    trend_met = trend_met,
    summary = list(
      min_bin_count = if (n_bins > 0L) as.integer(min(cnt)) else NA_integer_,
      min_bin_pct = if (n_bins > 0L && n > 0) min(cnt) / n else NA_real_,
      n_bins_below_cutoff = as.integer(sum(below)),
      n_empty_cells = as.integer(n_empty),
      monotonic = monotonic,
      n_monotonic_violations = n_viol,
      n_equal_adjacent = n_equal,
      constraints_met = met
    )
  )
}


#' Merge bins below the size cutoff into their closest neighbor
#'
#' @param engine The engine result passed to \code{.ob_finalize_bins()}.
#' @param fin Its finalized result.
#' @param feat_type \code{"numerical"} or \code{"categorical"}.
#' @param control A \code{control.obwoe()} object.
#' @param min_bins Smallest number of engine bins to keep.
#' @param n_classes Number of target classes.
#'
#' @details
#' While more than \code{min_bins} engine bins remain and one holds less
#' than \code{bin_cutoff} of the rows the engine binned, the smallest such
#' bin (the first one
#' on ties) is merged into the bin whose class shares are closest (total
#' variation distance, which is the absolute difference of event rates for a
#' binary target): one of its two neighbors for a numerical feature, any
#' other engine bin for a categorical one. Ties go to the smaller bin,
#' then to the earlier one. The missing-value and special-value bins are
#' never merged. Merging
#' drops the cut point between the two bins, or joins the two level sets.
#' Engine per-bin values of merged bins become \code{NA}; the engine total
#' IV is kept.
#'
#' @return A list with \code{result} (an engine-like result for
#'   \code{.ob_finalize_bins()}) and \code{n_merges}.
#' @keywords internal
#' @noRd
.ob_merge_small_bins <- function(engine, fin, feat_type, control, min_bins,
                                 n_classes = 2L) {
  cutoff <- .ob_control_value(control, "bin_cutoff")
  sep <- .ob_control_value(control, "bin_separator")
  keep <- which(!.ob_set_aside_bins(fin))
  J0 <- length(keep)
  # Share of the rows the engine binned, as in .ob_constraint_check().
  n <- sum(fin$count[keep])
  cc <- if (n_classes > 2L) {
    as.matrix(fin$class_counts)[keep, , drop = FALSE]
  } else {
    cbind(fin$count_neg[keep], fin$count_pos[keep])
  }
  # Total variation distance between the class shares of two bins.
  dist <- function(u, v) {
    su <- sum(u)
    sv <- sum(v)
    if (su == 0 || sv == 0) Inf else sum(abs(u / su - v / sv)) / 2
  }

  groups <- as.list(seq_len(J0))
  n_merges <- 0L
  while (length(groups) > min_bins) {
    tot <- rowSums(cc)
    small <- which(tot / n < cutoff)
    if (length(small) == 0L) break
    i <- small[which.min(tot[small])]
    cand <- if (feat_type == "numerical") {
      intersect(c(i - 1L, i + 1L), seq_along(groups))
    } else {
      setdiff(seq_along(groups), i)
    }
    d <- vapply(cand, function(j) dist(cc[i, ], cc[j, ]), numeric(1))
    t <- cand[order(d, tot[cand], cand)[1L]]
    merged <- c(groups[[t]], groups[[i]])
    groups[[t]] <- if (feat_type == "numerical") sort(merged) else merged
    cc[t, ] <- cc[t, ] + cc[i, ]
    groups <- groups[-i]
    cc <- cc[-i, , drop = FALSE]
    n_merges <- n_merges + 1L
  }
  if (n_merges == 0L) {
    return(list(result = engine, n_merges = 0L))
  }

  # Engine per-bin fields: kept for unmerged bins, NA for merged ones.
  src <- vapply(groups, function(g) if (length(g) == 1L) g else NA_integer_, integer(1))
  out <- engine
  for (f in intersect(c("woe", "iv", .ob_engine_bin_fields()), names(out))) {
    v <- out[[f]]
    if (is.matrix(v) && nrow(v) == J0) {
      out[[f]] <- v[src, , drop = FALSE]
    } else if (is.atomic(v) && !is.matrix(v) && length(v) == J0) {
      out[[f]] <- v[src]
    }
  }
  if (feat_type == "numerical") {
    cp <- as.numeric(engine$cutpoints)
    cp <- cp[vapply(groups[-length(groups)], max, integer(1))]
    out$cutpoints <- cp
    out$bin <- .ob_interval_labels(cp)
  } else {
    parts <- .ob_split_categories(as.character(fin$bin[keep]), sep)
    out$bin <- vapply(groups, function(g) {
      paste(unlist(parts[g], use.names = FALSE), collapse = sep)
    }, character(1))
  }
  out$total_iv <- fin$total_iv_engine
  list(result = out, n_merges = n_merges)
}


#' Sample-size, cardinality and single-bin warnings of one obwoe() call
#'
#' @param y Target codes of all rows.
#' @param target_type \code{"binary"} or \code{"multinomial"}.
#' @param max_bins Requested maximum number of bins.
#' @param many_levels Named integer vector: level counts of the categorical
#'   features above the cardinality threshold.
#' @param single_bin Character vector named by the features reported with a
#'   single bin: \code{"data"} when the data hold one non-missing level,
#'   \code{"pooled"} when one level is left after pooling.
#' @param min_level_count The pooling threshold in use.
#'
#' @return \code{NULL}, invisibly. Each warning is a condition of class
#'   \code{"obwoe_few_events"}, \code{"obwoe_many_levels"} (field
#'   \code{levels}) or \code{"obwoe_single_bin"} (field \code{features}), so
#'   a caller can collect and re-raise them.
#' @keywords internal
#' @noRd
.ob_sample_warnings <- function(y, target_type, max_bins, many_levels,
                                single_bin, min_level_count) {
  if (identical(target_type, "binary")) {
    B <- sum(y == 1L)
    G <- sum(y == 0L)
    if (min(B, G) < 5 * max_bins) {
      .ob_warn(sprintf(
        paste(
          "Few events for the requested number of bins (events = %d,",
          "non-events = %d, max_bins = %d); information values will be unstable."
        ),
        B, G, as.integer(max_bins)
      ), "obwoe_few_events")
    }
  }
  if (length(many_levels) == 1L) {
    .ob_warn(sprintf(
      paste(
        "Feature '%s' has %d levels; in-sample IV overstates its predictive",
        "value. Check it on held-out data."
      ),
      names(many_levels), many_levels
    ), "obwoe_many_levels", levels = many_levels)
  } else if (length(many_levels) > 1L) {
    .ob_warn(sprintf(
      paste(
        "Features %s have many levels; in-sample IV overstates their",
        "predictive value. Check them on held-out data."
      ),
      paste(sprintf("'%s' (%d levels)", names(many_levels), many_levels),
        collapse = ", "
      )
    ), "obwoe_many_levels", levels = many_levels)
  }
  one <- names(single_bin)[single_bin == "data"]
  if (length(one) > 0L) {
    .ob_warn(sprintf(
      "One distinct non-missing level; reported with a single bin: %s.",
      paste(one, collapse = ", ")
    ), "obwoe_single_bin", features = single_bin[one])
  }
  pooled <- names(single_bin)[single_bin == "pooled"]
  if (length(pooled) > 0L) {
    .ob_warn(sprintf(
      paste(
        "Fewer than two distinct non-missing levels remain after pooling",
        "levels with fewer than %d rows; reported with a single bin: %s."
      ),
      as.integer(min_level_count), paste(pooled, collapse = ", ")
    ), "obwoe_single_bin", features = single_bin[pooled])
  }
  invisible(NULL)
}


# Warning with an extra condition class, so callers can catch it by class;
# `...` adds data fields to the condition.
.ob_warn <- function(text, class, ...) {
  cond <- structure(
    class = c(class, "warning", "condition"),
    list(message = text, call = NULL, ...)
  )
  warning(cond)
}


# One warning for the features whose binning failed: `failed` holds the
# reason of each, named by feature (condition class "obwoe_binning_failed").
.ob_failure_warning <- function(failed) {
  if (length(failed) == 0L) {
    return(invisible(NULL))
  }
  why <- sub("\\.+$", "", unname(failed))
  .ob_warn(sprintf(
    "Binning failed for %d feature(s): %s.", length(failed),
    paste(sprintf("%s (%s)", names(failed), why), collapse = ", ")
  ), "obwoe_binning_failed", failures = failed)
}


# One warning for the features that miss the binning constraints (class
# "obwoe_constraints_not_met") and one for those that miss the requested
# monotonic trend (class "obwoe_trend_not_met").
.ob_constraint_warnings <- function(unmet, trend_unmet, trend) {
  if (length(unmet) > 0L) {
    .ob_warn(sprintf(
      paste(
        "%d feature(s) do not meet the binning constraints (see summary",
        "columns min_bin_pct, n_bins_below_cutoff, monotonic, constraints_met;",
        "control.obwoe(enforce_constraints = TRUE) merges bins below",
        "bin_cutoff): %s."
      ),
      length(unmet), paste(unmet, collapse = ", ")
    ), "obwoe_constraints_not_met", features = unmet)
  }
  if (length(trend_unmet) > 0L) {
    .ob_warn(sprintf(
      "The event rate does not follow monotonic_trend = \"%s\" for: %s.",
      trend, paste(trend_unmet, collapse = ", ")
    ), "obwoe_trend_not_met", features = trend_unmet, trend = trend)
  }
  invisible(NULL)
}


#' Missing-value, special-value and pooled-level bins of a fitted feature
#'
#' @param res One feature of an \code{obwoe} object, or a stored
#'   \code{step_obwoe} result.
#' @param sep Separator of merged categorical bin labels.
#'
#' @details
#' Results that carry \code{is_na_bin} are "flagged": their missing-value bin
#' is the one it marks, their special-value bins those \code{is_special_bin}
#' marks (none when the field is absent), and their pooled-level bin is the
#' bin whose categories include \code{other_label}. Results without
#' \code{is_na_bin} use the label-based rules of the scoring functions and
#' have no special-value bins.
#'
#' @return A list with \code{flagged} (logical), \code{na} and \code{other}
#'   (bin indices, \code{NA} when absent), \code{special} (bin indices) and
#'   \code{special_value} (their codes).
#' @keywords internal
#' @noRd
.ob_special_bins <- function(res, sep) {
  flag <- res$is_na_bin
  k <- length(res$bin)
  if (is.null(flag) || length(flag) != k) {
    return(list(
      flagged = FALSE, na = NA_integer_, other = NA_integer_,
      special = integer(0), special_value = numeric(0)
    ))
  }
  flag <- as.logical(flag)
  na <- which(flag)
  na <- if (length(na) > 0L) na[1L] else NA_integer_
  sp <- res$is_special_bin
  sp <- if (length(sp) == k) which(as.logical(sp)) else integer(0)
  sv <- if (length(sp) > 0L) as.numeric(res$special_value)[sp] else numeric(0)
  other <- NA_integer_
  lab <- res$other_label
  if (identical(res$type, "categorical") && length(lab) == 1L && !is.na(lab)) {
    parts <- .ob_split_categories(res$bin, sep)
    hit <- which(!flag & vapply(parts, function(p) lab %in% p, logical(1)))
    if (length(hit) > 0L) other <- hit[1L]
  }
  list(flagged = TRUE, na = na, other = other, special = sp, special_value = sv)
}


#' Interval, special-value and missing-value bins of a numerical result
#'
#' @param res One numerical feature of an \code{obwoe} object, a stored
#'   \code{step_obwoe} result, or an \code{obwoe_sql()} specification.
#'
#' @details
#' Flagged results (see \code{.ob_special_bins()}) read the flags; other
#' results have no special-value bins, and their missing-value bin is a
#' trailing bin found by \code{.ob_numeric_na_bin()}.
#'
#' @return A list with \code{interval} (indices of the bins of the
#'   intervals of \code{cutpoints}, in order), \code{special},
#'   \code{special_value} and \code{na} (index or \code{NA}).
#' @keywords internal
#' @noRd
.ob_numeric_layout <- function(res) {
  k <- length(res$bin)
  sp <- .ob_special_bins(res, "%;%")
  na <- if (sp$flagged) sp$na else .ob_numeric_na_bin(res$bin, res$cutpoints)
  list(
    interval = setdiff(seq_len(k), c(sp$special, na)),
    special = sp$special, special_value = sp$special_value, na = na
  )
}


#' Bins and WoE of new values for a flagged fitted feature
#'
#' @param res One flagged feature result (see \code{.ob_special_bins()}).
#' @param vals The values to score.
#' @param sep Separator of merged categorical bin labels.
#' @param na_woe WoE for a missing value when there is no missing-value bin.
#' @param unseen_woe WoE for a category in no bin when there is no
#'   pooled-level bin.
#'
#' @details
#' Numerical values equal to the code of a special-value bin map to that bin;
#' the others map to the intervals \code{(lower, upper]} of the cut points.
#' Categorical values map to the bin listing them; a category in no
#' bin (pooled at fit time or unseen) maps to the pooled-level bin. Missing
#' values, and the categorical level \code{"NA"}, map to the missing-value
#' bin.
#'
#' @return A list with \code{bin}, \code{woe} and \code{n_na_fallback} (rows
#'   scored at \code{na_woe}), or \code{NULL} when the cut points do not
#'   match the bins.
#' @keywords internal
#' @noRd
.ob_map_flagged <- function(res, vals, sep, na_woe, unseen_woe) {
  sp <- .ob_special_bins(res, sep)
  bins <- as.character(res$bin)
  woe <- as.numeric(res$woe)
  keep <- if (is.na(sp$na)) seq_along(bins) else seq_along(bins)[-sp$na]

  if (identical(res$type, "numerical")) {
    v <- if (is.factor(vals)) as.numeric(as.character(vals)) else as.numeric(vals)
    miss <- is.na(v)
    keep <- setdiff(keep, sp$special)
    cp <- res$cutpoints
    cp <- if (is.null(cp)) numeric(0) else sort(unique(as.numeric(cp)))
    if (length(cp) + 1L != length(keep)) {
      return(NULL)
    }
    idx <- keep[.ob_interval_index(v, cp)]
    # Exact equality with a special code comes before the intervals.
    hit <- match(v, sp$special_value)
    idx[!is.na(hit)] <- sp$special[hit[!is.na(hit)]]
    unseen <- rep(FALSE, length(v))
  } else {
    x <- enc2utf8(as.character(vals))
    miss <- is.na(x) | x == "NA"
    parts <- .ob_split_categories(bins, sep)
    parts[setdiff(seq_along(bins), keep)] <- list(character(0))
    keys <- unlist(parts, use.names = FALSE)
    owner <- rep.int(seq_along(bins), lengths(parts))
    first <- !duplicated(keys)
    idx <- owner[first][match(x, keys[first])]
    idx[miss] <- NA_integer_
    unseen <- !miss & is.na(idx)
    if (!is.na(sp$other)) idx[unseen] <- sp$other
  }
  if (!is.na(sp$na)) idx[miss] <- sp$na

  out_woe <- woe[idx]
  out_woe[is.na(idx) & miss] <- as.numeric(na_woe)
  out_woe[is.na(idx) & unseen] <- as.numeric(unseen_woe)
  list(
    bin = bins[idx], woe = out_woe,
    n_na_fallback = sum(miss & is.na(idx))
  )
}


# Warning for missing values scored at na_woe, one per call.
.ob_warn_na_fallback <- function(n_na, na_woe) {
  n_na <- n_na[n_na > 0L]
  if (length(n_na) == 0L) {
    return(invisible(NULL))
  }
  .ob_warn(sprintf(
    "NA values in features without a missing-value bin were scored at na_woe = %s: %s.",
    format(na_woe), paste(sprintf("%s (%d rows)", names(n_na), n_na), collapse = ", ")
  ), "obwoe_na_fallback")
}


#' @title Internal Algorithm Dispatcher
#' @keywords internal
.dispatch_algorithm <- function(feat_type, algorithm, target_vec, feat_vec,
                                min_bins, max_bins, control,
                                target_type = "binary",
                                algorithm_args = list()) {
  algo <- algorithm

  # Get algorithm registry
  registry <- .get_algorithm_registry()

  if (!algo %in% names(registry)) {
    stop(sprintf("Unknown algorithm: '%s'", algo))
  }

  info <- registry[[algo]]

  # Check compatibility
  if (feat_type == "numerical" && !info$numerical) {
    stop(sprintf("Algorithm '%s' does not support numerical features.", algo))
  }
  if (feat_type == "categorical" && !info$categorical) {
    stop(sprintf("Algorithm '%s' does not support categorical features.", algo))
  }
  # Only the multinomial engines accept a target with more than two classes,
  # and they require one.
  if (identical(target_type, "multinomial") && !isTRUE(info$multinomial)) {
    stop(sprintf(
      "Algorithm '%s' does not support a multinomial target.", algo
    ))
  }
  if (isTRUE(info$multinomial) && !identical(target_type, "multinomial")) {
    stop(.ob_mwoe_binary_message(), call. = FALSE)
  }

  # Prepare arguments
  args <- list(
    target = target_vec,
    feature = if (feat_type == "categorical") enc2utf8(as.character(feat_vec)) else as.numeric(feat_vec),
    min_bins = min_bins,
    max_bins = max_bins,
    bin_cutoff = control$bin_cutoff,
    max_n_prebins = control$max_n_prebins,
    convergence_threshold = control$convergence_threshold,
    max_iterations = control$max_iterations
  )

  # Add categorical-specific args
  if (feat_type == "categorical") {
    args$bin_separator <- control$bin_separator
  }

  fn <- .ob_engine_function(algo, feat_type)
  if (is.null(fn)) {
    stop(sprintf(
      "Function '%s' not found for algorithm '%s'.",
      .ob_engine_name(algo, feat_type), algo
    ))
  }

  # Filter args to match function signature
  fn_args <- names(formals(fn))
  args <- args[names(args) %in% fn_args]

  # Engine arguments of the caller. Names that exist only for the other
  # feature type of the same algorithm are dropped here.
  if (length(algorithm_args) > 0L) {
    extra <- algorithm_args[names(algorithm_args) %in% fn_args]
    args[names(extra)] <- extra
  }

  # Numerical dmiv returns standard WoE as its engine WoE. The categorical
  # engine orders its bins by its WoE before merging, so bin_method can
  # change its groups; it keeps "woe1" there.
  if (identical(algo, "dmiv") && "bin_method" %in% fn_args &&
    !"bin_method" %in% names(algorithm_args)) {
    args$bin_method <- if (feat_type == "numerical") "woe" else "woe1"
  }

  # The requested monotonic trend, as the engine's own argument.
  mono <- .ob_monotonic_args(
    algo, feat_type,
    .ob_control_value(control, "monotonic_trend")
  )
  args[names(mono)] <- mono

  # Call function
  do.call(fn, args)
}


# Error message for jedi_mwoe with a binary target.
.ob_mwoe_binary_message <- function() {
  paste(
    "Algorithm 'jedi_mwoe' requires a target with three or more classes;",
    "use 'jedi' for a binary target."
  )
}

# Name of the engine function of an algorithm for one feature type.
.ob_engine_name <- function(algorithm, feat_type) {
  paste0(
    if (feat_type == "numerical") "ob_numerical_" else "ob_categorical_",
    algorithm
  )
}

# Engine function of an algorithm for one feature type, or NULL.
.ob_engine_function <- function(algorithm, feat_type) {
  ns <- asNamespace("OptimalBinningWoE")
  fn_name <- .ob_engine_name(algorithm, feat_type)
  if (exists(fn_name, envir = ns, inherits = FALSE)) {
    return(get(fn_name, envir = ns, inherits = FALSE))
  }
  NULL
}

# Feature types an algorithm supports, from the registry.
.ob_algorithm_types <- function(algorithm) {
  info <- .get_algorithm_registry()[[algorithm]]
  if (is.null(info)) {
    return(character(0))
  }
  c("numerical", "categorical")[c(isTRUE(info$numerical), isTRUE(info$categorical))]
}


# Values of control.obwoe(monotonic_trend = ).
.ob_monotonic_trends <- function() {
  c("engine", "auto", "ascending", "descending", "none", "peak", "valley")
}

#' Engine arguments that implement each monotonic trend
#'
#' One entry per engine (feature type, algorithm) that has a shape argument:
#' the argument name and, for each value of
#' \code{control.obwoe(monotonic_trend = )} the engine can honor, the value
#' passed to that argument. Engines and values absent from the table cannot
#' honor the request.
#'
#' @return A list with elements \code{numerical} and \code{categorical}, each
#'   a named list of \code{list(argument = , values = list(<trend> = <value>))}.
#' @keywords internal
#' @noRd
.ob_monotonic_map <- function() {
  # Logical switch: TRUE enforces a monotone trend whose direction the
  # engine chooses from the data; FALSE imposes no shape.
  switch_arg <- function(arg) {
    list(argument = arg, values = list(auto = TRUE, none = FALSE))
  }
  dp_values <- list(
    auto = "auto", ascending = "ascending",
    descending = "descending", none = "none"
  )
  list(
    numerical = list(
      bb = switch_arg("is_monotonic"),
      dmiv = switch_arg("is_monotonic"),
      dp = list(argument = "monotonic_trend", values = dp_values),
      ewb = switch_arg("is_monotonic"),
      fast_mdlp = switch_arg("force_monotonicity"),
      # FALSE fixes the increasing direction; it never removes the constraint.
      ir = list(
        argument = "auto_monotonicity",
        values = list(auto = TRUE, ascending = FALSE)
      ),
      kmb = switch_arg("enforce_monotonic"),
      ldb = switch_arg("enforce_monotonic"),
      lpdb = switch_arg("enforce_monotonic"),
      # 0 chooses the direction, 1 increasing, -1 decreasing; no "off" value.
      mblp = list(
        argument = "force_monotonic_direction",
        values = list(auto = 0L, ascending = 1L, descending = -1L)
      ),
      orbe = list(
        argument = "monotonic_trend",
        values = list(
          auto = "auto", ascending = "ascending", descending = "descending",
          none = "none", peak = "peak", valley = "valley"
        )
      ),
      sketch = switch_arg("monotonic"),
      udt = list(
        argument = "monotonicity_direction",
        values = list(
          auto = "auto", ascending = "increasing",
          descending = "decreasing", none = "none"
        )
      )
    ),
    categorical = list(
      dp = list(argument = "monotonic_trend", values = dp_values)
    )
  )
}

# Engines that honor one trend, as "id (type, type)" strings.
.ob_monotonic_engines <- function(trend) {
  map <- .ob_monotonic_map()
  hits <- list()
  for (type in names(map)) {
    for (algo in names(map[[type]])) {
      if (!is.null(map[[type]][[algo]]$values[[trend]])) {
        hits[[algo]] <- c(hits[[algo]], type)
      }
    }
  }
  if (length(hits) == 0L) {
    return("none")
  }
  hits <- hits[order(names(hits))]
  paste(sprintf("%s (%s)", names(hits), vapply(hits, paste, "", collapse = ", ")),
    collapse = ", "
  )
}

# Engine argument for a requested trend: an empty list for "engine", a
# one-element named list otherwise, or an error when the engine cannot honor it.
.ob_monotonic_args <- function(algorithm, feat_type, trend) {
  if (is.null(trend) || identical(trend, "engine")) {
    return(list())
  }
  entry <- .ob_monotonic_map()[[feat_type]][[algorithm]]
  value <- if (is.null(entry)) NULL else entry$values[[trend]]
  if (is.null(value)) {
    stop(sprintf(
      "Algorithm '%s' (%s) cannot honor monotonic_trend = '%s'. Engines that can: %s.",
      algorithm, feat_type, trend, .ob_monotonic_engines(trend)
    ), call. = FALSE)
  }
  stats::setNames(list(value), entry$argument)
}

#' Table of the monotonic trends each engine honors
#'
#' @return A data frame with one row per engine that has a shape argument:
#'   \code{algorithm}, \code{type}, \code{argument}, \code{default} (the
#'   engine's default, used by \code{"engine"}) and one column per trend
#'   holding the value passed, or \code{NA} when the trend cannot be honored.
#' @keywords internal
#' @noRd
.ob_monotonic_table <- function() {
  map <- .ob_monotonic_map()
  trends <- setdiff(.ob_monotonic_trends(), "engine")
  rows <- list()
  for (type in names(map)) {
    for (algo in names(map[[type]])) {
      entry <- map[[type]][[algo]]
      fn <- .ob_engine_function(algo, type)
      dflt <- eval(formals(fn)[[entry$argument]])
      row <- data.frame(
        algorithm = algo, type = type, argument = entry$argument,
        default = deparse(dflt[1L]), stringsAsFactors = FALSE
      )
      for (tr in trends) {
        v <- entry$values[[tr]]
        row[[tr]] <- if (is.null(v)) NA_character_ else deparse(v)
      }
      rows[[length(rows) + 1L]] <- row
    }
  }
  out <- do.call(rbind, rows)
  out[order(out$algorithm, out$type), , drop = FALSE]
}


# Engine arguments obwoe() sets itself, with the argument that controls each.
.ob_reserved_engine_args <- function() {
  c(
    feature = "obwoe(feature = )",
    target = "obwoe(target = )",
    min_bins = "obwoe(min_bins = )",
    max_bins = "obwoe(max_bins = )",
    bin_cutoff = "control.obwoe(bin_cutoff = )",
    max_n_prebins = "control.obwoe(max_n_prebins = )",
    convergence_threshold = "control.obwoe(convergence_threshold = )",
    max_iterations = "control.obwoe(max_iterations = )",
    bin_separator = "control.obwoe(bin_separator = )"
  )
}

#' Validate the engine arguments of one obwoe() call
#'
#' Checks \code{algorithm_args} against the engine functions of
#' \code{algorithm} (both feature types when the algorithm has both), rejects
#' arguments that \code{obwoe()} sets itself and the engine's shape argument
#' when \code{monotonic_trend} also sets it, and checks that every feature
#' type in \code{feat_types} can honor \code{monotonic_trend}.
#'
#' @return \code{algorithm_args} (an empty list for \code{NULL}).
#' @keywords internal
#' @noRd
.ob_check_engine_options <- function(algorithm_args, algorithm,
                                     feat_types = character(0),
                                     monotonic_trend = "engine") {
  if (is.null(algorithm_args)) algorithm_args <- list()
  if (!is.list(algorithm_args) || is.data.frame(algorithm_args) ||
    inherits(algorithm_args, "obwoe_control")) {
    stop("'algorithm_args' must be a named list.", call. = FALSE)
  }
  algorithm_args <- unclass(algorithm_args)
  nm <- names(algorithm_args)
  if (length(algorithm_args) > 0L &&
    (is.null(nm) || anyNA(nm) || any(!nzchar(nm)))) {
    stop("Every element of 'algorithm_args' must be named.", call. = FALSE)
  }
  if (anyDuplicated(nm)) {
    stop(sprintf(
      "Duplicated name(s) in 'algorithm_args': %s.",
      paste(unique(nm[duplicated(nm)]), collapse = ", ")
    ), call. = FALSE)
  }
  reserved <- .ob_reserved_engine_args()
  taken <- intersect(nm, names(reserved))
  if (length(taken) > 0L) {
    stop(sprintf(
      "'algorithm_args' cannot set %s. Use %s instead.",
      paste(sprintf("'%s'", taken), collapse = ", "),
      paste(unique(reserved[taken]), collapse = ", ")
    ), call. = FALSE)
  }

  # An unknown algorithm is reported per feature by .dispatch_algorithm().
  types <- .ob_algorithm_types(algorithm)
  if (length(types) == 0L) {
    return(algorithm_args)
  }

  if (length(algorithm_args) > 0L) {
    fns <- lapply(types, function(tp) .ob_engine_function(algorithm, tp))
    known <- unique(unlist(lapply(fns, function(f) names(formals(f)))))
    unknown <- setdiff(nm, known)
    if (length(unknown) > 0L) {
      stop(sprintf(
        "Argument(s) %s are not arguments of %s.",
        paste(unknown, collapse = ", "),
        paste0(vapply(types, function(tp) .ob_engine_name(algorithm, tp), ""),
          "()",
          collapse = " or "
        )
      ), call. = FALSE)
    }
  }

  if (!identical(monotonic_trend, "engine")) {
    map <- .ob_monotonic_map()
    shape_args <- unlist(lapply(types, function(tp) map[[tp]][[algorithm]]$argument))
    clash <- intersect(nm, shape_args)
    if (length(clash) > 0L) {
      stop(sprintf(
        paste(
          "'algorithm_args' sets '%s' and control.obwoe(monotonic_trend = '%s')",
          "sets it too. Use one of the two."
        ),
        clash[1L], monotonic_trend
      ), call. = FALSE)
    }
    for (tp in intersect(unique(feat_types), types)) {
      .ob_monotonic_args(algorithm, tp, monotonic_trend)
    }
  }

  algorithm_args
}


#' @title Get Algorithm Registry
#' @keywords internal
.get_algorithm_registry <- function() {
  list(
    # Both numerical and categorical
    cm = list(numerical = TRUE, categorical = TRUE, multinomial = FALSE),
    dmiv = list(numerical = TRUE, categorical = TRUE, multinomial = FALSE),
    dp = list(numerical = TRUE, categorical = TRUE, multinomial = FALSE),
    fetb = list(numerical = TRUE, categorical = TRUE, multinomial = FALSE),
    jedi = list(numerical = TRUE, categorical = TRUE, multinomial = FALSE),
    jedi_mwoe = list(numerical = TRUE, categorical = TRUE, multinomial = TRUE),
    mob = list(numerical = TRUE, categorical = TRUE, multinomial = FALSE),
    orbe = list(numerical = TRUE, categorical = TRUE, multinomial = FALSE),
    sketch = list(numerical = TRUE, categorical = TRUE, multinomial = FALSE),
    udt = list(numerical = TRUE, categorical = TRUE, multinomial = FALSE),

    # Categorical only
    gmb = list(numerical = FALSE, categorical = TRUE, multinomial = FALSE),
    ivb = list(numerical = FALSE, categorical = TRUE, multinomial = FALSE),
    mba = list(numerical = FALSE, categorical = TRUE, multinomial = FALSE),
    milp = list(numerical = FALSE, categorical = TRUE, multinomial = FALSE),
    sab = list(numerical = FALSE, categorical = TRUE, multinomial = FALSE),
    sblp = list(numerical = FALSE, categorical = TRUE, multinomial = FALSE),
    swb = list(numerical = FALSE, categorical = TRUE, multinomial = FALSE),

    # Numerical only
    bb = list(numerical = TRUE, categorical = FALSE, multinomial = FALSE),
    ewb = list(numerical = TRUE, categorical = FALSE, multinomial = FALSE),
    fast_mdlp = list(numerical = TRUE, categorical = FALSE, multinomial = FALSE),
    ir = list(numerical = TRUE, categorical = FALSE, multinomial = FALSE),
    kmb = list(numerical = TRUE, categorical = FALSE, multinomial = FALSE),
    ldb = list(numerical = TRUE, categorical = FALSE, multinomial = FALSE),
    lpdb = list(numerical = TRUE, categorical = FALSE, multinomial = FALSE),
    mblp = list(numerical = TRUE, categorical = FALSE, multinomial = FALSE),
    mdlp = list(numerical = TRUE, categorical = FALSE, multinomial = FALSE),
    mrblp = list(numerical = TRUE, categorical = FALSE, multinomial = FALSE),
    oslp = list(numerical = TRUE, categorical = FALSE, multinomial = FALSE),
    ubsd = list(numerical = TRUE, categorical = FALSE, multinomial = FALSE)
  )
}

# Search mechanism of each engine, per feature type, and whether that search
# is exact: c(mechanism, exact) for each supported type, NULL otherwise.
# "Exact" means the engine finds the best contiguous partition of its ordered
# pre-bins under its own objective for each number of bins it considers.
.ob_algorithm_mechanisms <- function() {
  exact_dp <- "exact dynamic programming"
  bayes <- "exact Bayesian score maximization"
  entropy <- "recursive entropy partitioning"
  stat <- "statistical merging"
  init <- "distribution-based initialization"
  density <- "density-based"
  diverg <- "divergence-driven merging"
  greedy <- "greedy merging under an IV or WoE criterion"
  e <- function(m) list(mechanism = m, exact = TRUE)
  g <- function(m) list(mechanism = m, exact = FALSE)
  list(
    numerical = list(
      bb = g(greedy),
      cm = g(stat),
      dmiv = g(diverg),
      dp = g(greedy),
      ewb = g(init),
      fast_mdlp = g(entropy),
      fetb = g(stat),
      ir = g("isotonic regression"),
      jedi = g(greedy),
      jedi_mwoe = g(greedy),
      kmb = g(init),
      ldb = g(density),
      lpdb = g(density),
      mblp = g(greedy),
      mdlp = g("bottom-up MDL cost"),
      mob = g(greedy),
      mrblp = g(greedy),
      orbe = e(bayes),
      oslp = g(greedy),
      # Exact DP over the slots between quantile-sketch candidate cuts.
      sketch = e(exact_dp),
      ubsd = g(init),
      udt = g(entropy)
    ),
    categorical = list(
      cm = g(stat),
      dmiv = g(diverg),
      dp = e(exact_dp),
      fetb = g(stat),
      gmb = g(greedy),
      ivb = e(exact_dp),
      jedi = g(greedy),
      jedi_mwoe = g(greedy),
      mba = g(greedy),
      milp = g(greedy),
      mob = g(greedy),
      orbe = e(bayes),
      sab = e(exact_dp),
      sblp = e(exact_dp),
      # Count-Min sketch picks the heavy hitters; greedy IV merging follows.
      sketch = g("streaming summaries"),
      swb = g(diverg),
      udt = g(diverg)
    )
  )
}


#' @title Control Parameters for Optimal Binning Algorithms
#'
#' @description
#' Constructs a validated list of control parameters for the \code{\link{obwoe}}
#' master interface. These parameters govern the behavior of all supported
#' binning algorithms, including convergence criteria, minimum bin sizes,
#' and optimization limits.
#'
#' @param bin_cutoff Numeric value in \eqn{(0, 1)} specifying the minimum
#'   proportion of the observations the engine bins (neither missing nor
#'   special) that a bin should contain.
#'   Engines aim for it in their own ways and some return smaller bins;
#'   \code{\link{obwoe}} reports such bins (see "Binning constraints" there)
#'   and merges them when \code{enforce_constraints = TRUE}. Serves as a
#'   regularization mechanism to prevent overfitting and ensure statistical
#'   stability of WoE estimates. Recommended range: 0.02 to 0.10 for numerical features. For
#'   categorical features with many levels the default can cost predictive
#'   power: compare lower values on held-out data (see Details).
#'   Default is 0.05 (5\%).
#'
#' @param max_n_prebins Integer specifying the maximum number of initial bins
#'   created before optimization. For high-cardinality categorical features,
#'   categories with similar event rates are pre-merged until this limit is
#'   reached. Higher values preserve more granularity but increase computational
#'   cost. Typical range: 10 to 50. Default is 20.
#'
#' @param convergence_threshold Numeric value specifying the tolerance for
#'   algorithm convergence. Iteration stops when the absolute change in
#'   Information Value between successive iterations falls below this threshold:
#'   \eqn{|IV_{t} - IV_{t-1}| < \epsilon}. Smaller values yield more precise
#'   solutions at higher computational cost. Typical range: \eqn{10^{-4}} to
#'   \eqn{10^{-8}}. Default is \eqn{10^{-6}}.
#'
#' @param max_iterations Integer specifying the maximum number of optimization
#'   iterations. Prevents infinite loops in degenerate cases. If the algorithm
#'   does not converge within this limit, it returns the best solution found.
#'   Typical range: 100 to 10000. Default is 1000.
#'
#' @param bin_separator Character string used to concatenate category names
#'   when multiple categories are merged into a single bin. Should be a string
#'   unlikely to appear in actual category names. Default is \code{"\%;\%"}.
#'
#' @param verbose Logical indicating whether to print progress messages during
#'   feature processing. Useful for debugging or monitoring long-running jobs.
#'   Default is \code{FALSE}.
#'
#' @param monotonic_trend Character string. Shape requested for the WoE
#'   across bins, translated into each engine's own argument:
#'   \describe{
#'     \item{\code{"engine"}}{(default) passes nothing, so every engine runs
#'       with its own default.}
#'     \item{\code{"auto"}}{monotone, in the direction the engine chooses
#'       from the data.}
#'     \item{\code{"ascending"}, \code{"descending"}}{monotone in the given
#'       direction (WoE increasing or decreasing along the bins).}
#'     \item{\code{"none"}}{no shape constraint.}
#'     \item{\code{"peak"}, \code{"valley"}}{increasing then decreasing, or
#'       decreasing then increasing.}
#'   }
#'   A value other than \code{"engine"} that the chosen engine cannot honor
#'   is an error; it is never replaced by a different request. The table of
#'   engines and the values they honor is in the "Monotonic trend" section of
#'   \code{\link{obwoe}}.
#'
#' @param woe_smoothing Single finite number \eqn{a \ge 0}. Smoothing
#'   constant of the reported WoE and IV. With \eqn{b_j} events and
#'   \eqn{g_j} non-events in bin \eqn{j} of \eqn{J} (the special-value and
#'   missing-value bins included), \eqn{B = \sum b_j} and \eqn{G = \sum g_j},
#'   \eqn{p_j = (b_j + a)/(B + aJ)}, \eqn{q_j = (g_j + a)/(G + aJ)},
#'   \eqn{WoE_j = \ln(p_j/q_j)} and \eqn{IV_j = (p_j - q_j) WoE_j}. The
#'   value 0 gives the unsmoothed definition: a bin without events or
#'   without non-events then has \code{NA} WoE and IV, the feature has
#'   \code{NA} total IV, and a warning names it. Negative values are an
#'   error. Default is 0.5.
#'
#' @param min_level_count Single non-negative integer. Levels of a
#'   categorical feature with fewer non-missing rows than this are pooled
#'   into one level labeled \code{"(other)"} before the engine runs (a suffix
#'   is added if a real level already has that label); the pooled level takes
#'   part in the search as a normal level. \code{\link{obwoe_apply}},
#'   \code{bake()} and \code{\link{obwoe_sql}} map the pooled levels and
#'   levels unseen at fit time to the bin that holds \code{"(other)"}.
#'   The same threshold applies to the missing-value bin of every feature,
#'   numerical or categorical: with fewer rows than this, the bin keeps its
#'   counts but gets WoE 0 and IV 0 (\code{neutral_na_bin}), so missing
#'   values are scored neutrally. \code{0} disables both rules.
#'   Default is 20.
#'
#' @param enforce_constraints Single logical. If \code{TRUE}, after the
#'   engine returns, the smallest engine bin holding less than
#'   \code{bin_cutoff} of the rows the engine binned (the first one on ties)
#'   is merged into the bin with the closest event rate: one of its two neighbors for a
#'   numerical feature, any other bin for a categorical one. Ties go to the
#'   smaller bin, then to the earlier one; for a multinomial target the
#'   distance is the total variation distance between the class shares. This
#'   repeats until no bin is below the cutoff or \code{min_bins} bins remain.
#'   The special-value and missing-value bins are never merged. A merge
#'   drops the cut point
#'   between the two bins (numerical) or joins their level sets
#'   (categorical); labels, counts, WoE and IV are then recomputed, the
#'   engine's per-bin values (\code{woe_engine}, \code{iv_engine} and the
#'   other engine fields) are \code{NA} for merged bins, \code{total_iv_engine}
#'   keeps the engine's total, and the number of merges is reported as
#'   \code{n_post_merges}. \code{FALSE} (default) keeps the engine's
#'   partition.
#'
#' @param special_values Special codes of numerical features, such as
#'   \code{-1} for "not applicable" or \code{999999} for "not informed".
#'   \code{NULL} (default) declares none; a numeric vector declares the same
#'   codes for every numerical feature; a named list of numeric vectors
#'   declares codes per feature (features not named get none); a named
#'   vector is an error. Codes must be finite, not missing and distinct; the names of a list must be features
#'   of the \code{obwoe()} call, and naming a categorical feature is an
#'   error (a numeric vector is not applied to categorical features). Rows
#'   whose value equals a code (exact equality of doubles) are set aside
#'   before the engine runs, like missing values, and each code present in
#'   the data gets a bin of its own, labeled \code{"special:<value>"}, that
#'   is never merged. See "Missing and special values" in
#'   \code{\link{obwoe}}.
#'
#' @param ... Not used. Any argument not listed above is an error; arguments
#'   of a specific engine go through \code{obwoe(algorithm_args = list(...))}.
#'
#' @return An S3 object of class \code{"obwoe_control"} containing all specified
#'   parameters. This object is validated and can be passed directly to
#'   \code{\link{obwoe}}.
#'
#' @details
#' \subsection{Parameter Impact on Results}{
#'
#' \strong{bin_cutoff}: Lower values allow smaller bins, which may capture
#' subtle patterns but risk unstable WoE estimates. The variance of WoE
#' estimates increases as \eqn{1/n_i} where \eqn{n_i} is the bin size.
#' \code{obwoe()} reports every WoE with the Laplace smoothing set by
#' \code{woe_smoothing}, which keeps small bins finite. A larger
#' \code{woe_smoothing} pulls the event and non-event shares of every bin toward
#' \eqn{1/J}, so all WoE values tend to 0 as it grows, although a single bin's
#' WoE need not move toward 0 at every step. The smoothing each
#' engine applies internally affects only \code{woe_engine} and
#' \code{iv_engine}.
#'
#' \strong{bin_cutoff and high-cardinality categorical features}: the default of
#' 0.05 is not neutral for a categorical feature with many levels. In
#' \code{jedi}, the default engine, levels that hold less than \code{bin_cutoff}
#' of the rows are pooled into one bin before the optimization, whatever their
#' event rates (the \code{min_bins} most frequent rare levels keep bins of their
#' own). Other engines treat rare levels in their own ways, for example by
#' merging a rare level with the level of closest event rate. The pooled bin can
#' be very heterogeneous, and it costs IV, in-sample as well as on new data.
#'
#' In a census-income case study (UCI Census-Income (KDD) data,
#' \doi{10.24432/C5N30T}; target income above 50,000, 143,531 adults in the
#' fitting sample, IV measured on the held-out file, \code{jedi} with \code{min_bins = 2}
#' and \code{max_bins = 6}), 11 of the 16 education levels were pooled into one
#' bin, putting "Less than 1st grade" (0.1\% events) together with "Doctorate
#' degree" (52\%). Held-out IV for education was 0.67 at \code{bin_cutoff = 0.05}
#' and 1.27 at 0.005; for the 47-level detailed occupation it was 0.97 and 1.64.
#'
#' Any other default would move the fitted cut points of every feature, so the
#' cutoff is a per-feature choice: for a categorical feature with many levels,
#' fit at a few cutoffs (for example 0.05, 0.02 and 0.005) and compare the IV on
#' held-out data. In-sample IV cannot warn
#' you off a cutoff that is too low, because smaller bins never lower it. Stop
#' lowering the cutoff once the held-out IV stops improving: bins of fewer
#' than ~30 observations give unstable WoE estimates.
#'
#' \strong{max_n_prebins}: Critical for categorical features with many levels.
#' If a feature has 100 categories, setting \code{max_n_prebins = 20} will
#' pre-merge similar categories into 20 groups before optimization.
#'
#' For \emph{numerical} features this parameter is a modeling decision, not an
#' implementation detail, and the default of 20 is not neutral. Pre-binning runs
#' before any algorithm sees the data, so a heavy-tailed variable whose signal
#' sits in the upper tail can have that tail smeared across a single quantile
#' cell and lost before optimization begins. The effect is silent: the fit
#' reports \code{converged = TRUE} and no warning.
#'
#' Benchmarks on two open datasets (76,020 x 369 and 590,540 x 454, five-fold
#' held-out IV, \code{min_bins} and \code{max_bins} held fixed) show the size
#' of it. Raising \code{max_n_prebins} from 20 to 200 moved the median
#' held-out IV of heavy-tailed numerical predictors by \strong{+129\%} and
#' \strong{+39\%} respectively, while leaving discrete and categorical
#' predictors untouched. The bin count barely moved, so this is the placement
#' of cut points changing, not extra splits.
#'
#' It moves results in \strong{both} directions, so no larger default is
#' better for every predictor. On one of the two benchmarks, raising it improved the portfolio
#' but cost 15\% of held-out IV on the twenty-five strongest predictors --
#' exactly the ones a scorecard would keep -- while inflating IV on weak
#' predictors no model would select. No cheap rule separated the two cases:
#' gating on the tail ratio worked cleanly on one dataset and captured almost
#' nothing on the other, and for roughly half of all predictors the default of
#' 20 was already the best value tested.
#'
#' The practical advice is therefore per-variable rather than global: leave the
#' default, and tune it against \emph{held-out} data for continuous predictors
#' with a long tail. Tuning on in-sample IV will always favor more resolution
#' and is not evidence of anything.
#'
#' \strong{convergence_threshold}: Trade-off between precision and speed.
#' For exploratory analysis, \eqn{10^{-4}} is sufficient. For production
#' models requiring reproducibility, use \eqn{10^{-8}} or smaller.
#' }
#'
#' @seealso \code{\link{obwoe}} for the main binning interface.
#'
#' @examples
#' # Default control parameters
#' ctrl_default <- control.obwoe()
#' print(ctrl_default)
#'
#' # Conservative settings for production
#' ctrl_production <- control.obwoe(
#'   bin_cutoff = 0.03,
#'   max_n_prebins = 30,
#'   convergence_threshold = 1e-8,
#'   max_iterations = 5000
#' )
#'
#' # Aggressive settings for exploration
#' ctrl_explore <- control.obwoe(
#'   bin_cutoff = 0.01,
#'   max_n_prebins = 50,
#'   convergence_threshold = 1e-4,
#'   max_iterations = 500
#' )
#'
#' @export
control.obwoe <- function(bin_cutoff = 0.05,
                          max_n_prebins = 20,
                          convergence_threshold = 1e-6,
                          max_iterations = 1000,
                          bin_separator = "%;%",
                          verbose = FALSE,
                          monotonic_trend = "engine",
                          woe_smoothing = 0.5,
                          min_level_count = 20L,
                          enforce_constraints = FALSE,
                          special_values = NULL,
                          ...) {
  # `...` exists only to name unknown arguments in the error message. Names
  # are read from the call itself so that partial names (e.g. `bin_cut`) are
  # rejected instead of matched; positional arguments are unaffected.
  dots <- match.call(expand.dots = FALSE)$...
  call_names <- names(sys.call())[-1L]
  formal_names <- setdiff(names(formals(sys.function())), "...")
  unknown <- call_names[nzchar(call_names) & !call_names %in% formal_names]
  dot_names <- names(dots)
  if (is.null(dot_names)) dot_names <- rep("", length(dots))
  unknown <- c(unknown, rep("<unnamed>", sum(!nzchar(dot_names))))
  if (length(unknown) > 0L) {
    nm <- unknown
    stop(sprintf(
      paste(
        "Unknown control.obwoe() argument(s): %s.",
        "Pass engine-specific arguments through obwoe(algorithm_args = list(...))."
      ),
      paste(nm, collapse = ", ")
    ), call. = FALSE)
  }

  .ob_check_number(bin_cutoff, "bin_cutoff")
  if (bin_cutoff <= 0 || bin_cutoff >= 1) {
    stop("'bin_cutoff' must be between 0 and 1.", call. = FALSE)
  }
  max_n_prebins <- .ob_check_count(max_n_prebins, "max_n_prebins", min = 2)
  .ob_check_number(convergence_threshold, "convergence_threshold")
  if (convergence_threshold <= 0) {
    stop("'convergence_threshold' must be positive.", call. = FALSE)
  }
  max_iterations <- .ob_check_count(max_iterations, "max_iterations", min = 1)
  if (!is.character(bin_separator) || length(bin_separator) != 1L ||
    is.na(bin_separator) || !nzchar(bin_separator)) {
    stop("'bin_separator' must be a single non-empty character string.",
      call. = FALSE
    )
  }
  .ob_check_flag(verbose, "verbose")
  trends <- .ob_monotonic_trends()
  if (!is.character(monotonic_trend) || length(monotonic_trend) != 1L ||
    is.na(monotonic_trend) || !monotonic_trend %in% trends) {
    stop(sprintf(
      "'monotonic_trend' must be one of: %s.",
      paste(sprintf("\"%s\"", trends), collapse = ", ")
    ), call. = FALSE)
  }
  .ob_check_number(woe_smoothing, "woe_smoothing")
  if (woe_smoothing < 0) {
    stop("'woe_smoothing' must be >= 0.", call. = FALSE)
  }
  min_level_count <- .ob_check_count(min_level_count, "min_level_count",
    min = 0
  )
  .ob_check_flag(enforce_constraints, "enforce_constraints")
  special_values <- .ob_check_special_values(special_values)

  ctrl <- list(
    bin_cutoff = as.numeric(bin_cutoff),
    max_n_prebins = max_n_prebins,
    convergence_threshold = as.numeric(convergence_threshold),
    max_iterations = max_iterations,
    bin_separator = bin_separator,
    verbose = verbose,
    monotonic_trend = monotonic_trend,
    woe_smoothing = as.numeric(woe_smoothing),
    min_level_count = min_level_count,
    enforce_constraints = enforce_constraints,
    special_values = special_values
  )

  class(ctrl) <- "obwoe_control"
  return(ctrl)
}


# Single finite number, or an error naming the argument.
.ob_check_number <- function(x, name) {
  if (!is.numeric(x) || length(x) != 1L || !is.finite(x)) {
    stop(sprintf("'%s' must be a single finite number.", name), call. = FALSE)
  }
  invisible(x)
}

# Single whole number >= `min` that fits in an integer; returned as integer.
.ob_check_count <- function(x, name, min = 0) {
  if (!is.numeric(x) || length(x) != 1L || !is.finite(x) ||
    x != round(x) || x < min || x > .Machine$integer.max) {
    stop(sprintf("'%s' must be a single whole number >= %d.", name, as.integer(min)),
      call. = FALSE
    )
  }
  as.integer(x)
}

# Special codes: NULL, a numeric vector, or a named list of numeric vectors.
# Each vector is returned as distinct finite doubles in increasing order.
.ob_check_special_values <- function(x) {
  if (is.null(x)) {
    return(NULL)
  }
  check_codes <- function(v, where) {
    if (is.null(v)) {
      return(numeric(0))
    }
    if (!is.numeric(v) || is.factor(v) || is.list(v)) {
      stop(sprintf("'special_values'%s must be numeric.", where), call. = FALSE)
    }
    v <- as.numeric(v)
    if (anyNA(v) || !all(is.finite(v))) {
      stop(sprintf(
        "'special_values'%s must be finite numbers (no NA, NaN or Inf).", where
      ), call. = FALSE)
    }
    if (anyDuplicated(v)) {
      stop(sprintf("'special_values'%s must not repeat a value.", where),
        call. = FALSE
      )
    }
    sort(v)
  }
  if (is.list(x)) {
    nm <- names(x)
    if (length(x) > 0L &&
      (is.null(nm) || anyNA(nm) || any(!nzchar(nm)))) {
      stop("A 'special_values' list must name every element by feature.",
        call. = FALSE
      )
    }
    if (anyDuplicated(nm)) {
      stop("A 'special_values' list must name each feature once.", call. = FALSE)
    }
    out <- lapply(nm, function(f) check_codes(x[[f]], sprintf("[['%s']]", f)))
    names(out) <- nm
    return(out)
  }
  # Names on a vector would be dropped; per-feature codes need a list.
  if (!is.null(names(x))) {
    stop(paste(
      "A named 'special_values' vector is ambiguous: use list(<feature> = <codes>)",
      "for per-feature codes, or an unnamed vector for every numerical feature."
    ), call. = FALSE)
  }
  check_codes(x, "")
}

# Special codes of each feature of an obwoe() call: a named list with one
# numeric vector per feature (empty for none).
.ob_feature_specials <- function(special_values, features, feat_types) {
  out <- stats::setNames(rep(list(numeric(0)), length(features)), features)
  if (is.null(special_values)) {
    return(out)
  }
  num <- features[feat_types == "numerical"]
  if (!is.list(special_values)) {
    out[num] <- list(as.numeric(special_values))
    return(out)
  }
  unknown <- setdiff(names(special_values), features)
  if (length(unknown) > 0L) {
    stop(sprintf(
      "'special_values' names feature(s) not binned in this call: %s.",
      paste(unknown, collapse = ", ")
    ), call. = FALSE)
  }
  cat_named <- intersect(names(special_values), features[feat_types != "numerical"])
  if (length(cat_named) > 0L) {
    stop(sprintf(
      "'special_values' apply to numerical features only; categorical: %s.",
      paste(cat_named, collapse = ", ")
    ), call. = FALSE)
  }
  out[names(special_values)] <- lapply(special_values, as.numeric)
  out
}

# Single TRUE or FALSE.
.ob_check_flag <- function(x, name) {
  if (!is.logical(x) || length(x) != 1L || is.na(x)) {
    stop(sprintf("'%s' must be TRUE or FALSE.", name), call. = FALSE)
  }
  invisible(x)
}

# Rebuild a control object (or plain list) through control.obwoe(): validates
# every field and fills the fields a stored control may lack.
.ob_as_control <- function(control) {
  if (is.null(control)) {
    return(control.obwoe())
  }
  if (!is.list(control)) {
    stop("'control' must be created by control.obwoe().", call. = FALSE)
  }
  do.call(control.obwoe, unclass(control))
}

# A control field, or the control.obwoe() default when a stored control
# lacks the field.
.ob_control_value <- function(control, name) {
  val <- if (is.list(control)) control[[name]] else NULL
  if (is.null(val)) val <- eval(formals(control.obwoe)[[name]])
  val
}


#' @title List Available Algorithms
#'
#' @description
#' Returns a data frame with the available binning algorithms and the feature
#' and target types each supports, optionally filtered by \code{type}.
#'
#' @param type Which algorithms to list:
#'   \describe{
#'     \item{\code{"all"}}{Every algorithm (default).}
#'     \item{\code{"numerical"}}{Algorithms that bin numerical features.}
#'     \item{\code{"categorical"}}{Algorithms that bin categorical features.}
#'     \item{\code{"universal"}}{Algorithms that bin both feature types.}
#'     \item{\code{"numerical_only"}}{Algorithms that bin numerical features
#'       only.}
#'     \item{\code{"categorical_only"}}{Algorithms that bin categorical
#'       features only.}
#'     \item{\code{"multinomial"}}{Algorithms that accept a target with three
#'       or more classes.}
#'   }
#'   The filter selects rows only; the columns are the same for every
#'   \code{type}. \code{"auto"} is an \code{algorithm} value of
#'   \code{\link{obwoe}} that resolves to one of the listed ids and is not
#'   listed itself.
#'
#' @return A data frame with one row per algorithm id and the columns:
#' \describe{
#'   \item{\code{algorithm}}{The id passed to \code{obwoe(algorithm = )}.}
#'   \item{\code{numerical}, \code{categorical}, \code{multinomial}}{Logical:
#'     supported feature and target types.}
#'   \item{\code{mechanism_numerical}, \code{mechanism_categorical}}{The
#'     search that decides the partition, \code{NA} when the feature type is
#'     unsupported: \code{"exact dynamic programming"},
#'     \code{"exact Bayesian score maximization"},
#'     \code{"recursive entropy partitioning"}, \code{"bottom-up MDL cost"},
#'     \code{"statistical merging"} (chi-square or Fisher test),
#'     \code{"isotonic regression"}, \code{"density-based"} (kernel density
#'     cut points), \code{"distribution-based initialization"} (unsupervised
#'     initial bins, then supervised merging),
#'     \code{"divergence-driven merging"}, \code{"streaming summaries"}
#'     (sketch-based candidates) or
#'     \code{"greedy merging under an IV or WoE criterion"}. Several engines
#'     are named after methods they do not run; this column states what the
#'     code does.}
#'   \item{\code{exact_numerical}, \code{exact_categorical}}{Logical,
#'     \code{NA} when the feature type is unsupported. \code{TRUE} when the
#'     engine finds, for each number of bins it considers, the best partition
#'     of its ordered pre-bins into contiguous groups under its own objective;
#'     the pre-bins themselves may come from a heuristic step. Categorical
#'     \code{dp}, \code{sblp} (at \code{alpha = 0.5}) and numerical
#'     \code{sketch} maximize the IV formula that \code{\link{obwoe}} reports,
#'     over the bins they search (without the missing-value bin) and, in
#'     \code{dp} and \code{sketch}, with each WoE capped at \eqn{\pm 20};
#'     \code{ivb}, \code{sab} and \code{orbe} use their own smoothing or
#'     score.}
#'   \item{\code{monotonic_control_numerical},
#'     \code{monotonic_control_categorical}}{The engine argument that
#'     \code{control.obwoe(monotonic_trend = )} sets, \code{NA} when the
#'     engine has none for that feature type (it then honors only
#'     \code{"engine"}).}
#' }
#'
#' @examples
#' obwoe_algorithms()
#'
#' # Ids for a mixed set of numerical and categorical features
#' obwoe_algorithms(type = "universal")$algorithm
#'
#' # Ids to tune over for numerical features only
#' obwoe_algorithms(type = "numerical")$algorithm
#'
#' # Engines whose search is exact for categorical features
#' alg <- obwoe_algorithms(type = "categorical")
#' alg$algorithm[alg$exact_categorical]
#'
#' @export
obwoe_algorithms <- function(type = c(
                               "all", "numerical", "categorical", "universal",
                               "numerical_only", "categorical_only",
                               "multinomial"
                             )) {
  type <- match.arg(type)
  reg <- .get_algorithm_registry()

  mech <- .ob_algorithm_mechanisms()
  mono <- .ob_monotonic_map()
  # One value per algorithm id for a feature type; NA when the type is
  # unsupported or the entry is absent.
  per_type <- function(tbl, type, field, na) {
    vapply(names(reg), function(a) {
      entry <- tbl[[type]][[a]]
      if (isTRUE(reg[[a]][[type]]) && !is.null(entry)) entry[[field]] else na
    }, na, USE.NAMES = FALSE)
  }

  out <- data.frame(
    algorithm = names(reg),
    numerical = sapply(reg, `[[`, "numerical"),
    categorical = sapply(reg, `[[`, "categorical"),
    multinomial = sapply(reg, `[[`, "multinomial"),
    mechanism_numerical = per_type(mech, "numerical", "mechanism", NA_character_),
    mechanism_categorical = per_type(mech, "categorical", "mechanism", NA_character_),
    exact_numerical = per_type(mech, "numerical", "exact", NA),
    exact_categorical = per_type(mech, "categorical", "exact", NA),
    monotonic_control_numerical = per_type(mono, "numerical", "argument", NA_character_),
    monotonic_control_categorical = per_type(mono, "categorical", "argument", NA_character_),
    row.names = NULL,
    stringsAsFactors = FALSE
  )

  # Row filter from the registry flags, independent of the reported columns
  num <- vapply(reg, function(r) isTRUE(r$numerical), logical(1))
  cat <- vapply(reg, function(r) isTRUE(r$categorical), logical(1))
  multi <- vapply(reg, function(r) isTRUE(r$multinomial), logical(1))
  keep <- switch(type,
    all = rep(TRUE, length(reg)),
    numerical = num,
    categorical = cat,
    universal = num & cat,
    numerical_only = num & !cat,
    categorical_only = cat & !num,
    multinomial = multi
  )
  out <- out[keep, , drop = FALSE]
  rownames(out) <- NULL
  out
}


#' @title Print Method for obwoe Objects
#'
#' @description
#' Displays a concise summary of optimal binning results, including
#' the number of successfully processed features and top predictors
#' ranked by Information Value.
#'
#' @param x An object of class \code{"obwoe"}.
#' @param ... Ignored.
#'
#' @return Invisibly returns \code{x}.
#'
#' @seealso \code{\link{summary.obwoe}} for detailed statistics,
#'   \code{\link{plot.obwoe}} for visualization.
#'
#' @method print obwoe
#' @export
print.obwoe <- function(x, ...) {
  cat("Optimal Binning Weight of Evidence\n")
  cat("===================================\n\n")

  cat("Target:", x$target, "(", x$target_type, ")\n")
  # Objects fitted without a recorded event skip these lines.
  if (identical(x$target_type, "binary") && length(x$event_level) == 1L &&
    !is.na(x$event_level)) {
    cat(sprintf("Event: %s\n", x$event_level))
  } else if (identical(x$target_type, "multinomial") && length(x$target_levels) > 0L) {
    cat(sprintf("Classes: %s\n", paste(x$target_levels, collapse = ", ")))
  }
  cat("Features processed:", x$n_features, "\n\n")

  n_success <- sum(!x$summary$error)
  n_error <- sum(x$summary$error)

  cat("Results: ", n_success, " successful")
  if (n_error > 0) cat(", ", n_error, " errors")
  cat("\n\n")

  if (n_success > 0) {
    successful <- x$summary[!x$summary$error, ]
    ordered <- successful[order(-successful$total_iv), ]
    top_n <- min(5, nrow(ordered))

    cat("Top features by IV:\n")
    for (i in seq_len(top_n)) {
      cat(sprintf(
        "  %s: IV = %.4f (%d bins, %s)\n",
        ordered$feature[i],
        ordered$total_iv[i],
        ordered$n_bins[i],
        ordered$algorithm[i]
      ))
    }
    if (nrow(ordered) > 5) {
      cat(sprintf("  ... and %d more\n", nrow(ordered) - 5))
    }
  }

  invisible(x)
}


#' @title Summary Method for obwoe Objects
#'
#' @description
#' Generates comprehensive summary statistics for optimal binning results,
#' including predictive power classification based on established IV thresholds
#' (Siddiqi, 2006), aggregate metrics, and feature-level diagnostics.
#'
#' @param object An object of class \code{"obwoe"}.
#' @param sort_by Character string specifying the column to sort by.
#'   Options: \code{"iv"} (default), \code{"n_bins"}, \code{"feature"}.
#' @param decreasing Logical. Sort in decreasing order? Default is \code{TRUE}
#'   for IV, \code{FALSE} for feature names.
#' @param ... Ignored.
#'
#' @return An S3 object of class \code{"summary.obwoe"} containing:
#' \describe{
#'   \item{\code{feature_summary}}{Data frame with per-feature statistics including
#'     IV classification (Unpredictive/Weak/Medium/Strong/Suspicious;
#'     Undefined for a missing IV of a successful feature, Error for a
#'     failed feature)}
#'   \item{\code{aggregate}}{Named list of aggregate statistics:
#'     \describe{
#'       \item{\code{n_features}}{Total features processed}
#'       \item{\code{n_successful}}{Features without errors}
#'       \item{\code{n_errors}}{Features with errors}
#'       \item{\code{n_undefined_iv}}{Successful features whose IV is
#'         undefined (\code{woe_smoothing = 0} with a bin lacking events or
#'         non-events)}
#'       \item{\code{total_iv_sum}}{Sum of the defined feature IVs}
#'       \item{\code{mean_iv}}{Mean of the defined feature IVs}
#'       \item{\code{median_iv}}{Median of the defined feature IVs}
#'       \item{\code{mean_bins}}{Mean number of bins}
#'       \item{\code{iv_range}}{Min and max IV values}
#'     }
#'   }
#'   \item{\code{iv_distribution}}{Table of IV classification counts}
#'   \item{\code{target}}{Target column name}
#'   \item{\code{target_type}}{Target type (binary/multinomial)}
#' }
#'
#' @details
#' \subsection{IV Classification Thresholds}{
#'
#' Features are classified with the usual rule-of-thumb IV bands. The cut-offs
#' 0.02, 0.10 and 0.30 are usually credited to Siddiqi (2006); the top band is a
#' common extension:
#'
#' \tabular{ll}{
#'   \strong{Classification} \tab \strong{IV Range} \cr
#'   Unpredictive \tab < 0.02 \cr
#'   Weak \tab 0.02 - 0.10 \cr
#'   Medium \tab 0.10 - 0.30 \cr
#'   Strong \tab 0.30 - 0.50 \cr
#'   Suspicious \tab >= 0.50
#' }
#'
#' Features with an IV of 0.50 or more should be examined for data leakage or
#' overfitting.
#' }
#'
#' @references
#' Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
#' Intelligent Credit Scoring. \emph{John Wiley & Sons}.
#' \doi{10.1002/9781119201731}
#'
#' @seealso \code{\link{obwoe}} for the main binning function,
#'   \code{\link{print.obwoe}}, \code{\link{plot.obwoe}}.
#'
#' @examples
#' \donttest{
#' set.seed(42)
#' df <- data.frame(
#'   x1 = rnorm(500), x2 = rnorm(500), x3 = rnorm(500),
#'   target = rbinom(500, 1, 0.2)
#' )
#' result <- obwoe(df, target = "target")
#' summary(result)
#' }
#'
#' @method summary obwoe
#' @export
summary.obwoe <- function(object, sort_by = "iv", decreasing = TRUE, ...) {
  # Extract successful results
  summ <- object$summary
  successful <- summ[!summ$error, ]

  # Siddiqi bands, shared with obwoe_select(); a missing IV of a successful
  # feature is "Undefined", of a failed one "Error".
  summ$iv_class <- .ob_iv_class(summ$total_iv, summ$error)

  # Sort
  sort_col <- switch(sort_by,
    "iv" = "total_iv",
    "n_bins" = "n_bins",
    "feature" = "feature",
    "total_iv"
  )

  if (sort_by == "feature") {
    decreasing <- FALSE
  }

  ord <- order(summ[[sort_col]], decreasing = decreasing, na.last = TRUE)
  summ <- summ[ord, ]

  # Aggregate statistics
  if (nrow(successful) > 0) {
    ivs <- successful$total_iv
    bins <- successful$n_bins

    # na.rm = TRUE is right for a partially-observed vector, but wrong when
    # nothing was observed at all: it turns "IV not measured" into
    # sum = 0, mean = NaN and range = [Inf, -Inf], asserting "no predictive
    # power" about features that simply have no IV recorded. Report NA instead.
    has_iv <- any(is.finite(ivs))

    # IV statistics are over the features with a defined IV; the others
    # (woe_smoothing = 0 with a bin lacking events or non-events) are counted.
    aggregate <- list(
      n_features = nrow(summ),
      n_successful = nrow(successful),
      n_errors = sum(summ$error),
      n_undefined_iv = sum(is.na(ivs)),
      total_iv_sum = if (has_iv) sum(ivs, na.rm = TRUE) else NA_real_,
      mean_iv = if (has_iv) mean(ivs, na.rm = TRUE) else NA_real_,
      median_iv = if (has_iv) median(ivs, na.rm = TRUE) else NA_real_,
      sd_iv = if (has_iv) sd(ivs, na.rm = TRUE) else NA_real_,
      mean_bins = if (any(is.finite(bins))) mean(bins, na.rm = TRUE) else NA_real_,
      iv_range = if (has_iv) {
        c(min = min(ivs, na.rm = TRUE), max = max(ivs, na.rm = TRUE))
      } else {
        c(min = NA_real_, max = NA_real_)
      }
    )
  } else {
    aggregate <- list(
      n_features = nrow(summ),
      n_successful = 0,
      n_errors = sum(summ$error),
      n_undefined_iv = 0L,
      total_iv_sum = NA_real_,
      mean_iv = NA_real_,
      median_iv = NA_real_,
      sd_iv = NA_real_,
      mean_bins = NA_real_,
      iv_range = c(min = NA_real_, max = NA_real_)
    )
  }

  # IV distribution
  iv_dist <- table(summ$iv_class)

  result <- list(
    feature_summary = summ,
    aggregate = aggregate,
    iv_distribution = iv_dist,
    target = object$target,
    target_type = object$target_type
  )

  class(result) <- "summary.obwoe"
  return(result)
}


#' @method print summary.obwoe
#' @export
print.summary.obwoe <- function(x, ...) {
  cat("Summary: Optimal Binning Weight of Evidence\n")
  cat("============================================\n\n")

  cat("Target:", x$target, "(", x$target_type, ")\n\n")

  # Aggregate statistics
  cat("Aggregate Statistics:\n")
  cat(sprintf(
    "  Features: %d total, %d successful, %d errors\n",
    x$aggregate$n_features,
    x$aggregate$n_successful,
    x$aggregate$n_errors
  ))

  if (x$aggregate$n_successful > 0) {
    n_undef <- x$aggregate$n_undefined_iv
    if (length(n_undef) != 1L) n_undef <- 0L
    if (is.na(x$aggregate$total_iv_sum)) {
      cat("  Total IV: NA\n")
      # With undefined IVs the line below says why; otherwise none was stored.
      if (n_undef == 0L) {
        cat("  Note: no Information Value was reported for any feature, so the\n")
        cat("        IV statistics are unavailable. This is not the same as an\n")
        cat("        IV of zero -- nothing was measured.\n")
      }
    } else {
      cat(sprintf("  Total IV: %.4f\n", x$aggregate$total_iv_sum))
      cat(sprintf(
        "  Mean IV: %.4f (SD: %.4f)\n",
        x$aggregate$mean_iv, x$aggregate$sd_iv
      ))
      cat(sprintf("  Median IV: %.4f\n", x$aggregate$median_iv))
      cat(sprintf(
        "  IV Range: [%.4f, %.4f]\n",
        x$aggregate$iv_range["min"], x$aggregate$iv_range["max"]
      ))
    }
    if (n_undef > 0L) {
      cat(sprintf(
        "  Undefined IV: %d feature%s, left out of the IV statistics\n",
        n_undef, if (n_undef == 1L) "" else "s"
      ))
    }
    if (is.na(x$aggregate$mean_bins)) {
      cat("  Mean Bins: NA\n")
    } else {
      cat(sprintf("  Mean Bins: %.1f\n", x$aggregate$mean_bins))
    }
  }

  # IV distribution
  cat("\nIV Classification (Siddiqi, 2006):\n")
  for (lev in levels(x$feature_summary$iv_class)) {
    count <- x$iv_distribution[lev]
    if (!is.na(count) && count > 0) {
      cat(sprintf("  %-12s: %d features\n", lev, count))
    }
  }

  # Feature table
  cat("\nFeature Details:\n")
  print(x$feature_summary[, c("feature", "type", "n_bins", "total_iv", "iv_class")],
    row.names = FALSE
  )

  invisible(x)
}


#' @title Plot Method for obwoe Objects
#'
#' @description
#' Creates publication-quality visualizations of optimal binning results.
#' Supports multiple plot types including IV ranking charts, WoE profiles,
#' and bin distribution plots. All plots follow credit scoring visualization
#' conventions.
#'
#' @param x An object of class \code{"obwoe"}.
#' @param type Character string specifying the plot type:
#'   \describe{
#'     \item{\code{"iv"}}{Information Value ranking bar chart (default)}
#'     \item{\code{"woe"}}{Weight of Evidence profile for selected features}
#'     \item{\code{"bins"}}{Bin distribution (count and event rate)}
#'   }
#' @param feature Character vector of feature names to plot (for \code{"woe"}
#'   and \code{"bins"} types). If \code{NULL}, uses top 6 features by IV.
#' @param top_n Integer. For \code{"iv"} type, number of top features to display.
#'   Default is 15. Set to \code{NULL} to display all.
#' @param show_threshold Logical. For \code{"iv"} type, draw horizontal lines
#'   at IV thresholds (0.02, 0.10, 0.30)? Default is \code{TRUE}.
#' @param ... Additional arguments passed to base plotting functions.
#'
#' @return Invisibly returns \code{NULL}. Called for side effect (plotting).
#'
#' @details
#' \subsection{Plot Types}{
#'
#' \strong{IV Ranking (\code{type = "iv"})}:
#' Horizontal bar chart showing features ranked by Information Value.
#' Colors indicate predictive power classification:
#' \itemize{
#'   \item Gray: IV < 0.02 (Unpredictive)
#'   \item Yellow: 0.02 <= IV < 0.10 (Weak)
#'   \item Orange: 0.10 <= IV < 0.30 (Medium)
#'   \item Green: 0.30 <= IV < 0.50 (Strong)
#'   \item Red: IV >= 0.50 (Suspicious)
#' }
#'
#' \strong{WoE Profile (\code{type = "woe"})}:
#' Bar chart showing Weight of Evidence values for each bin.
#' Positive WoE indicates higher-than-average event rate;
#' negative WoE indicates lower-than-average event rate.
#' Monotonic WoE patterns are generally preferred for interpretability.
#'
#' \strong{Bin Distribution (\code{type = "bins"})}:
#' Dual-axis plot showing observation counts (bars) and event rates (line).
#' Useful for diagnosing bin quality and class imbalance.
#' }
#'
#' @references
#' Thomas, L. C., Edelman, D. B., & Crook, J. N. (2002). Credit Scoring
#' and Its Applications. \emph{SIAM Monographs on Mathematical Modeling
#' and Computation}. \doi{10.1137/1.9780898718317}
#'
#' @seealso \code{\link{obwoe}}, \code{\link{summary.obwoe}}.
#'
#' @examples
#' \donttest{
#' set.seed(42)
#' df <- data.frame(
#'   age = rnorm(500, 40, 15),
#'   income = rgamma(500, 2, 0.0001),
#'   score = rnorm(500, 600, 100),
#'   target = rbinom(500, 1, 0.2)
#' )
#' result <- obwoe(df, target = "target")
#'
#' # IV ranking chart
#' plot(result, type = "iv")
#'
#' # WoE profile for specific feature
#' plot(result, type = "woe", feature = "age")
#'
#' # Bin distribution
#' plot(result, type = "bins", feature = "income")
#' }
#'
#' @method plot obwoe
#' @export
plot.obwoe <- function(x, type = c("iv", "woe", "bins"),
                       feature = NULL, top_n = 15,
                       show_threshold = TRUE, ...) {
  type <- match.arg(type)

  # Filter successful results
  summ <- x$summary[!x$summary$error, ]

  if (nrow(summ) == 0) {
    message("No successful binning results to plot.")
    return(invisible(NULL))
  }

  if (type == "iv") {
    .plot_iv_ranking(summ, top_n, show_threshold, ...)
  } else if (type == "woe") {
    .plot_woe_profile(x, feature, ...)
  } else if (type == "bins") {
    .plot_bin_distribution(x, feature, ...)
  }

  invisible(NULL)
}


#' @keywords internal
.plot_iv_ranking <- function(summ, top_n, show_threshold, ...) {
  # With no finite IV anywhere, max(..., na.rm = TRUE) is -Inf and barplot()
  # dies on "need finite 'xlim' values". Say what is actually wrong instead.
  if (!any(is.finite(summ$total_iv))) {
    message(
      "No finite Information Value is available for any feature, so the IV ",
      "ranking cannot be plotted. Check summary(fit) for features that ",
      "errored, or refit with an algorithm that reports IV."
    )
    return(invisible(NULL))
  }

  # Sort by IV
  summ <- summ[order(summ$total_iv, decreasing = TRUE), ]

  # Limit to top_n
  if (!is.null(top_n) && nrow(summ) > top_n) {
    summ <- summ[1:top_n, ]
  }

  # Reverse for horizontal barplot (bottom to top)
  summ <- summ[nrow(summ):1, ]

  # Color by IV classification
  get_iv_color <- function(iv) {
    if (is.na(iv)) {
      return("gray80")
    }
    if (iv < 0.02) {
      return("gray70")
    }
    if (iv < 0.10) {
      return("#FFC107")
    } # Yellow
    if (iv < 0.30) {
      return("#FF9800")
    } # Orange
    if (iv < 0.50) {
      return("#4CAF50")
    } # Green
    return("#F44336") # Red (suspicious)
  }
  colors <- sapply(summ$total_iv, get_iv_color)

  # Plot
  old_par <- par(mar = c(4, 10, 3, 2))
  on.exit(par(old_par))

  bp <- barplot(summ$total_iv,
    horiz = TRUE,
    names.arg = summ$feature,
    las = 1,
    col = colors,
    border = NA,
    xlab = "Information Value (IV)",
    main = "Feature Importance by Information Value",
    xlim = c(0, max(summ$total_iv, na.rm = TRUE) * 1.1),
    ...
  )

  # Add threshold lines
  if (show_threshold) {
    max_iv <- max(summ$total_iv, na.rm = TRUE)
    if (max_iv > 0.02) abline(v = 0.02, lty = 2, col = "gray50")
    if (max_iv > 0.10) abline(v = 0.10, lty = 2, col = "gray50")
    if (max_iv > 0.30) abline(v = 0.30, lty = 2, col = "gray50")
  }

  # Add IV values
  text(summ$total_iv + max(summ$total_iv, na.rm = TRUE) * 0.02,
    bp,
    labels = sprintf("%.3f", summ$total_iv),
    cex = 0.8, adj = 0
  )
}


# Colors of the classes of a multinomial target, recycled past eight.
.ob_class_palette <- function(k) {
  rep_len(c(
    "#1B9E77", "#D95F02", "#7570B3", "#E7298A",
    "#66A61E", "#E6AB02", "#A6761D", "#666666"
  ), k)
}


#' @keywords internal
.plot_woe_profile <- function(x, feature, ...) {
  if (is.null(feature)) {
    # Select top features by IV
    summ <- x$summary[!x$summary$error, ]
    summ <- summ[order(-summ$total_iv), ]
    feature <- summ$feature[1:min(6, nrow(summ))]
  }

  n_feat <- length(feature)

  if (n_feat > 6) {
    message("Showing first 6 features only.")
    feature <- feature[1:6]
    n_feat <- 6
  }

  # Setup multi-panel
  if (n_feat > 1) {
    old_par <- par(mfrow = c(ceiling(n_feat / 2), 2), mar = c(4, 4, 3, 1))
    on.exit(par(old_par))
  } else {
    old_par <- par(mar = c(4, 4, 3, 1))
    on.exit(par(old_par))
  }

  for (feat in feature) {
    res <- x$results[[feat]]

    if (is.null(res) || !is.null(res$error)) {
      plot.new()
      title(main = paste(feat, "(Error)"))
      next
    }

    woe <- res$woe
    bins <- res$bin

    # Truncate long bin names
    bins <- substr(bins, 1, 15)

    if (is.matrix(woe)) {
      # Multinomial: one bar per class (one against the rest) in each bin.
      cls <- colnames(woe)
      if (is.null(cls)) cls <- x$target_levels
      if (length(cls) != ncol(woe)) cls <- paste("class", seq_len(ncol(woe)) - 1L)
      pal <- .ob_class_palette(ncol(woe))
      barplot(t(woe),
        beside = TRUE, names.arg = bins, las = 2, col = pal, border = NA,
        ylab = "Weight of Evidence", main = feat, cex.names = 0.7, ...
      )
      legend("topright", legend = cls, fill = pal, border = NA, bty = "n", cex = 0.7)
    } else {
      # Colors by WoE sign; the missing-value and special-value bins are gray.
      colors <- ifelse(woe >= 0, "#4CAF50", "#F44336")
      if (length(res$is_na_bin) == length(woe)) {
        colors[.ob_set_aside_bins(res)] <- "gray60"
      }
      barplot(woe,
        names.arg = bins,
        las = 2,
        col = colors,
        border = NA,
        ylab = "Weight of Evidence",
        main = feat,
        cex.names = 0.7,
        ...
      )
    }

    abline(h = 0, lty = 1, col = "gray30")
  }
}


#' @keywords internal
.plot_bin_distribution <- function(x, feature, ...) {
  if (is.null(feature)) {
    summ <- x$summary[!x$summary$error, ]
    summ <- summ[order(-summ$total_iv), ]
    feature <- summ$feature[1]
  }

  if (length(feature) > 1) {
    message("Showing first feature only for bin distribution.")
    feature <- feature[1]
  }

  res <- x$results[[feature]]

  if (is.null(res) || !is.null(res$error)) {
    message("Feature '", feature, "' has no valid results.")
    return(invisible(NULL))
  }

  bins <- res$bin
  counts <- res$count
  # Event rate per bin; one column per class for a multinomial target.
  event_rate <- if (is.matrix(res$class_counts)) {
    res$class_counts / ifelse(counts > 0, counts, NA_real_)
  } else {
    res$count_pos / ifelse(counts > 0, counts, NA_real_)
  }
  multi <- is.matrix(event_rate)

  # Truncate bin names
  bins <- substr(bins, 1, 12)

  old_par <- par(mar = c(6, 4, 4, 4))
  on.exit(par(old_par))

  # Bar plot for counts
  bp <- barplot(counts,
    names.arg = bins,
    las = 2,
    col = "#2196F3",
    border = NA,
    ylab = "Count",
    main = paste("Bin Distribution:", feature),
    cex.names = 0.8,
    ...
  )

  # Overlay event rate
  par(new = TRUE)
  rate_col <- if (multi) {
    .ob_class_palette(ncol(event_rate))
  } else {
    "#F44336"
  }
  matplot(bp, event_rate,
    type = "b",
    pch = 19,
    lty = 1,
    col = rate_col,
    axes = FALSE,
    xlab = "",
    ylab = "",
    xlim = par("usr")[1:2],
    xaxs = "i",
    ylim = c(0, max(event_rate, na.rm = TRUE) * 1.2)
  )

  axis(4, col = "#F44336", col.axis = "#F44336")
  mtext("Event Rate", side = 4, line = 2.5, col = "#F44336")

  # Legend
  rate_lab <- if (multi) {
    cls <- x$target_levels
    if (length(cls) != ncol(event_rate)) cls <- seq_len(ncol(event_rate)) - 1L
    paste("Rate", cls)
  } else {
    "Event Rate"
  }
  legend("topright",
    legend = c("Count", rate_lab),
    fill = c("#2196F3", rep(NA, length(rate_lab))),
    border = NA,
    pch = c(NA, rep(19, length(rate_lab))),
    col = c(NA, rate_col),
    bty = "n",
    cex = 0.8
  )
}


#' @title Apply Weight of Evidence Transformations to New Data
#'
#' @description
#' Applies the binning and Weight of Evidence (WoE) transformations learned by
#' \code{\link{obwoe}} to new data. This is the scoring function for deploying
#' WoE-based models in production. For each feature, the function assigns
#' observations to bins and maps them to their corresponding WoE values.
#'
#' @param data A \code{data.frame} containing the features to transform.
#'   Must include all features present in the \code{obj} results. The target
#'   column is optional; if present, it will be included in the output.
#' @param obj An object of class \code{"obwoe"} returned by \code{\link{obwoe}}.
#' @param suffix_bin Character string suffix for bin columns.
#'   Default is \code{"_bin"}.
#' @param suffix_woe Character string suffix for WoE columns.
#'   Default is \code{"_woe"}.
#' @param keep_original Logical. If \code{TRUE} (default), include the original
#'   feature columns in the output. If \code{FALSE}, only bin and WoE columns
#'   are returned.
#' @param na_woe Numeric value given to a missing value (\code{NA}, and the
#'   level \code{"NA"} of a categorical feature) of a feature that has no
#'   missing-value bin. Default is 0. A warning reports the features and the
#'   number of rows scored this way. Features fitted with missing values
#'   have a bin labeled \code{"NA"}, and missing values get its WoE.
#' @param unseen_woe Numeric value given to a category that is in no fitted
#'   bin (a level not seen at fit time) when the feature has no bin holding
#'   the pooled rare levels. Default is 0. When that bin exists (see
#'   \code{min_level_count} in \code{\link{control.obwoe}}), unseen and
#'   pooled levels get its WoE. For a fitted object without the
#'   \code{is_na_bin} column, unseen categories get \code{na_woe}.
#'
#' @return A \code{data.frame} containing:
#' \describe{
#'   \item{\code{target}}{The target column (if present in \code{data})}
#'   \item{\code{<feature>}}{Original feature values (if \code{keep_original = TRUE})}
#'   \item{\code{<feature>_bin}}{Assigned bin label for each observation}
#'   \item{\code{<feature>_woe}}{Weight of Evidence value for the assigned bin}
#' }
#'
#' @details
#' \subsection{Bin Assignment Logic}{
#'
#' \strong{Numerical Features}:
#' Observations are assigned to bins based on cutpoints stored in the
#' \code{obwoe} object, with intervals \eqn{(a_i, a_{i+1}]} where
#' \eqn{a_0 = -\infty} and \eqn{a_k = +\infty}. A value equal to the code
#' of a special-value bin (see \code{special_values} in
#' \code{\link{control.obwoe}}) is assigned to that bin instead.
#'
#' \strong{Categorical Features}:
#' Categories are matched directly to bin labels. A category in no bin
#' (a level pooled at fit time or one never seen) is assigned to the bin
#' that holds the pooled label \code{"(other)"} when there is one, and gets
#' \code{unseen_woe} with bin \code{NA} otherwise.
#'
#' \strong{Missing values}:
#' \code{NA} (and \code{NaN}; for categorical features also the level
#' \code{"NA"}) is assigned to the missing-value bin, labeled \code{"NA"},
#' when the feature had missing values at fit time, and gets \code{na_woe}
#' with bin \code{NA} otherwise. \code{\link{step_obwoe}} follows the same
#' rules, and so does \code{\link{obwoe_sql}} for \code{NULL}: in a database
#' a floating-point \code{NaN} is not \code{NULL}, so it reaches the
#' missing-value bin only where the database stores it as \code{NULL} (as
#' SQLite does). Convert \code{NaN} to \code{NULL} before scoring elsewhere.
#'
#' For a fitted object without the \code{is_na_bin} column, a missing value
#' goes to a trailing numerical bin labeled \code{"NA"}, or to the first
#' categorical bin holding \code{"NA"}, \code{"Missing"} or \code{""}, and
#' gets \code{na_woe} when there is none.
#' }
#'
#' \subsection{Production Deployment}{
#'
#' For production scoring, it is recommended to:
#' \enumerate{
#'   \item Train the binning model using \code{obwoe()} on the training set
#'   \item Save the fitted object with \code{saveRDS()}
#'   \item Load and apply using \code{obwoe_apply()} on new data
#' }
#'
#' The WoE-transformed features can be used directly as inputs to logistic
#' regression or other linear models, enabling interpretable credit scorecards.
#' }
#'
#' @references
#' Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
#' Intelligent Credit Scoring. \emph{John Wiley & Sons}.
#' \doi{10.1002/9781119201731}
#'
#' @seealso \code{\link{obwoe}} for fitting the binning model,
#'   \code{\link{summary.obwoe}} for model diagnostics.
#'
#' @examples
#' \donttest{
#' # =============================================================================
#' # Example 1: Basic Usage - Train and Apply
#' # =============================================================================
#' set.seed(42)
#' n <- 1000
#'
#' # Training data
#' train_df <- data.frame(
#'   age = rnorm(n, 40, 15),
#'   income = exp(rnorm(n, 10, 0.8)),
#'   education = sample(c("HS", "BA", "MA", "PhD"), n, replace = TRUE),
#'   target = rbinom(n, 1, 0.15)
#' )
#'
#' # Fit binning model
#' model <- obwoe(train_df, target = "target")
#'
#' # New data for scoring (could be validation/test set)
#' new_df <- data.frame(
#'   age = c(25, 45, 65),
#'   income = c(20000, 50000, 80000),
#'   education = c("HS", "MA", "PhD")
#' )
#'
#' # Apply transformations
#' scored <- obwoe_apply(new_df, model)
#' print(scored)
#'
#' # Use WoE features for downstream modeling
#' woe_cols <- grep("_woe$", names(scored), value = TRUE)
#' print(woe_cols)
#'
#' # =============================================================================
#' # Example 2: Without Original Features
#' # =============================================================================
#'
#' scored_compact <- obwoe_apply(new_df, model, keep_original = FALSE)
#' print(scored_compact)
#' }
#'
#' @export
obwoe_apply <- function(data,
                        obj,
                        suffix_bin = "_bin",
                        suffix_woe = "_woe",
                        keep_original = TRUE,
                        na_woe = 0,
                        unseen_woe = 0) {
  # Validate inputs
  if (!is.data.frame(data)) {
    stop("'data' must be a data.frame.")
  }
  if (!is.numeric(na_woe) || length(na_woe) != 1L || is.na(na_woe)) {
    stop("'na_woe' must be a single number.")
  }
  if (!is.numeric(unseen_woe) || length(unseen_woe) != 1L || is.na(unseen_woe)) {
    stop("'unseen_woe' must be a single number.")
  }

  if (!inherits(obj, "obwoe")) {
    stop("'obj' must be an object of class 'obwoe' from obwoe().")
  }

  # The separator the model was fitted with, falling back to the package
  # default for objects saved before obwoe() started recording its control.
  bin_separator <- .ob_bin_separator(obj)

  # Get successful features from the model
  successful <- obj$summary[!obj$summary$error, "feature"]

  if (length(successful) == 0) {
    stop("No successful binning results in 'obj'.")
  }

  # Multiclass models carry one WoE column per class, i.e. a bins x classes
  # matrix. There is no single WoE column to attach to a row, and the machinery
  # below assumes a vector: names(woe) <- bins pads a matrix with NA instead of
  # erroring, and the lookup then linear-indexes the column-major matrix, which
  # silently returns class 1's WoE for every row and discards the rest. Refuse
  # rather than return a wrong answer.
  is_multiclass <- identical(obj$target_type, "multinomial") ||
    any(vapply(
      obj$results[successful],
      function(r) is.matrix(r$woe),
      logical(1)
    ))

  if (is_multiclass) {
    stop(
      "Multiclass (multinomial) WoE cannot be applied with obwoe_apply(): ",
      "each feature has one WoE value per class, not a single column. ",
      "Use the per-class bins x classes matrix in obj$results[[feature]]$woe ",
      "directly, and decide how to encode it for your model."
    )
  }

  # Check which features are available in data
  available <- intersect(successful, names(data))

  if (length(available) == 0) {
    stop("None of the binned features are present in 'data'.")
  }

  missing <- setdiff(successful, names(data))
  if (length(missing) > 0) {
    warning(sprintf(
      "Features not in data (skipped): %s",
      paste(missing, collapse = ", ")
    ))
  }

  # Initialize output data.frame
  n <- nrow(data)
  result <- data.frame(row.names = seq_len(n))

  # Include target if present
  target_name <- obj$target
  if (target_name %in% names(data)) {
    result[[target_name]] <- data[[target_name]]
  }

  # Rows scored at na_woe because their feature has no missing-value bin.
  na_fallback <- integer(0)

  # Process each feature
  for (feat in available) {
    res <- obj$results[[feat]]
    feat_type <- res$type

    feat_vec <- data[[feat]]

    # Add original if requested
    if (keep_original) {
      result[[feat]] <- feat_vec
    }

    # Get binning info
    bins <- res$bin
    woe <- res$woe
    names(woe) <- bins

    bin_col <- paste0(feat, suffix_bin)
    woe_col <- paste0(feat, suffix_woe)

    # Results that flag their missing-value bin share one mapping with bake().
    mapped <- if (.ob_special_bins(res, bin_separator)$flagged) {
      .ob_map_flagged(res, feat_vec, bin_separator, na_woe, unseen_woe)
    }
    if (!is.null(mapped)) {
      result[[bin_col]] <- mapped$bin
      result[[woe_col]] <- mapped$woe
      na_fallback[feat] <- mapped$n_na_fallback
      next
    }

    if (feat_type == "numerical") {
      # Numerical: use cutpoints
      cutpoints <- res$cutpoints

      # A trailing missing-value bin (see .ob_numeric_na_bin()) is set aside:
      # the intervals map to the remaining bins and missing values to it.
      # Counted as a bin/interval mismatch before, it sent the whole feature
      # through the fallback below, i.e. every row got the mean WoE.
      na_num <- .ob_numeric_na_bin(bins, cutpoints)
      if (!is.na(na_num)) {
        na_num_label <- bins[na_num]
        na_num_woe <- unname(woe[na_num])
        bins <- bins[-na_num]
        woe <- woe[-na_num]
      }

      if (is.null(cutpoints) || length(cutpoints) == 0) {
        # No cutpoints - single bin. Built at full length so that a data
        # frame with no rows yields an empty column instead of an error.
        result[[bin_col]] <- rep(bins[1], n)
        result[[woe_col]] <- rep(unname(woe[1]), n)
      } else {
        # cut() needs unique, sorted breaks; duplicates can come from
        # floating-point ties in the stored cutpoints.
        cutpoints <- sort(unique(cutpoints))

        # Verify cutpoints remain after deduplication
        if (length(cutpoints) == 0) {
          result[[bin_col]] <- rep(bins[1], n)
          result[[woe_col]] <- rep(unname(woe[1]), n)
          warning(sprintf(
            "Feature '%s': All cutpoints were duplicates. Treating as single bin.",
            feat
          ))
          next
        }

        # Create breaks including -Inf and Inf
        breaks <- c(-Inf, cutpoints, Inf)
        n_intervals <- length(breaks) - 1

        # If deduplication changed the interval count, the bins do not match
        # the intervals: use the fallback mapping.
        if (n_intervals != length(bins)) {
          warning(sprintf(
            "Feature '%s': Cutpoint deduplication changed interval count from %d to %d. Using fallback mapping.",
            feat, length(bins), n_intervals
          ))

          # Fallback: assign all observations to first bin with mean WoE
          # This is safest as it avoids index out-of-bounds errors
          bin_idx <- cut(as.numeric(feat_vec),
            breaks = breaks,
            labels = FALSE,
            include.lowest = TRUE,
            right = TRUE
          )

          # Create interval labels dynamically
          interval_labels <- character(n_intervals)
          for (j in seq_len(n_intervals)) {
            if (j == 1) {
              interval_labels[j] <- sprintf("(-Inf, %.4g]", breaks[j + 1])
            } else if (j == n_intervals) {
              interval_labels[j] <- sprintf("(%.4g, Inf)", breaks[j])
            } else {
              interval_labels[j] <- sprintf("(%.4g, %.4g]", breaks[j], breaks[j + 1])
            }
          }

          result[[bin_col]] <- interval_labels[bin_idx]
          # Use mean WoE as fallback (preserves average predictive power)
          result[[woe_col]] <- rep(mean(woe, na.rm = TRUE), n)
          result[[woe_col]][is.na(bin_idx)] <- na_woe
        } else {
          # Normal case: bins match intervals
          bin_idx <- cut(as.numeric(feat_vec),
            breaks = breaks,
            labels = FALSE,
            include.lowest = TRUE,
            right = TRUE
          )

          result[[bin_col]] <- bins[bin_idx]
          # Index the unnamed WoE: subsetting the named copy built a names
          # vector as long as the data, which assigning into the data.frame
          # then discards -- that allocation was half the cost of the call.
          woe_col_vals <- unname(woe)[bin_idx]

          # Handle NAs
          woe_col_vals[is.na(woe_col_vals)] <- na_woe
          result[[woe_col]] <- woe_col_vals
        }
      }

      if (!is.na(na_num)) {
        is_missing <- is.na(feat_vec)
        mapped_bin <- result[[bin_col]]
        mapped_bin[is_missing] <- na_num_label
        result[[bin_col]] <- mapped_bin
        mapped_woe <- result[[woe_col]]
        mapped_woe[is_missing] <- na_num_woe
        result[[woe_col]] <- mapped_woe
      } else if (length(cutpoints) > 0L) {
        na_fallback[feat] <- sum(is.na(feat_vec))
      }
    } else {
      # Categorical: direct mapping
      feat_char <- enc2utf8(as.character(feat_vec))

      # A missing (NA) categorical input takes the WoE of the fitted bin
      # holding one of the missing-value tokens, the na_categories default of
      # obwoe_sql(), so R and the generated SQL score it alike. na_woe is the
      # fallback when no such bin was fitted.
      sql_na_categories <- c("NA", "Missing", "")

      # Split by the separator the model was fitted with. The pieces are not
      # trimmed: a category with leading or trailing whitespace must still match.
      bin_labels <- unname(as.character(bins))
      woe_vals <- unname(woe)
      parts <- .ob_split_categories(bin_labels, bin_separator)

      # Category -> bin lookup table, resolved with one vectorized match(). A
      # category listed in more than one bin resolves to the FIRST such bin, as
      # the CASE expression of obwoe_sql() and ob_apply_woe_cat() do.
      keys <- unlist(parts, use.names = FALSE)
      owner <- rep.int(seq_along(bin_labels), lengths(parts))
      keep <- !duplicated(keys)
      keys <- keys[keep]
      owner <- owner[keep]

      is_missing <- is.na(feat_char)
      idx <- owner[match(feat_char, keys)]
      idx[is_missing] <- NA_integer_

      mapped_bin <- bin_labels[idx]
      mapped_woe <- as.numeric(woe_vals[idx])
      mapped_woe[is.na(idx)] <- as.numeric(na_woe)

      # The first bin holding a missing-value token is the missing-value bin.
      na_hit <- which(vapply(
        parts, function(p) any(p %in% sql_na_categories), logical(1)
      ))
      if (length(na_hit) > 0L && any(is_missing)) {
        mapped_bin[is_missing] <- bin_labels[na_hit[1L]]
        mapped_woe[is_missing] <- as.numeric(woe_vals[na_hit[1L]])
      } else {
        na_fallback[feat] <- sum(is_missing)
      }

      result[[bin_col]] <- mapped_bin
      result[[woe_col]] <- mapped_woe
    }
  }

  .ob_warn_na_fallback(na_fallback, na_woe)

  return(result)
}


#' @title Gains Table Statistics for Credit Risk Scorecard Evaluation
#'
#' @description
#' Computes a comprehensive gains table (also known as a lift table or
#' decile analysis) for evaluating the discriminatory power of credit scoring
#' models and optimal binning transformations. The gains table is a fundamental
#' tool in credit risk management for model validation, cutoff selection,
#' and regulatory reporting (Basel II/III, IFRS 9).
#'
#' This function accepts three types of input:
#' \enumerate{
#'   \item An \code{"obwoe"} object from \code{\link{obwoe}} (uses stored binning)
#'   \item A \code{data.frame} from \code{\link{obwoe_apply}} (uses bin/WoE columns)
#'   \item Any \code{data.frame} with a grouping variable (e.g., score deciles)
#' }
#'
#' For an \code{"obwoe"} object the counts, WoE, IV and total IV are the
#' fitted values (see \code{\link{obwoe}}, section "Weight of evidence and
#' information value"), so \code{metrics$total_iv} equals
#' \code{summary(obj)} and \code{\link{obwoe_select}}. Objects whose results
#' lack \code{is_na_bin} report their stored \code{woe}, \code{iv} and total
#' IV.
#' Only binary targets are supported: a feature fitted on a multinomial
#' target is an error.
#'
#' For a \code{data.frame}, the table's WoE and IV (and the total IV) are
#' computed from the event and non-event counts of the groups in \code{obj}
#' by the same formula, with smoothing
#' \code{woe_smoothing} (\eqn{a}) and \eqn{J} the number of groups:
#' \eqn{p_j = (n_{j,1} + a) / (N_1 + a J)}, \eqn{q_j = (n_{j,0} + a) / (N_0 + a J)},
#' \eqn{WoE_j = \ln(p_j / q_j)}, \eqn{IV_j = (p_j - q_j) WoE_j}. When the
#' groups are a \code{<feature>_bin} column, the group \code{"NA"} with fewer
#' rows than \code{min_level_count} gets WoE 0 and IV 0, the rule of
#' \code{\link{obwoe}} for a small missing-value bin. Grouping the
#' training rows by the \code{<feature>_bin} column of
#' \code{\link{obwoe_apply}} therefore reproduces the fitted WoE, IV and total
#' IV when the model was fitted with the same \code{woe_smoothing} and
#' \code{min_level_count}; on other data they are that sample's own WoE and
#' IV, not the fitted ones.
#'
#' @param obj Input object: an \code{"obwoe"} object, a \code{data.frame} from
#'   \code{\link{obwoe_apply}}, or any \code{data.frame} containing a grouping
#'   variable and target values.
#' @param target Integer vector of binary target values (0/1) or the name of
#'   the target column in \code{obj}. Required for \code{data.frame} inputs.
#'   For \code{"obwoe"} objects, the target is extracted automatically.
#' @param feature Character string specifying the feature/variable to analyze.
#'   For \code{"obwoe"} objects: defaults to the feature with highest IV.
#'   For \code{data.frame} objects: can be any column name representing groups
#'   (e.g., \code{"age_bin"}, \code{"age_woe"}, \code{"score_decile"}).
#' @param use_column Character string specifying which column type to use when
#'   \code{obj} is a \code{data.frame} from \code{\link{obwoe_apply}}:
#'   \describe{
#'     \item{\code{"bin"}}{Use the \code{<feature>_bin} column (default)}
#'     \item{\code{"woe"}}{Use the \code{<feature>_woe} column (groups by WoE values)}
#'     \item{\code{"auto"}}{Automatically detect: use \code{_bin} if available}
#'     \item{\code{"direct"}}{Use the \code{feature} column name directly (for any variable)}
#'   }
#' @param sort_by Character string specifying sort order for bins:
#'   \describe{
#'     \item{\code{"id"}}{The bin order of the fit (default), with the
#'       missing-value bin last. For a \code{data.frame}, the groups' natural
#'       order: factor levels, ascending value for a numeric column,
#'       alphabetical order otherwise.}
#'     \item{\code{"woe"}}{Descending WoE (highest risk first)}
#'     \item{\code{"event_rate"}}{Descending event rate}
#'     \item{\code{"bin"}}{The bins' natural (level) order if \code{obj} is a
#'       factor column, alphabetical order of the bin labels otherwise}
#'   }
#'   The order sets the rows of \code{table} and its cumulative columns; it
#'   does not affect \code{metrics}.
#' @param n_groups Integer. For continuous variables (e.g., scores), the number
#'   of groups (deciles) to create. Default is \code{NULL} (use existing groups).
#'   Set to 10 for standard decile analysis.
#' @param woe_smoothing Non-negative number. Smoothing constant of the WoE and
#'   IV computed for a \code{data.frame}; default \code{0.5}, the default of
#'   \code{\link{control.obwoe}}. \code{0} gives the unsmoothed values, with
#'   \code{NA} WoE and IV (and \code{NA} total IV and metrics) for a group
#'   without events or non-events. Ignored for an \code{"obwoe"} object,
#'   whose fitted values are used.
#' @param min_level_count Non-negative whole number. For a \code{data.frame}
#'   grouped by a \code{<feature>_bin} column, the missing-value group
#'   (\code{"NA"}) with fewer rows than this gets WoE 0 and IV 0; \code{0}
#'   turns this off. Default \code{20}, the default of
#'   \code{\link{control.obwoe}}. Ignored for an \code{"obwoe"} object.
#'
#' @return An S3 object of class \code{"obwoe_gains"} containing:
#' \describe{
#'   \item{\code{table}}{Data frame with 18 statistics per bin (see Details)}
#'   \item{\code{metrics}}{Named list of global performance metrics:
#'     \describe{
#'       \item{\code{ks}}{Kolmogorov-Smirnov statistic of the score
#'         (percent)}
#'       \item{\code{gini}}{Gini coefficient, \eqn{100 (2 AUC - 1)}
#'         (percent)}
#'       \item{\code{auc}}{AUC of the score, where a larger score indicates
#'         a higher event rate (proportion); the score is the WoE for an
#'         \code{"obwoe"} object (see Details for a \code{data.frame})}
#'       \item{\code{total_iv}}{Total Information Value}
#'       \item{\code{ks_bin}}{Bin where the maximum KS occurs, bins sorted by
#'         decreasing score}
#'     }
#'     \code{auc}, \code{gini}, \code{ks} and \code{ks_bin} are \code{NA}
#'     when the score of a non-empty bin is undefined (a WoE with
#'     \code{woe_smoothing = 0} and a bin lacking events or non-events) or
#'     the target has one class.
#'   }
#'   \item{\code{feature}}{Feature/variable name analyzed}
#'   \item{\code{n_bins}}{Number of bins/groups}
#'   \item{\code{n_obs}}{Total observations}
#'   \item{\code{event_rate}}{Overall event rate}
#' }
#'
#' @details
#' \subsection{Gains Table Construction}{
#'
#' The gains table is constructed by:
#' \enumerate{
#'   \item Sorting observations by risk score or WoE (highest risk first)
#'   \item Grouping into bins (pre-defined or created via quantiles)
#'   \item Computing bin-level and cumulative statistics
#' }
#'
#' The table enables assessment of model rank-ordering ability: a well-calibrated
#' model should show monotonically increasing event rates as risk score increases.
#' }
#'
#' \subsection{Bin-Level Statistics (18 metrics)}{
#'
#' \tabular{lll}{
#'   \strong{Column} \tab \strong{Formula} \tab \strong{Description} \cr
#'   \code{bin} \tab - \tab Bin label or interval \cr
#'   \code{count} \tab \eqn{n_i} \tab Total observations in bin \cr
#'   \code{count_pct} \tab \eqn{n_i / N} \tab Proportion of total population \cr
#'   \code{pos_count} \tab \eqn{n_{i,1}} \tab Event count (Bad, target=1) \cr
#'   \code{neg_count} \tab \eqn{n_{i,0}} \tab Non-event count (Good, target=0) \cr
#'   \code{is_na_bin} \tab - \tab \code{TRUE} for the missing-value bin \cr
#'   \code{neutral_na_bin} \tab - \tab \code{TRUE} for a missing-value bin
#'     scored at WoE 0 (fewer rows than \code{min_level_count}) \cr
#'   \code{is_special_bin} \tab - \tab \code{TRUE} for a special-value bin \cr
#'   \code{pos_rate} \tab \eqn{n_{i,1} / n_i} \tab Event rate (Bad rate) in bin \cr
#'   \code{neg_rate} \tab \eqn{n_{i,0} / n_i} \tab Non-event rate (Good rate) \cr
#'   \code{pos_pct} \tab \eqn{n_{i,1} / N_1} \tab Distribution of events \cr
#'   \code{neg_pct} \tab \eqn{n_{i,0} / N_0} \tab Distribution of non-events \cr
#'   \code{odds} \tab \eqn{n_{i,1} / n_{i,0}} \tab Odds of event \cr
#'   \code{log_odds} \tab \eqn{\ln(\text{odds})} \tab Log-odds (logit) \cr
#'   \code{woe} \tab \eqn{\ln(p_i / q_i)} \tab Weight of Evidence (fitted value) \cr
#'   \code{iv} \tab \eqn{(p_i - q_i) \cdot WoE_i} \tab Information Value contribution (fitted value) \cr
#'   \code{cum_pos_pct} \tab \eqn{\sum_{j \le i} p_j} \tab Cumulative events captured \cr
#'   \code{cum_neg_pct} \tab \eqn{\sum_{j \le i} q_j} \tab Cumulative non-events \cr
#'   \code{ks} \tab \eqn{|F_1(i) - F_0(i)|} \tab KS statistic at bin \cr
#'   \code{lift} \tab \eqn{\text{pos\_rate} / \bar{p}} \tab Lift over random \cr
#'   \code{capture_rate} \tab \eqn{cum\_pos\_pct} \tab Cumulative capture rate
#' }
#' }
#'
#' \subsection{Global Performance Metrics}{
#'
#' The metrics describe a score that is constant within each bin, with a
#' larger score indicating a higher event rate. They are computed from the
#' bins sorted by decreasing score, the missing-value bin included; bins with
#' equal score are merged, so a tie between an event and a non-event counts
#' one half. The score is:
#' \itemize{
#'   \item for an \code{"obwoe"} object, the fitted WoE;
#'   \item for a \code{<feature>_bin} column, the deployed WoE of the bin,
#'     read from the \code{<feature>_woe} column of the same
#'     \code{\link{obwoe_apply}} output (an error if it is not constant
#'     within a bin). Without that column, the WoE computed from the counts of
#'     \code{obj}, which uses the sample's own labels: on data not used for
#'     fitting it ranks the bins by their observed event rate and overstates
#'     the AUC of the deployed score;
#'   \item for a numeric column (a score, or a \code{<feature>_woe} column),
#'     the value of the group;
#'   \item for quantile groups (\code{n_groups}) and ordered factors, the
#'     group order (\code{G01 < G02 < ...}, the order of the score);
#'   \item for character columns and unordered factors, which have no order
#'     of their own, the WoE of the group computed from its counts. This
#'     ranks the groups by their observed event rate, the most favorable
#'     order, so the AUC is an upper bound for any score on those groups.
#' }
#' A score where larger values mean a lower event rate, such as a credit
#' score where higher is safer, has an AUC below 0.5 and a negative Gini;
#' its discrimination is \eqn{1 - AUC}.
#'
#' \strong{Kolmogorov-Smirnov (KS) Statistic}:
#' Maximum absolute difference between cumulative distributions of events
#' and non-events, accumulated by decreasing score. The \code{ks} column of
#' \code{table} follows the display order instead.
#'
#' \deqn{KS = \max_i |F_1(i) - F_0(i)|}
#'
#' \tabular{ll}{
#'   \strong{KS Range} \tab \strong{Interpretation} \cr
#'   < 20\% \tab Poor discrimination \cr
#'   20-40\% \tab Acceptable \cr
#'   40-60\% \tab Good \cr
#'   60-75\% \tab Very good \cr
#'   > 75\% \tab Excellent (verify for data leakage)
#' }
#'
#' \strong{Area Under ROC Curve (AUC)}:
#' AUC of the score, where a larger score indicates a higher event rate:
#' the probability that a randomly chosen event has a larger score than a
#' randomly chosen non-event, ties counted one half. For an \code{"obwoe"}
#' object it is the AUC of the WoE score. It equals the trapezoidal area under
#' the ROC curve of the bins sorted by decreasing score and the Mann-Whitney
#' statistic of the binned score on the observations.
#'
#' \deqn{AUC = \frac{1}{N_1 N_0} \sum_{i} n_{i,1}
#'   \left( \sum_{j : s_j < s_i} n_{j,0} + \tfrac{1}{2} n_{i,0} \right)}
#'
#' \strong{Gini Coefficient}:
#' \deqn{Gini = 2 \times AUC - 1,}
#' reported in percent; negative when the score ranks events below
#' non-events.
#'
#' \strong{Total Information Value (IV)}:
#' For an \code{"obwoe"} object, the fitted total IV (the sum of the
#' \code{iv} column). For a \code{data.frame}, the sum of the \code{iv}
#' column computed from the grouped counts. See \code{\link{obwoe}} for
#' interpretation guidelines.
#' }
#'
#' \subsection{Use Cases}{
#'
#' \strong{Model Validation}:
#' Verify rank-ordering (monotonic event rates) and acceptable KS/Gini.
#'
#' \strong{Cutoff Selection}:
#' Identify the bin where the model provides optimal separation for
#' business rules (e.g., auto-approve above score X).
#'
#' \strong{Population Stability}:
#' Compare gains tables over time to detect model drift.
#'
#' \strong{Regulatory Reporting}:
#' Generate metrics required by Basel II/III and IFRS 9 frameworks.
#' }
#'
#' @references
#' Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
#' Intelligent Credit Scoring. \emph{John Wiley & Sons}.
#' \doi{10.1002/9781119201731}
#'
#' Thomas, L. C., Edelman, D. B., & Crook, J. N. (2002). Credit Scoring
#' and Its Applications. \emph{SIAM Monographs on Mathematical Modeling
#' and Computation}. \doi{10.1137/1.9780898718317}
#'
#' Anderson, R. (2007). The Credit Scoring Toolkit: Theory and Practice
#' for Retail Credit Risk Management. \emph{Oxford University Press}.
#'
#' Hand, D. J., & Henley, W. E. (1997). Statistical Classification Methods
#' in Consumer Credit Scoring: A Review. \emph{Journal of the Royal
#' Statistical Society: Series A}, 160(3), 523-541.
#' \doi{10.1111/j.1467-985X.1997.00078.x}
#'
#' @seealso
#' \code{\link{obwoe}} for optimal binning,
#' \code{\link{obwoe_apply}} for scoring new data,
#' \code{\link{plot.obwoe_gains}} for visualization (cumulative gains, KS, lift).
#'
#' @examples
#' \donttest{
#' # =============================================================================
#' # Example 1: From obwoe Object (Standard Usage)
#' # =============================================================================
#' set.seed(42)
#' n <- 1000
#' df <- data.frame(
#'   age = rnorm(n, 40, 15),
#'   income = exp(rnorm(n, 10, 0.8)),
#'   score = rnorm(n, 600, 100),
#'   target = rbinom(n, 1, 0.15)
#' )
#'
#' model <- obwoe(df, target = "target")
#' gains <- obwoe_gains(model, feature = "age")
#' print(gains)
#'
#' # Access metrics
#' cat("KS:", gains$metrics$ks, "%\n")
#' cat("Gini:", gains$metrics$gini, "%\n")
#'
#' # =============================================================================
#' # Example 2: From obwoe_apply Output - Using Bin Column
#' # =============================================================================
#' scored <- obwoe_apply(df, model)
#'
#' # Default: uses age_bin column
#' gains_bin <- obwoe_gains(scored,
#'   target = df$target, feature = "age",
#'   use_column = "bin"
#' )
#'
#' # =============================================================================
#' # Example 3: From obwoe_apply Output - Using WoE Column
#' # =============================================================================
#' # Group by WoE values (continuous analysis)
#' gains_woe <- obwoe_gains(scored,
#'   target = df$target, feature = "age",
#'   use_column = "woe", n_groups = 5
#' )
#'
#' # =============================================================================
#' # Example 4: Any Variable - Score Decile Analysis
#' # =============================================================================
#' # Create score deciles manually
#' df$score_decile <- cut(df$score,
#'   breaks = quantile(df$score, probs = seq(0, 1, 0.1)),
#'   include.lowest = TRUE, labels = 1:10
#' )
#'
#' # Analyze score deciles directly
#' gains_score <- obwoe_gains(df,
#'   target = "target", feature = "score_decile",
#'   use_column = "direct"
#' )
#' print(gains_score)
#'
#' # =============================================================================
#' # Example 5: Automatic Decile Creation
#' # =============================================================================
#' # Use n_groups to automatically create quantile groups
#' gains_auto <- obwoe_gains(df,
#'   target = "target", feature = "score",
#'   use_column = "direct", n_groups = 10
#' )
#' }
#' @importFrom utils head tail
#' @export
obwoe_gains <- function(obj,
                        target = NULL,
                        feature = NULL,
                        use_column = c("auto", "bin", "woe", "direct"),
                        sort_by = c("id", "woe", "event_rate", "bin"),
                        n_groups = NULL,
                        woe_smoothing = 0.5,
                        min_level_count = 20L) {
  use_column <- match.arg(use_column)
  sort_by <- match.arg(sort_by)
  .ob_check_number(woe_smoothing, "woe_smoothing")
  if (woe_smoothing < 0) {
    stop("'woe_smoothing' must be >= 0.", call. = FALSE)
  }
  min_level_count <- .ob_check_count(min_level_count, "min_level_count")

  # ------------------------------------------------------------------------#
  # 1. Input Validation and Data Extraction
  # ------------------------------------------------------------------------#

  if (inherits(obj, "obwoe")) {
    # Case A: Input is an 'obwoe' object (training result)
    # ---------------------------------------------------#
    if (is.null(feature)) {
      # Default: Select the feature with the highest Total IV
      summ <- obj$summary[!obj$summary$error, ]
      # which.max() on an all-NA column returns integer(0), which indexes to
      # character(0) and only fails much later with an opaque
      # "attempt to select less than one element in get1index" error.
      if (nrow(summ) == 0L || !any(is.finite(summ$total_iv))) {
        stop(
          "Cannot pick a feature automatically: no successfully binned feature ",
          "has a finite Information Value. Pass 'feature' explicitly, or check ",
          "summary(obj) to see which features errored."
        )
      }
      feature <- summ$feature[which.max(summ$total_iv)]
    }

    res <- obj$results[[feature]]

    if (is.null(res) || !is.null(res$error)) {
      stop(sprintf("Feature '%s' has no valid binning results in the provided object.", feature))
    }
    if (is.matrix(res$woe) || is.null(res$count_pos)) {
      n_cls <- if (is.matrix(res$woe)) ncol(res$woe) else length(obj$target_levels)
      stop(sprintf(
        "obwoe_gains() supports binary targets; feature '%s' was fitted on a %d-class target.",
        feature, n_cls
      ), call. = FALSE)
    }

    # Counts, WoE, IV and total IV as fitted; never recomputed here.
    summ_iv <- obj$summary$total_iv[match(feature, obj$summary$feature)]
    rb <- .ob_reported_bins(res, summ_iv)
    gt <- .build_gains_table(rb$bin, rb$count, rb$count_pos, rb$count_neg,
      rb$woe, sort_by, rb$id,
      iv = rb$iv, is_na_bin = rb$is_na_bin, is_special_bin = rb$is_special_bin,
      neutral_na_bin = rb$neutral_na_bin
    )
    total_iv <- rb$total_iv
    rank_score <- NULL
  } else if (is.data.frame(obj)) {
    # Case B: Input is a data.frame (e.g., from obwoe_apply or bake)
    # -------------------------------------------------------------#
    if (is.null(target)) {
      stop("The 'target' argument is required when 'obj' is a data.frame.")
    }

    # Resolve target vector
    if (is.character(target) && length(target) == 1 && target %in% names(obj)) {
      target_vec <- .ob_integer_target(obj[[target]])
    } else {
      target_vec <- .ob_integer_target(target)
    }

    if (length(target_vec) != nrow(obj)) {
      stop("The 'target' vector length must match the number of rows in 'obj'.")
    }

    # Resolve feature name automatically if NULL
    if (is.null(feature)) {
      # Look for columns ending in _bin or _woe
      bin_cols <- grep("_bin$", names(obj), value = TRUE)
      woe_cols <- grep("_woe$", names(obj), value = TRUE)

      if (length(bin_cols) > 0) {
        feature <- sub("_bin$", "", bin_cols[1])
      } else if (length(woe_cols) > 0) {
        feature <- sub("_woe$", "", woe_cols[1])
      } else {
        stop("No '_bin' or '_woe' columns found. Please specify 'feature' and 'use_column'.")
      }
    }

    # Grouping column; WoE and IV are computed from the grouped counts.
    group_col <- NULL

    if (use_column == "direct") {
      group_col <- feature
    } else if (use_column == "woe") {
      group_col <- paste0(feature, "_woe")
    } else if (use_column == "bin") {
      group_col <- paste0(feature, "_bin")
    } else {
      # "auto": Try _bin, then _woe, then direct
      c_bin <- paste0(feature, "_bin")
      c_woe <- paste0(feature, "_woe")

      if (c_bin %in% names(obj)) {
        group_col <- c_bin
      } else if (c_woe %in% names(obj)) {
        group_col <- c_woe
      } else if (feature %in% names(obj)) {
        group_col <- feature
      } else {
        stop(sprintf("Could not automatically locate columns for feature '%s'.", feature))
      }
    }

    # Validate column existence
    if (!group_col %in% names(obj)) {
      if (feature %in% names(obj)) {
        group_col <- feature
      } else {
        stop(sprintf("Grouping column '%s' not found in data.", group_col))
      }
    }

    group_vec <- obj[[group_col]]
    quantiled <- FALSE

    # Quantile Grouping (Deciles/Percentiles) if requested
    if (!is.null(n_groups) && is.numeric(group_vec)) {
      probs <- seq(0, 1, length.out = n_groups + 1)
      # Use unique() to handle ties (e.g., zero-inflated data)
      breaks <- unique(stats::quantile(group_vec, probs = probs, na.rm = TRUE))

      if (length(breaks) < 2) {
        warning("Insufficient unique values to create groups. Treating as discrete.")
        group_vec <- as.character(group_vec)
      } else {
        # Create ordered factor for quantiles
        group_vec <- cut(group_vec,
          breaks = breaks,
          include.lowest = TRUE,
          labels = paste0("G", formatC(1:(length(breaks) - 1), width = 2, flag = "0"))
        )
        quantiled <- TRUE
      }
    }

    # -------------------------------------------------------------#
    # 2. Aggregation (Observation Level -> Bin Level)
    # -------------------------------------------------------------#

    # Ensure factor levels are respected if present, otherwise sort unique values
    if (is.factor(group_vec)) {
      bins <- levels(group_vec)
      # Filter out unused levels to avoid rows with 0 counts
      bins <- bins[bins %in% unique(as.character(group_vec[!is.na(group_vec)]))]
      # Keep 'bins' itself as a factor (not a plain character vector) so
      # that .build_gains_table()'s is.factor(bins) branch actually
      # triggers and orders rows by the original level order (e.g. the
      # ascending numeric order cut() produces) instead of falling back
      # to a lexicographic sort, where '[' (ASCII 91) sorts after '('
      # (ASCII 40) and pushes a bin like "[-Inf,x]" to the last row.
      bins <- factor(bins, levels = bins)
    } else if (is.numeric(group_vec)) {
      # Numeric groups (a WoE column, or a discrete score used directly) are
      # ordered by value: sorting their string forms would put "10" before "2"
      # and "-1.8" before "-3.1", out of score order.
      bins <- unique(as.character(group_vec[!is.na(group_vec)]))
      bins <- bins[order(as.numeric(bins))]
    } else {
      bins <- sort(unique(as.character(group_vec[!is.na(group_vec)])))
    }

    # Convert to factor for robust tapply aggregation
    f_bins <- factor(as.character(group_vec), levels = bins)

    # Vectorized aggregation
    counts <- as.vector(tapply(rep(1, length(f_bins)), f_bins, sum, default = 0))
    pos_counts <- as.vector(tapply(target_vec, f_bins, function(x) sum(x == 1, na.rm = TRUE), default = 0))
    neg_counts <- counts - pos_counts

    # WoE and IV of the reporting convention over the groups, so grouping the
    # training rows by a fitted "<feature>_bin" column reproduces the fit.
    wi <- .ob_woe_iv(pos_counts, neg_counts, woe_smoothing)
    woe <- wi$woe

    # Create id vector for data.frame case (sequential ordering)
    id <- seq_along(bins)

    # A "<feature>_bin" column labels the missing-value bin "NA" and the
    # special-value bins "special:<value>".
    bin_col <- identical(group_col, paste0(feature, "_bin"))
    na_group <- if (bin_col) {
      as.character(bins) == "NA"
    } else {
      rep(FALSE, length(bins))
    }
    sp_group <- bin_col & startsWith(as.character(bins), "special:")
    # As in obwoe(), a missing-value bin below min_level_count rows is
    # scored at WoE 0 and adds no IV.
    neutral_group <- na_group & min_level_count > 0 & counts < min_level_count
    wi$woe[neutral_group] <- 0
    wi$iv[neutral_group] <- 0
    woe <- wi$woe

    # Score that ranks the groups for AUC and KS: for bin labels the deployed
    # "<feature>_woe" of the bin (else the in-sample WoE from the counts), the
    # group's own value for a numeric column (a score or a WoE column), the
    # group order for quantile groups and ordered factors, and the WoE from
    # the counts for unordered groups.
    woe_col <- paste0(feature, "_woe")
    rank_score <- if (bin_col && woe_col %in% names(obj) && is.numeric(obj[[woe_col]])) {
      per_bin <- split(obj[[woe_col]], f_bins)
      one <- vapply(per_bin, function(v) length(unique(v)) == 1L, logical(1))
      if (!all(one)) {
        stop(sprintf(
          "Column '%s' is not constant within the bins of '%s' (bin %s); the two columns must come from the same obwoe_apply() call.",
          woe_col, group_col, sQuote(names(per_bin)[!one][1L], FALSE)
        ), call. = FALSE)
      }
      vapply(per_bin, `[`, numeric(1), 1L, USE.NAMES = FALSE)
    } else if (bin_col) {
      NULL
    } else if (quantiled || is.ordered(group_vec)) {
      as.numeric(id)
    } else if (is.numeric(group_vec)) {
      as.numeric(as.character(bins))
    } else {
      NULL
    }

    # Pass aggregated vectors to builder
    gt <- .build_gains_table(bins, counts, pos_counts, neg_counts, woe, sort_by, id,
      iv = wi$iv, is_na_bin = na_group, is_special_bin = sp_group,
      neutral_na_bin = neutral_group
    )
    total_iv <- sum(wi$iv)
  } else {
    stop("Argument 'obj' must be an 'obwoe' object or a 'data.frame'.")
  }

  # ------------------------------------------------------------------------#
  # 3. Global Metric Calculation (Post-Construction)
  # ------------------------------------------------------------------------#

  # AUC, Gini and KS of the ranking score (the WoE unless the groups carry a
  # score of their own), from the groups sorted by decreasing score (shared
  # with obwoe_select()); the display order of the table plays no part.
  score <- if (is.null(rank_score)) gt$woe else rank_score[gt$id]
  disc <- .ob_auc_ks_binned(gt$pos_count, gt$neg_count, score)
  ks_bin <- if (is.na(disc$ks_index)) NA_character_ else as.character(gt$bin[disc$ks_index])

  result <- list(
    table = gt,
    metrics = list(
      ks = disc$ks * 100, # percent
      gini = disc$gini * 100, # percent
      auc = disc$auc,
      total_iv = total_iv,
      ks_bin = ks_bin
    ),
    feature = feature,
    n_bins = nrow(gt),
    n_obs = sum(gt$count)
  )

  class(result) <- "obwoe_gains"
  return(result)
}


#' @keywords internal
.build_gains_table <- function(bins, counts, pos_counts, neg_counts, woe, sort_by, id,
                               iv = NULL, is_na_bin = rep(FALSE, length(bins)),
                               is_special_bin = rep(FALSE, length(bins)),
                               neutral_na_bin = rep(FALSE, length(bins))) {
  # 1. Create Temporary Data Frame for Safe Sorting
  # ---------------------------------------------#
  df <- data.frame(
    id = id,
    bin = bins,
    count = counts,
    pos_count = pos_counts,
    neg_count = neg_counts,
    woe = woe,
    is_na_bin = as.logical(is_na_bin),
    neutral_na_bin = as.logical(neutral_na_bin),
    is_special_bin = as.logical(is_special_bin),
    stringsAsFactors = FALSE # Avoid converting bins to factors prematurely
  )
  # Fitted per-bin IV, sorted with its bin; NULL computes it from 'woe'.
  if (!is.null(iv)) df$iv_fit <- as.numeric(iv)

  # Pre-calculate event rate for sorting purposes
  df$pos_rate <- ifelse(df$count > 0, df$pos_count / df$count, 0)

  # 2. APPLY SORTING (CRITICAL STEP)
  # --------------------------------#
  # Sorting must happen BEFORE calculating cumulative metrics.
  # Otherwise, KS and Lift curves will be mathematically incorrect.

  if (sort_by == "woe") {
    # Descending WoE (Typically: High Score/Good -> Low Score/Bad)
    # Note: Check your specific WoE sign convention.
    # If WoE = ln(Bad/Good), High WoE = High Risk.
    # If WoE = ln(Good/Bad), High WoE = Low Risk.
    # Standard gains tables usually go from High Risk to Low Risk.
    ord <- order(df$woe, decreasing = TRUE)
  } else if (sort_by == "event_rate") {
    # Descending Event Rate (High Risk -> Low Risk)
    ord <- order(df$pos_rate, decreasing = TRUE)
  } else if (sort_by == "id") {
    # Original Algorithm Order (Respecting internal logic)
    ord <- order(df$id)
  } else {
    # "bin": Alphabetical or Factor Order
    if (is.factor(bins)) {
      ord <- order(bins) # Respects levels
    } else {
      ord <- order(df$bin) # Alphabetical
    }
  }

  # Reorder the dataframe
  df <- df[ord, ]

  # 3. Calculate Global Totals (Invariant)
  # --------------------------------------#
  total_pos <- sum(df$pos_count)
  total_neg <- sum(df$neg_count)
  total_n <- sum(df$count)

  # Division by zero protection
  if (total_pos == 0) total_pos <- 1
  if (total_neg == 0) total_neg <- 1
  if (total_n == 0) total_n <- 1

  overall_rate <- total_pos / (total_pos + total_neg)

  # 4. Calculate Vectorized Metrics (Bin Level)
  # -------------------------------------------#
  df$count_pct <- df$count / total_n
  # Same 0/0 guard as pos_rate: an empty bin gets a rate of 0, not NaN.
  df$neg_rate <- ifelse(df$count > 0, df$neg_count / df$count, 0)

  # Distributions (Share of Total)
  df$pos_pct <- df$pos_count / total_pos # % of Total Events (Recall per bin)
  df$neg_pct <- df$neg_count / total_neg # % of Total Non-Events

  # Odds and Log-Odds
  df$odds <- ifelse(df$neg_count > 0, df$pos_count / df$neg_count, NA)
  df$log_odds <- ifelse(!is.na(df$odds) & df$odds > 0, log(df$odds), 0)

  # Information Value: the fitted value when supplied, otherwise
  # (Dist_Event - Dist_NonEvent) * WoE.
  if (is.null(df$iv_fit)) {
    term <- (df$pos_pct - df$neg_pct) * df$woe
    df$iv <- ifelse(is.finite(term), term, 0)
  } else {
    df$iv <- df$iv_fit
    df$iv_fit <- NULL
  }

  # 5. Calculate Cumulative Metrics (Correctly Ordered)
  # ---------------------------------------------------#
  df$cum_pos_pct <- cumsum(df$pos_pct)
  df$cum_neg_pct <- cumsum(df$neg_pct)

  # KS Statistic: Max absolute difference between cumulative distributions
  df$ks <- abs(df$cum_pos_pct - df$cum_neg_pct)

  # Lift: Segment Event Rate / Overall Event Rate
  # A plain `if`, not ifelse(): the test is a scalar, and ifelse() returns a
  # result shaped like its test, so it collapsed the whole column to the lift
  # of the first bin.
  df$lift <- if (overall_rate > 0) {
    df$pos_rate / overall_rate
  } else {
    rep(0, nrow(df))
  }

  # Capture Rate (Cumulative % of Events)
  df$capture_rate <- df$cum_pos_pct

  # Cleanup
  rownames(df) <- NULL
  return(df)
}


#' @method print obwoe_gains
#' @export
print.obwoe_gains <- function(x, digits = 4, ...) {
  cat("Gains Table:", x$feature, "\n")
  cat(strrep("=", 50), "\n\n")

  cat(sprintf("Observations: %d  |  Bins: %d\n", x$n_obs, x$n_bins))
  cat(sprintf("Total IV: %.4f\n\n", x$metrics$total_iv))

  cat("Performance Metrics:\n")
  cat(sprintf("  KS Statistic: %.2f%%\n", x$metrics$ks))
  cat(sprintf("  Gini Coefficient: %.2f%%\n", x$metrics$gini))
  cat(sprintf("  AUC: %.4f\n\n", x$metrics$auc))

  # Print table with key columns
  display_cols <- c("bin", "count", "pos_rate", "woe", "iv", "cum_pos_pct", "ks", "lift")
  tbl <- x$table[, display_cols]

  tbl$pos_rate <- sprintf("%.2f%%", tbl$pos_rate * 100)
  tbl$woe <- round(tbl$woe, digits)
  tbl$iv <- round(tbl$iv, digits)
  tbl$cum_pos_pct <- sprintf("%.1f%%", tbl$cum_pos_pct * 100)
  tbl$ks <- sprintf("%.1f%%", tbl$ks * 100)
  tbl$lift <- round(tbl$lift, 2)

  print(tbl, row.names = FALSE)

  invisible(x)
}


#' @title Plot Gains Table
#'
#' @description
#' Visualizes gains table metrics including cumulative capture curves,
#' KS plot, and lift chart.
#'
#' @param x An object of class \code{"obwoe_gains"}.
#' @param type Character string: \code{"cumulative"} (default), \code{"ks"},
#'   \code{"lift"}, or \code{"woe_iv"}.
#' @param ... Additional arguments passed to plotting functions.
#'
#' @return Invisibly returns \code{NULL}.
#'
#' @method plot obwoe_gains
#' @export
plot.obwoe_gains <- function(x, type = c("cumulative", "ks", "lift", "woe_iv"), ...) {
  type <- match.arg(type)
  gt <- x$table

  old_par <- par(mar = c(5, 4, 4, 4))
  on.exit(par(old_par))

  if (type == "cumulative") {
    # Cumulative capture curve. The x-axis is "% Population", which must
    # follow the actual (possibly unequal) size of each bin, not just its
    # rank -- seq_len(n) / n silently assumes every bin holds the same
    # share of the population, which is essentially never true. gt$count_pct
    # already carries the real per-bin population share.
    cum_pct <- cumsum(gt$count_pct)

    plot(cum_pct * 100, gt$cum_pos_pct * 100,
      type = "b", pch = 19, col = "#F44336",
      xlab = "% Population (sorted by risk)",
      ylab = "% Events Captured",
      main = paste("Cumulative Gains:", x$feature),
      xlim = c(0, 100), ylim = c(0, 100), ...
    )

    # Add random line
    abline(0, 1, lty = 2, col = "gray50")

    # Add perfect model line
    event_pct <- sum(gt$pos_count) / sum(gt$count)
    segments(0, 0, event_pct * 100, 100, lty = 3, col = "gray30")
    segments(event_pct * 100, 100, 100, 100, lty = 3, col = "gray30")

    legend("bottomright",
      legend = c("Model", "Random", "Perfect"),
      lty = c(1, 2, 3),
      col = c("#F44336", "gray50", "gray30"),
      pch = c(19, NA, NA), bty = "n"
    )
  } else if (type == "ks") {
    # KS plot
    n <- nrow(gt)
    x_axis <- seq_len(n)

    plot(x_axis, gt$cum_pos_pct * 100,
      type = "b", pch = 19, col = "#F44336",
      xlab = "Bin (sorted by risk)",
      ylab = "Cumulative %",
      main = paste("KS Plot:", x$feature, "| KS =", round(x$metrics$ks, 1), "%"),
      ylim = c(0, 100), ...
    )

    lines(x_axis, gt$cum_neg_pct * 100, type = "b", pch = 17, col = "#2196F3")

    # Mark maximum KS
    ks_idx <- which.max(gt$ks)
    segments(ks_idx, gt$cum_neg_pct[ks_idx] * 100,
      ks_idx, gt$cum_pos_pct[ks_idx] * 100,
      col = "#4CAF50", lwd = 2
    )

    legend("bottomright",
      legend = c("Events (Bad)", "Non-Events (Good)", "Max KS"),
      lty = 1, pch = c(19, 17, NA),
      col = c("#F44336", "#2196F3", "#4CAF50"),
      lwd = c(1, 1, 2), bty = "n"
    )
  } else if (type == "lift") {
    # Lift chart
    barplot(gt$lift,
      names.arg = substr(gt$bin, 1, 10),
      col = ifelse(gt$lift > 1, "#4CAF50", "#F44336"),
      border = NA,
      las = 2,
      ylab = "Lift",
      main = paste("Lift Chart:", x$feature), ...
    )

    abline(h = 1, lty = 2, col = "gray50")
  } else if (type == "woe_iv") {
    # WoE and IV bars
    par(mar = c(6, 4, 4, 4))

    bp <- barplot(gt$woe,
      names.arg = substr(gt$bin, 1, 10),
      col = ifelse(gt$woe >= 0, "#4CAF50", "#F44336"),
      border = NA,
      las = 2,
      ylab = "Weight of Evidence",
      main = paste("WoE & IV:", x$feature), ...
    )

    abline(h = 0, lty = 1, col = "gray30")

    # Overlay IV as points
    par(new = TRUE)
    plot(bp, gt$iv,
      type = "b", pch = 17, col = "#FF9800",
      axes = FALSE, xlab = "", ylab = "",
      ylim = c(0, max(gt$iv, na.rm = TRUE) * 1.2)
    )

    axis(4, col = "#FF9800", col.axis = "#FF9800")
    mtext("IV Contribution", side = 4, line = 2.5, col = "#FF9800")
  }

  invisible(NULL)
}
