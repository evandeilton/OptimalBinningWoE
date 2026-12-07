# ============================================================================ #
# step_obwoe: Optimal Binning and WoE Transformation for tidymodels
# ============================================================================ #

#' @title Valid Binning Algorithms
#'
#' @description
#' Internal function returning the vector of all valid algorithm identifiers
#' supported by the OptimalBinningWoE package. Used for validation and
#' parameter definition.
#'
#' @return A character vector of valid algorithm names including "auto".
#'
#' @export
.valid_algorithms <- function() {
  c(
    "auto",
    # Universal (numerical and categorical)
    "jedi", "jedi_mwoe", "cm", "dp", "dmiv", "fetb", "mob", "orbe", "sketch", "udt",
    # Categorical only
    "gmb", "ivb", "mba", "milp", "sab", "sblp", "swb",
    # Numerical only
    "bb", "ewb", "fast_mdlp", "ir", "kmb", "ldb", "lpdb", "mblp",
    "mdlp", "mrblp", "oslp", "ubsd"
  )
}


#' @title Numerical-Only Algorithms
#'
#' @description
#' Internal function returning algorithm identifiers that support only
#' numerical features.
#'
#' @return A character vector of numerical-only algorithm names.
#'
#' @export
.numerical_only_algorithms <- function() {
  c(
    "bb", "ewb", "fast_mdlp", "ir", "kmb", "ldb", "lpdb", "mblp",
    "mdlp", "mrblp", "oslp", "ubsd"
  )
}


#' @title Categorical-Only Algorithms
#'
#' @description
#' Internal function returning algorithm identifiers that support only
#' categorical features.
#'
#' @return A character vector of categorical-only algorithm names.
#'
#' @export
.categorical_only_algorithms <- function() {
  c("gmb", "ivb", "mba", "milp", "sab", "sblp", "swb")
}


#' @title Universal Algorithms
#'
#' @description
#' Internal function returning algorithm identifiers that support both
#' numerical and categorical features.
#'
#' @return A character vector of universal algorithm names.
#'
#' @export
.universal_algorithms <- function() {
  c("jedi", "jedi_mwoe", "cm", "dp", "dmiv", "fetb", "mob", "orbe", "sketch", "udt")
}


#' @title Optimal Binning and WoE Transformation Step
#'
#' @description
#' \code{step_obwoe()} creates a \emph{specification} of a recipe step that
#' discretizes predictor variables using one of 29 state-of-the-art optimal
#' binning algorithms and transforms them into Weight of Evidence (WoE) values.
#' This step fully integrates the \strong{OptimalBinningWoE} package into the
#' \code{tidymodels} framework, supporting supervised discretization for
#' binary classification targets with extensive hyperparameter tuning
#' capabilities.
#'
#' @inheritParams recipes::step_center
#' @param ... One or more selector functions to choose variables for this step.
#'   See \code{\link[recipes]{selections}} for available selectors. Common
#'   choices include \code{all_predictors()}, \code{all_numeric_predictors()},
#'   or \code{all_nominal_predictors()}. Ensure the selected variables are
#'   compatible with the chosen \code{algorithm} (e.g., do not apply
#'   \code{"mdlp"} to categorical data).
#' @param role For variables created by this step, what role should they have?
#'
#'   Default is \code{"predictor"}.
#' @param trained A logical indicating whether the step has been trained
#'   (fitted). This should not be set manually.
#' @param outcome A character string specifying the name of the binary
#'   response variable. This argument is \strong{required} as all
#'   binning algorithms are supervised. The outcome must exist in the training
#'   data provided to \code{prep()}. It is coded as in \code{\link{obwoe}}:
#'   numeric \code{0}/\code{1} (event \code{1}), or a factor, character or
#'   logical vector with two values (event chosen by \code{event_level}).
#'   Character values are ordered as \code{sort(unique(outcome))}; logical
#'   values as \code{FALSE}, \code{TRUE}. Other numeric codings (such as
#'   \code{1}/\code{2}) are an error at \code{prep()}, and so is an outcome
#'   with three or more classes: \code{bake()} writes one WoE column per
#'   variable, while a multinomial outcome has one WoE per class (use
#'   \code{\link{obwoe}} and \code{\link{obwoe_sql}} with
#'   \code{class_index} for those). The event level is not
#'   announced during \code{prep()}; \code{tidy()} reports it in the column
#'   \code{event_level}.
#' @param event_level Which of the two ordered values of a factor, character
#'   or logical binary outcome is the event: \code{"second"} (default) or
#'   \code{"first"}. Ignored for numeric \code{0}/\code{1} and multinomial
#'   outcomes. See \code{\link{obwoe}}.
#' @param algorithm Character string specifying the binning algorithm to use.
#'   Use \code{"auto"} (default) for automatic selection based on target type:
#'   \code{"jedi"} for binary targets, \code{"jedi_mwoe"} for multinomial.
#'
#'   Available algorithms are organized by supported feature types:
#'
#'   \strong{Universal (numerical and categorical):}
#'   \code{"auto"}, \code{"jedi"}, \code{"jedi_mwoe"}, \code{"cm"}, \code{"dp"},
#'   \code{"dmiv"}, \code{"fetb"}, \code{"mob"}, \code{"orbe"}, \code{"sketch"},
#'   \code{"udt"}
#'
#'   \strong{Numerical only:}
#'   \code{"bb"}, \code{"ewb"}, \code{"fast_mdlp"}, \code{"ir"}, \code{"kmb"},
#'   \code{"ldb"}, \code{"lpdb"}, \code{"mblp"}, \code{"mdlp"}, \code{"mrblp"},
#'   \code{"oslp"}, \code{"ubsd"}
#'
#'   \strong{Categorical only:}
#'   \code{"gmb"}, \code{"ivb"}, \code{"mba"}, \code{"milp"}, \code{"sab"},
#'   \code{"sblp"}, \code{"swb"}
#'
#'   This parameter is tunable with \code{tune()}.
#' @param min_bins Integer specifying the minimum number of bins to create.
#'   Must be at least 2. Default is 2. This parameter is tunable with
#'   \code{tune()}.
#' @param max_bins Integer specifying the maximum number of bins to create.
#'   Must be greater than or equal to \code{min_bins}. Default is 7, as in
#'   \code{\link{obwoe}}. This parameter is tunable with \code{tune()}.
#' @param bin_cutoff Numeric value between 0 and 1 (exclusive) specifying the
#'   minimum proportion of the non-missing observations that each bin should
#'   contain. Engines aim for it in their own ways; \code{\link{obwoe}}
#'   reports bins below it and merges them when
#'   \code{control = list(enforce_constraints = TRUE)}. This serves as a
#'   regularization mechanism to prevent overfitting and ensure statistical
#'   stability of WoE estimates. Default is 0.05 (5\%). This parameter is
#'   tunable with \code{tune()}.
#' @param output Character string specifying the transformation output format:
#'   \describe{
#'     \item{\code{"woe"}}{Replaces the original variable with WoE values
#'       (default). This is the standard choice for logistic regression
#'       scorecards.
#'     }
#'     \item{\code{"bin"}}{Replaces the original variable with bin labels
#'       (character). Useful for tree-based models or exploratory analysis.
#'     }
#'     \item{\code{"both"}}{Keeps the original column and adds two new columns
#'       with suffixes \code{_woe} and \code{_bin}. Useful for model comparison
#'       or audit trails.
#'     }
#'   }
#' @param suffix_woe Character string suffix appended to create WoE column names
#'   when \code{output = "both"}. Default is \code{"_woe"}.
#' @param suffix_bin Character string suffix appended to create bin column names
#'   when \code{output = "both"}. Default is \code{"_bin"}.
#' @param na_woe Numeric value given during \code{bake()} to a missing value
#'   of a variable that had no missing values in training, and so has no
#'   missing-value bin. Default is 0, which represents neutral evidence
#'   (neither good nor bad). \code{bake()} warns when it uses it.
#' @param unseen_woe Numeric value given during \code{bake()} to a category
#'   in no fitted bin when the variable has no bin holding the pooled rare
#'   levels. Default is 0.
#' @param control A named list of additional control parameters passed to
#'   \code{\link{control.obwoe}}. These provide fine-grained control over
#'   algorithm behavior such as convergence thresholds and maximum pre-bins.
#'   Parameters specified directly in \code{step_obwoe()} (e.g.,
#'   \code{bin_cutoff}) take precedence over values in this list. A
#'   \code{special_values} list names selected numerical variables; naming
#'   another variable is an error at \code{prep()}.
#' @param monotonic_trend Character string passed to
#'   \code{\link{control.obwoe}(monotonic_trend = )}: \code{"engine"}
#'   (default), \code{"auto"}, \code{"ascending"}, \code{"descending"},
#'   \code{"none"}, \code{"peak"} or \code{"valley"}. A value set in
#'   \code{control} is used when this argument is \code{"engine"}; two
#'   different values other than \code{"engine"} are an error. \code{prep()}
#'   stops when the algorithm cannot honor the value for a selected
#'   variable. See the "Monotonic trend" section of \code{\link{obwoe}}.
#'   Not tunable.
#' @param algorithm_args Named list of arguments of the engine function,
#'   forwarded by \code{\link{obwoe}(algorithm_args = )}; see there for the
#'   rules. Not tunable.
#' @param binning_results Internal storage for fitted binning models after
#'   \code{prep()}. Do not set manually.
#' @param skip Logical. Should this step be skipped when \code{bake()} is
#'   called on new data? Default is \code{FALSE}. Setting to \code{TRUE} is
#'   rarely needed for WoE transformations but may be useful in specialized
#'   workflows.
#' @param id A unique character string to identify this step. If not provided,
#'   a random identifier is generated.
#'
#' @return An updated \code{recipe} object with the new step appended.
#'
#' @details
#' \subsection{Weight of Evidence Transformation}{
#'
#' Weight of Evidence (WoE) is a supervised encoding technique that transforms

#' categorical and continuous variables into a scale that measures the
#' predictive strength of each value or bin relative to the target variable.
#' For a bin \eqn{i}, the WoE is defined as:
#'
#' \deqn{WoE_i = \ln\left(\frac{\text{Distribution of Events}_i}{\text{Distribution of Non-Events}_i}\right)}
#'
#' Positive WoE values indicate the bin has a higher proportion of events
#' (e.g., defaults) than the overall population, while negative values indicate
#' lower risk.
#' }
#'
#' \subsection{Algorithm Selection Strategy}{
#'
#' The \code{algorithm} parameter provides access to 29 binning algorithms:
#'
#' \itemize{
#'   \item Use \code{algorithm = "auto"} (default) for automatic selection:
#'     \code{"jedi"} for binary targets, \code{"jedi_mwoe"} for multinomial.
#'   \item Use \code{algorithm = "mob"} (Monotonic Optimal Binning) when
#'     monotonic WoE trends are required for regulatory compliance (Basel/IFRS 9).
#'   \item Use \code{algorithm = "mdlp"} for entropy-based discretization of
#'     numerical variables (requires \code{all_numeric_predictors()}).
#'   \item Use \code{algorithm = "dp"} (Dynamic Programming) for exact optimal
#'     solutions when computational cost is acceptable.
#' }
#'
#' A variable whose binning fails, for example an incompatible algorithm
#' (\code{"mdlp"} on a factor) or a variable with only missing values, is
#' left untransformed; \code{prep()} names every such variable and the reason
#' in one warning, \code{"Binning failed for <k> feature(s): ..."} (condition
#' class \code{"obwoe_binning_failed"}). Variables whose bins miss the
#' binning constraints are named in one warning as well (see "Binning
#' constraints" in \code{\link{obwoe}}).
#' }
#'
#' \subsection{Handling New Data}{
#'
#' During \code{bake()}, observations are mapped to bins learned during
#' \code{prep()}:
#'
#' \itemize{
#'   \item \strong{Numerical variables}: Values are assigned to bins based on
#'     the learned cutpoints using interval notation. A value equal to the
#'     code of a special-value bin goes to that bin instead.
#'   \item \strong{Categorical variables}: Categories are matched to their
#'     corresponding bins. Levels pooled at \code{prep()} (see
#'     \code{min_level_count} in \code{\link{control.obwoe}}) and categories
#'     not seen during training go to the bin holding the pooled label
#'     \code{"(other)"}, or receive \code{unseen_woe} when there is none.
#'   \item \strong{Missing values}: \code{NA} (and the level \code{"NA"} of
#'     a categorical variable) goes to the missing-value bin, labeled
#'     \code{"NA"}, when the training data had missing values, and receives
#'     \code{na_woe} otherwise.
#' }
#' These are the rules of \code{\link{obwoe_apply}}. Steps prepped without
#' the \code{is_na_bin} column in their results give \code{na_woe} to missing
#' values and unseen categories.
#' }
#'
#' \subsection{Tuning with tune}{
#'
#' This step is fully compatible with the \code{tune} package. The following
#' parameters support \code{tune()}:
#'
#' \itemize{
#'   \item \code{algorithm}: See \code{\link{obwoe_algorithm}}.
#'   \item \code{min_bins}: See \code{\link{obwoe_min_bins}}.
#'   \item \code{max_bins}: See \code{\link{obwoe_max_bins}}.
#'   \item \code{bin_cutoff}: See \code{\link{obwoe_bin_cutoff}}.
#' }
#' }
#'
#' \subsection{Case Weights}{
#'
#' This step does not currently support case weights. All observations are
#' treated with equal weight during binning optimization.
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
#' Navas-Palencia, G. (2020). Optimal Binning: Mathematical Programming
#' Formulation and Solution Approach. \emph{Expert Systems with Applications},
#' 158, 113508. \doi{10.1016/j.eswa.2020.113508}
#'
#' @seealso
#' \code{\link{obwoe}} for the underlying binning engine,
#' \code{\link{control.obwoe}} for advanced control parameters,
#' \code{\link{obwoe_algorithm}}, \code{\link{obwoe_min_bins}},
#' \code{\link{obwoe_max_bins}}, \code{\link{obwoe_bin_cutoff}} for tuning
#' parameter definitions,
#' \code{\link[recipes]{recipe}}, \code{\link[recipes]{prep}},
#' \code{\link[recipes]{bake}} for the tidymodels recipe framework.
#'
#' @examples
#' \donttest{
#' library(recipes)
#'
#' # Simulated credit data
#' set.seed(123)
#' credit_data <- data.frame(
#'   age = rnorm(500, 45, 12),
#'   income = exp(rnorm(500, 10, 0.6)),
#'   employment = sample(c("Employed", "Self-Employed", "Unemployed"),
#'     500,
#'     replace = TRUE, prob = c(0.7, 0.2, 0.1)
#'   ),
#'   education = factor(c("HighSchool", "Bachelor", "Master", "PhD")[
#'     sample(1:4, 500, replace = TRUE, prob = c(0.3, 0.4, 0.2, 0.1))
#'   ]),
#'   default = factor(rbinom(500, 1, 0.15),
#'     levels = c(0, 1),
#'     labels = c("No", "Yes")
#'   )
#' )
#'
#' # Example 1: Basic usage with automatic algorithm selection
#' rec_basic <- recipe(default ~ ., data = credit_data) %>%
#'   step_obwoe(all_predictors(), outcome = "default")
#'
#' rec_prepped <- prep(rec_basic)
#' baked_data <- bake(rec_prepped, new_data = NULL)
#' head(baked_data)
#'
#' # View binning details
#' tidy(rec_prepped, number = 1)
#'
#' # Example 2: Numerical-only algorithm on numeric predictors
#' rec_mdlp <- recipe(default ~ age + income, data = credit_data) %>%
#'   step_obwoe(all_numeric_predictors(),
#'     outcome = "default",
#'     algorithm = "mdlp",
#'     min_bins = 3,
#'     max_bins = 6
#'   )
#'
#' # Example 3: Output both bins and WoE
#' rec_both <- recipe(default ~ age, data = credit_data) %>%
#'   step_obwoe(age,
#'     outcome = "default",
#'     output = "both"
#'   )
#'
#' baked_both <- bake(prep(rec_both), new_data = NULL)
#' names(baked_both)
#' # Contains: default, age, age_woe, age_bin
#'
#' # Example 4: Custom control parameters
#' rec_custom <- recipe(default ~ ., data = credit_data) %>%
#'   step_obwoe(all_predictors(),
#'     outcome = "default",
#'     algorithm = "mob",
#'     bin_cutoff = 0.03,
#'     control = list(
#'       max_n_prebins = 30,
#'       convergence_threshold = 1e-8
#'     )
#'   )
#'
#' # Example 5: Tuning specification (for use with tune package)
#' # rec_tune <- recipe(default ~ ., data = credit_data) %>%
#' #   step_obwoe(all_predictors(),
#' #              outcome = "default",
#' #              algorithm = tune(),
#' #              min_bins = tune(),
#' #              max_bins = tune())
#' }
#'
#' @export
#' @importFrom recipes add_step step rand_id recipes_eval_select
#' @importFrom recipes check_new_data sel2char bake prep tidy tunable required_pkgs
#' @importFrom rlang enquos abort warn is_quosure
#' @importFrom tibble tibble as_tibble
step_obwoe <- function(recipe,
                       ...,
                       role = "predictor",
                       trained = FALSE,
                       outcome = NULL,
                       event_level = c("second", "first"),
                       algorithm = "auto",
                       min_bins = 2L,
                       max_bins = 7L,
                       bin_cutoff = 0.05,
                       output = c("woe", "bin", "both"),
                       suffix_woe = "_woe",
                       suffix_bin = "_bin",
                       na_woe = 0,
                       unseen_woe = 0,
                       control = list(),
                       monotonic_trend = "engine",
                       algorithm_args = list(),
                       binning_results = NULL,
                       skip = FALSE,
                       id = recipes::rand_id("obwoe")) {
  output <- match.arg(output)
  event_level <- match.arg(event_level)


  # Validate outcome (required for supervised binning)
  if (is.null(outcome)) {
    rlang::abort(
      c(
        "The `outcome` argument is required for supervised binning.",
        i = "Specify the name of the binary/multinomial target variable."
      )
    )
  }

  if (!is.character(outcome) || length(outcome) != 1L) {
    rlang::abort("`outcome` must be a single character string.")
  }

  # Validate algorithm (allow tune() placeholder)
  if (!rlang::is_quosure(algorithm) && !inherits(algorithm, "call")) {
    if (!is.character(algorithm) || length(algorithm) != 1L) {
      rlang::abort("`algorithm` must be a single character string or tune().")
    }

    valid_algos <- .valid_algorithms()
    if (!algorithm %in% valid_algos) {
      rlang::abort(
        c(
          sprintf("`algorithm = '%s'` is not recognized.", algorithm),
          i = sprintf(
            "Valid options: %s",
            paste(valid_algos, collapse = ", ")
          )
        )
      )
    }
  }

  # Validate min_bins (allow tune() placeholder)
  if (!rlang::is_quosure(min_bins) && !inherits(min_bins, "call")) {
    if (!is.numeric(min_bins) || length(min_bins) != 1L) {
      rlang::abort("`min_bins` must be a single integer or tune().")
    }
    min_bins <- as.integer(min_bins)
    if (min_bins < 2L) {
      rlang::abort("`min_bins` must be at least 2.")
    }
  }

  # Validate max_bins (allow tune() placeholder)
  if (!rlang::is_quosure(max_bins) && !inherits(max_bins, "call")) {
    if (!is.numeric(max_bins) || length(max_bins) != 1L) {
      rlang::abort("`max_bins` must be a single integer or tune().")
    }
    max_bins <- as.integer(max_bins)

    # Cross-validate with min_bins only if both are concrete values
    if (!rlang::is_quosure(min_bins) && !inherits(min_bins, "call")) {
      if (max_bins < min_bins) {
        rlang::abort("`max_bins` must be greater than or equal to `min_bins`.")
      }
    }
  }

  # Validate bin_cutoff (allow tune() placeholder)
  if (!rlang::is_quosure(bin_cutoff) && !inherits(bin_cutoff, "call")) {
    if (!is.numeric(bin_cutoff) || length(bin_cutoff) != 1L) {
      rlang::abort("`bin_cutoff` must be a single numeric value or tune().")
    }
    if (bin_cutoff <= 0 || bin_cutoff >= 1) {
      rlang::abort("`bin_cutoff` must be between 0 and 1 (exclusive).")
    }
  }

  # Validate na_woe
  if (!is.numeric(na_woe) || length(na_woe) != 1L) {
    rlang::abort("`na_woe` must be a single numeric value.")
  }
  if (!is.numeric(unseen_woe) || length(unseen_woe) != 1L || is.na(unseen_woe)) {
    rlang::abort("`unseen_woe` must be a single numeric value.")
  }

  # Validate suffixes
  if (!is.character(suffix_woe) || length(suffix_woe) != 1L) {
    rlang::abort("`suffix_woe` must be a single character string.")
  }
  if (!is.character(suffix_bin) || length(suffix_bin) != 1L) {
    rlang::abort("`suffix_bin` must be a single character string.")
  }

  # Validate control
  if (!is.list(control)) {
    rlang::abort("`control` must be a named list.")
  }
  .ob_as_control(control)

  # Validate the trend against `control`, and the shape of algorithm_args;
  # the engine-specific checks run in prep(), once the algorithm is resolved.
  .ob_step_trend(control, monotonic_trend)
  algorithm_args <- .ob_check_engine_options(
    algorithm_args,
    if (is.character(algorithm)) algorithm else ""
  )

  recipes::add_step(
    recipe,
    step_obwoe_new(
      terms = rlang::enquos(...),
      role = role,
      trained = trained,
      outcome = outcome,
      algorithm = algorithm,
      min_bins = min_bins,
      max_bins = max_bins,
      bin_cutoff = bin_cutoff,
      output = output,
      suffix_woe = suffix_woe,
      suffix_bin = suffix_bin,
      na_woe = na_woe,
      control = control,
      binning_results = binning_results,
      skip = skip,
      id = id,
      event_level = event_level,
      monotonic_trend = monotonic_trend,
      algorithm_args = algorithm_args,
      unseen_woe = unseen_woe
    )
  )
}


# Trend used by a step: its own argument, or the one in `control` when the
# argument is "engine". Two different explicit values are an error.
.ob_step_trend <- function(control, monotonic_trend) {
  if (is.null(monotonic_trend)) monotonic_trend <- "engine"
  trends <- .ob_monotonic_trends()
  if (!is.character(monotonic_trend) || length(monotonic_trend) != 1L ||
    is.na(monotonic_trend) || !monotonic_trend %in% trends) {
    rlang::abort(sprintf(
      "`monotonic_trend` must be one of: %s.",
      paste(sprintf("\"%s\"", trends), collapse = ", ")
    ))
  }
  from_control <- control$monotonic_trend
  if (identical(monotonic_trend, "engine")) {
    return(if (is.null(from_control)) "engine" else from_control)
  }
  if (!is.null(from_control) && !identical(from_control, "engine") &&
    !identical(from_control, monotonic_trend)) {
    rlang::abort(sprintf(
      paste(
        "`monotonic_trend = '%s'` conflicts with",
        "`control = list(monotonic_trend = '%s')`. Set it once."
      ),
      monotonic_trend, from_control
    ))
  }
  monotonic_trend
}


#' @title Internal Constructor for step_obwoe
#'
#' @description
#' Creates a new step_obwoe object. This is an internal function and should
#' not be called directly by users.
#'
#' @inheritParams step_obwoe
#' @param terms A list of quosures specifying the variables to transform.
#' @param event_label Label of the event resolved at \code{prep()}, or
#'   \code{NULL} before it.
#'
#' @return A step_obwoe object.
#'
#' @keywords internal
step_obwoe_new <- function(terms,
                           role,
                           trained,
                           outcome,
                           algorithm,
                           min_bins,
                           max_bins,
                           bin_cutoff,
                           output,
                           suffix_woe,
                           suffix_bin,
                           na_woe,
                           control,
                           binning_results,
                           skip,
                           id,
                           event_level = "second",
                           event_label = NULL,
                           monotonic_trend = "engine",
                           algorithm_args = list(),
                           unseen_woe = 0) {
  recipes::step(
    subclass = "obwoe",
    terms = terms,
    role = role,
    trained = trained,
    outcome = outcome,
    algorithm = algorithm,
    min_bins = min_bins,
    max_bins = max_bins,
    bin_cutoff = bin_cutoff,
    output = output,
    suffix_woe = suffix_woe,
    suffix_bin = suffix_bin,
    na_woe = na_woe,
    control = control,
    binning_results = binning_results,
    skip = skip,
    id = id,
    event_level = event_level,
    event_label = event_label,
    monotonic_trend = monotonic_trend,
    algorithm_args = algorithm_args,
    unseen_woe = unseen_woe
  )
}


#' @title Prepare the Optimal Binning Step
#'
#' @description
#' Fits the optimal binning models on training data. This method is called
#' by \code{\link[recipes]{prep}} and should not be invoked directly.
#'
#' @param x A step_obwoe object.
#' @param training A tibble or data frame containing the training data.
#' @param info A tibble with column metadata from the recipe.
#' @param ... Additional arguments (currently unused).
#'
#' @return A trained step_obwoe object with \code{binning_results} populated.
#'
#' @export
#' @method prep step_obwoe
#' @importFrom utils modifyList
prep.step_obwoe <- function(x, training, info = NULL, ...) {
  col_names <- recipes::recipes_eval_select(x$terms, training, info)

  # Validate outcome exists in training data
  if (!x$outcome %in% names(training)) {
    rlang::abort(
      sprintf("Outcome column '%s' not found in training data.", x$outcome)
    )
  }

  # Remove outcome from selected columns if accidentally captured

  col_names <- setdiff(col_names, x$outcome)

  # Resolve the outcome once; steps created without an event_level field use
  # the second level.
  event_level <- if (is.null(x$event_level)) "second" else x$event_level
  tgt <- .ob_resolve_target(training[[x$outcome]],
    name = x$outcome, event_level = event_level
  )

  # Steps created without these fields use the defaults.
  step_trend <- if (is.null(x$monotonic_trend)) "engine" else x$monotonic_trend
  step_args <- if (is.null(x$algorithm_args)) list() else x$algorithm_args
  step_unseen <- if (is.null(x$unseen_woe)) 0 else x$unseen_woe

  # Return early if no columns selected
  if (length(col_names) == 0L) {
    return(
      step_obwoe_new(
        terms = x$terms,
        role = x$role,
        trained = TRUE,
        outcome = x$outcome,
        algorithm = x$algorithm,
        min_bins = x$min_bins,
        max_bins = x$max_bins,
        bin_cutoff = x$bin_cutoff,
        output = x$output,
        suffix_woe = x$suffix_woe,
        suffix_bin = x$suffix_bin,
        na_woe = x$na_woe,
        control = x$control,
        binning_results = list(),
        skip = x$skip,
        id = x$id,
        event_level = event_level,
        event_label = tgt$event_level,
        monotonic_trend = step_trend,
        algorithm_args = step_args,
        unseen_woe = step_unseen
      )
    )
  }

  # bake() writes one WoE column per variable, which a multinomial outcome
  # (one WoE per class) does not have.
  if (identical(tgt$type, "multinomial")) {
    rlang::abort(c(
      sprintf(
        "step_obwoe() supports binary outcomes; '%s' has %d classes.",
        x$outcome, length(tgt$levels)
      ),
      i = paste(
        "Fit obwoe() for per-class WoE, and use obwoe_sql(class_index = )",
        "to score one class against the rest."
      )
    ))
  }

  # Resolve "auto" from the target type of the resolved outcome
  resolved_algorithm <- x$algorithm
  if (identical(resolved_algorithm, "auto")) {
    resolved_algorithm <- "jedi"
  }
  if (identical(resolved_algorithm, "jedi_mwoe") && identical(tgt$type, "binary")) {
    rlang::abort(.ob_mwoe_binary_message())
  }

  # Build control object with proper precedence
  # Explicit step parameters override control list values
  ctrl_base <- as.list(x$control)
  ctrl_override <- list(
    bin_cutoff = x$bin_cutoff,
    monotonic_trend = .ob_step_trend(ctrl_base, step_trend)
  )
  ctrl_merged <- modifyList(ctrl_base, ctrl_override)
  final_control <- do.call(control.obwoe, ctrl_merged)

  # Engine arguments and trend are configuration errors, not per-variable
  # failures: check them once, for the feature types selected.
  sel_types <- vapply(col_names, function(col) {
    v <- training[[col]]
    if (is.numeric(v) && !is.factor(v)) "numerical" else "categorical"
  }, character(1), USE.NAMES = FALSE)
  step_args <- .ob_check_engine_options(
    step_args, resolved_algorithm, sel_types, final_control$monotonic_trend
  )
  # Special codes per selected variable; each variable is binned with its own.
  step_specials <- .ob_feature_specials(
    .ob_control_value(final_control, "special_values"), col_names, sel_types
  )

  # Identify algorithm constraints for type checking
  num_only <- .numerical_only_algorithms()
  cat_only <- .categorical_only_algorithms()

  # Process each feature
  binning_results <- list()

  # Per-feature warnings of obwoe(), gathered for one warning each.
  many_levels <- integer(0)
  single_bin <- stats::setNames(character(0), character(0))
  failed <- character(0)
  unmet <- character(0)
  trend_unmet <- character(0)
  collect_sample_warnings <- function(expr) {
    withCallingHandlers(expr,
      obwoe_few_events = function(w) invokeRestart("muffleWarning"),
      obwoe_many_levels = function(w) {
        many_levels <<- c(many_levels, w$levels)
        invokeRestart("muffleWarning")
      },
      obwoe_single_bin = function(w) {
        single_bin <<- c(single_bin, w$features)
        invokeRestart("muffleWarning")
      },
      obwoe_binning_failed = function(w) {
        failed <<- c(failed, w$failures)
        invokeRestart("muffleWarning")
      },
      obwoe_constraints_not_met = function(w) {
        unmet <<- c(unmet, w$features)
        invokeRestart("muffleWarning")
      },
      obwoe_trend_not_met = function(w) {
        trend_unmet <<- c(trend_unmet, w$features)
        invokeRestart("muffleWarning")
      }
    )
  }

  for (col in col_names) {
    feat_vec <- training[[col]]

    # Determine feature type
    is_numeric_feat <- is.numeric(feat_vec) && !is.factor(feat_vec)

    # Check algorithm-feature compatibility; the variable is skipped.
    if (!is_numeric_feat && resolved_algorithm %in% num_only) {
      failed[col] <- sprintf(
        "Algorithm '%s' does not support categorical features",
        resolved_algorithm
      )
      next
    }

    if (is_numeric_feat && resolved_algorithm %in% cat_only) {
      failed[col] <- sprintf(
        "Algorithm '%s' does not support numerical features",
        resolved_algorithm
      )
      next
    }

    feat_control <- final_control
    feat_control["special_values"] <- list(
      if (length(step_specials[[col]]) > 0L) step_specials[[col]]
    )

    # Call obwoe for this feature
    res <- tryCatch(
      {
        # The event is reported by tidy(), not by a message per feature; the
        # sample-size, cardinality and single-bin warnings once per prep().
        collect_sample_warnings(.ob_quiet_event(obwoe(
          data = training[, c(col, x$outcome), drop = FALSE],
          target = x$outcome,
          feature = col,
          algorithm = resolved_algorithm,
          min_bins = x$min_bins,
          max_bins = x$max_bins,
          control = feat_control,
          event_level = event_level,
          algorithm_args = step_args
        )))
      },
      error = function(e) {
        failed[col] <<- conditionMessage(e)
        return(NULL)
      }
    )

    # Variables that failed are skipped and named in one warning below.
    if (is.null(res) || any(res$summary$error, na.rm = TRUE)) {
      next
    }

    # Extract and store only essential information for bake()
    feat_res <- res$results[[col]]

    stored_result <- list(
      type = feat_res$type,
      bin = feat_res$bin,
      woe = feat_res$woe,
      iv = if (!is.null(feat_res$iv)) feat_res$iv else rep(NA_real_, length(feat_res$bin)),
      cutpoints = feat_res$cutpoints,
      total_iv = res$summary$total_iv[1L],
      converged = if (!is.null(feat_res$converged)) feat_res$converged else NA,
      is_na_bin = feat_res$is_na_bin,
      is_special_bin = feat_res$is_special_bin,
      special_value = feat_res$special_value,
      pooled_levels = feat_res$pooled_levels,
      other_label = feat_res$other_label,
      bin_separator = final_control$bin_separator
    )

    # Pre-compute category mapping for categorical features (efficiency)
    if (feat_res$type == "categorical") {
      # Split merged categories. The binning engines join the original
      # category strings with the separator and add no padding, so the split
      # pieces are the categories byte for byte. They must NOT be trimmed:
      # a category carrying leading or trailing whitespace would otherwise
      # become unmatchable and silently fall back to 'na_woe'.
      #
      # The separator is the one this step fitted with, so that labels
      # joined with a custom bin_separator split into their categories.
      parts <- .ob_split_categories(feat_res$bin, final_control$bin_separator)
      n_parts <- lengths(parts)
      stored_result$cat_map_keys <- as.character(unlist(parts, use.names = FALSE))
      stored_result$cat_map_bins <- as.character(rep.int(feat_res$bin, n_parts))
      stored_result$cat_map_woes <- as.numeric(rep.int(feat_res$woe, n_parts))
    }

    binning_results[[col]] <- stored_result
  }

  if (length(col_names) > 0L) {
    .ob_failure_warning(failed)
    .ob_constraint_warnings(unmet, trend_unmet, final_control$monotonic_trend)
    .ob_sample_warnings(
      tgt$y, tgt$type, x$max_bins, many_levels, single_bin,
      final_control$min_level_count
    )
  }

  step_obwoe_new(
    terms = x$terms,
    role = x$role,
    trained = TRUE,
    outcome = x$outcome,
    algorithm = resolved_algorithm,
    min_bins = x$min_bins,
    max_bins = x$max_bins,
    bin_cutoff = x$bin_cutoff,
    output = x$output,
    suffix_woe = x$suffix_woe,
    suffix_bin = x$suffix_bin,
    na_woe = x$na_woe,
    control = x$control,
    binning_results = binning_results,
    skip = x$skip,
    id = x$id,
    event_level = event_level,
    event_label = tgt$event_level,
    monotonic_trend = step_trend,
    algorithm_args = step_args,
    unseen_woe = step_unseen
  )
}


#' @title Apply the Optimal Binning Transformation
#'
#' @description
#' Applies the learned binning and WoE transformation to new data. This method
#' is called by \code{\link[recipes]{bake}} and should not be invoked directly.
#'
#' @param object A trained step_obwoe object.
#' @param new_data A tibble or data frame to transform.
#' @param ... Additional arguments (currently unused).
#'
#' @return A tibble with transformed columns according to the \code{output}
#'   parameter.
#'
#' @export
#' @method bake step_obwoe
#' @importFrom tibble as_tibble
bake.step_obwoe <- function(object, new_data, ...) {
  features <- names(object$binning_results)
  recipes::check_new_data(features, object, new_data)

  # Early return if no features were successfully binned
  if (length(features) == 0L) {
    return(tibble::as_tibble(new_data))
  }

  # Track columns to insert for output = "both"
  # We process all features first, then handle column ordering
  new_cols_data <- list()
  unseen_woe <- if (is.null(object$unseen_woe)) 0 else object$unseen_woe
  # Rows scored at na_woe because their variable has no missing-value bin.
  na_fallback <- integer(0)

  for (col in features) {
    res <- object$binning_results[[col]]
    vals <- new_data[[col]]
    n <- length(vals)

    # Initialize output vectors
    vec_woe <- rep(object$na_woe, n)
    vec_bin <- rep(NA_character_, n)

    # Results that flag their missing-value bin share obwoe_apply()'s mapping.
    sep <- if (is.null(res$bin_separator)) "%;%" else res$bin_separator
    mapped <- if (.ob_special_bins(res, sep)$flagged) {
      if (res$type == "numerical" && is.factor(vals)) {
        warning(sprintf(
          paste(
            "'%s' was numerical when this step was prepped, but arrived in",
            "new_data as a factor; its levels are converted via",
            "as.character() before being parsed as numbers. Check the",
            "column type upstream if this is unexpected."
          ),
          col
        ), call. = FALSE)
      }
      .ob_map_flagged(res, vals, sep, object$na_woe, unseen_woe)
    }

    if (!is.null(mapped)) {
      vec_bin <- mapped$bin
      vec_woe <- mapped$woe
      na_fallback[col] <- mapped$n_na_fallback
    } else if (res$type == "numerical") {
      if (is.factor(vals)) {
        warning(sprintf(
          paste(
            "'%s' was numerical when this step was prepped, but arrived in",
            "new_data as a factor; its levels are converted via",
            "as.character() before being parsed as numbers. Check the",
            "column type upstream if this is unexpected."
          ),
          col
        ), call. = FALSE)
      }
      # Numerical transformation using cutpoints
      if (is.null(res$cutpoints) || length(res$cutpoints) == 0L) {
        # Single bin case
        vec_bin <- rep(res$bin[1L], n)
        vec_woe <- rep(res$woe[1L], n)
        # Handle NAs
        na_mask <- is.na(vals)
        vec_woe[na_mask] <- object$na_woe
        vec_bin[na_mask] <- NA_character_
      } else {
        # Multiple bins
        # CRAN fix: Validate cutpoints to ensure uniqueness
        cp <- sort(unique(res$cutpoints))

        if (length(cp) == 0L) {
          # All cutpoints were duplicates - fallback to single bin
          vec_bin <- rep(res$bin[1L], n)
          vec_woe <- rep(res$woe[1L], n)
          na_mask <- is.na(vals)
          vec_woe[na_mask] <- object$na_woe
          vec_bin[na_mask] <- NA_character_
        } else {
          breaks <- c(-Inf, cp, Inf)
          # [A-03] If a numerical column arrives as a factor (e.g. a data
          # source that stores everything as factors, or a prior recipe
          # step that accidentally converted it), as.numeric(vals) silently
          # returns the integer level *codes*, not the values the levels
          # represent -- every bin assignment downstream is then wrong
          # without any error or warning.
          vals_num <- if (is.factor(vals)) as.numeric(as.character(vals)) else as.numeric(vals)

          idx <- cut(
            vals_num,
            breaks = breaks,
            labels = FALSE,
            include.lowest = TRUE,
            right = TRUE
          )

          valid <- !is.na(idx)
          vec_bin[valid] <- res$bin[idx[valid]]
          vec_woe[valid] <- res$woe[idx[valid]]
          # NAs already have na_woe from initialization
        }
      }
    } else {
      # Categorical transformation using pre-computed mapping
      vals_char <- enc2utf8(as.character(vals))

      # Vectorized lookup using match
      idx <- match(vals_char, res$cat_map_keys)
      valid <- !is.na(idx)

      vec_bin[valid] <- res$cat_map_bins[idx[valid]]
      vec_woe[valid] <- res$cat_map_woes[idx[valid]]
      # NAs and unseen categories already have na_woe from initialization
    }
    # Results without is_na_bin score every missing value at na_woe.
    if (is.null(mapped)) na_fallback[col] <- sum(is.na(vals))

    # Apply transformation based on output mode
    if (object$output == "woe") {
      new_data[[col]] <- vec_woe
    } else if (object$output == "bin") {
      new_data[[col]] <- vec_bin
    } else {
      # output == "both": store new columns for later insertion
      new_cols_data[[col]] <- list(
        woe = vec_woe,
        bin = vec_bin
      )
    }
  }

  .ob_warn_na_fallback(na_fallback, object$na_woe)

  # Handle output = "both" with proper column ordering
  if (object$output == "both" && length(new_cols_data) > 0L) {
    # Process in reverse order of column position to maintain correct indices
    col_positions <- match(names(new_cols_data), names(new_data))
    process_order <- order(col_positions, decreasing = TRUE)

    for (idx in process_order) {
      col <- names(new_cols_data)[idx]
      col_idx <- which(names(new_data) == col)

      woe_name <- paste0(col, object$suffix_woe)
      bin_name <- paste0(col, object$suffix_bin)

      n_cols <- ncol(new_data)

      if (col_idx < n_cols) {
        # Insert after the original column
        before_cols <- names(new_data)[seq_len(col_idx)]
        after_cols <- names(new_data)[(col_idx + 1L):n_cols]

        new_data[[woe_name]] <- new_cols_data[[col]]$woe
        new_data[[bin_name]] <- new_cols_data[[col]]$bin

        new_order <- c(before_cols, woe_name, bin_name, after_cols)
        new_data <- new_data[, new_order, drop = FALSE]
      } else {
        # Column is last, just append
        new_data[[woe_name]] <- new_cols_data[[col]]$woe
        new_data[[bin_name]] <- new_cols_data[[col]]$bin
      }
    }
  }

  tibble::as_tibble(new_data)
}


#' @title Print Method for step_obwoe
#'
#' @description
#' Prints a concise summary of the step_obwoe object.
#'
#' @param x A step_obwoe object.
#' @param width Maximum width for printing term names.
#' @param ... Additional arguments (currently unused).
#'
#' @return Invisibly returns \code{x}.
#'
#' @export
#' @method print step_obwoe
print.step_obwoe <- function(x, width = max(20L, options()$width - 30L), ...) {
  title <- "Optimal Binning WoE"

  if (x$trained) {
    n_features <- length(x$binning_results)

    if (n_features > 0L) {
      # Calculate total IV across all features. A feature whose IV was never
      # reported contributes NA, not 0: collapsing "not measured" into zero
      # would print "total IV=0.0000" and assert that the features have no
      # predictive power.
      per_feature_iv <- vapply(
        x$binning_results,
        function(r) {
          if (length(r$total_iv) == 1L) {
            as.numeric(r$total_iv)
          } else if (length(r$iv) > 0L) {
            sum(r$iv)
          } else {
            NA_real_
          }
        },
        numeric(1L)
      )

      if (any(is.finite(per_feature_iv))) {
        # The total is over the features with a defined IV; the others are
        # counted.
        n_undef <- sum(is.na(per_feature_iv))
        cat(
          sprintf(
            "%s [trained, %d feature%s, total IV=%.4f%s, algorithm='%s']\n",
            title,
            n_features,
            if (n_features == 1L) "" else "s",
            sum(per_feature_iv, na.rm = TRUE),
            if (n_undef > 0L) sprintf(" (%d undefined)", n_undef) else "",
            x$algorithm
          )
        )
      } else {
        cat(
          sprintf(
            "%s [trained, %d feature%s, total IV=NA (not reported), algorithm='%s']\n",
            title,
            n_features,
            if (n_features == 1L) "" else "s",
            x$algorithm
          )
        )
      }
    } else {
      cat(sprintf("%s [trained, 0 features]\n", title))
    }
  } else {
    terms_text <- recipes::sel2char(x$terms)
    terms_combined <- paste(terms_text, collapse = ", ")

    # Truncate if too long
    if (nchar(terms_combined) > width) {
      terms_combined <- paste0(substr(terms_combined, 1L, width - 3L), "...")
    }

    # x$algorithm can be an unevaluated language object (e.g. tune::tune())
    # before the step is prepped. sprintf("%s", .) on such an object errors
    # out instead of formatting it, so print(rec) would break for any
    # recipe using step_obwoe(algorithm = tune()). rlang::as_label()
    # renders both plain strings and language objects into a single
    # display string.
    cat(sprintf("%s (%s) [algorithm='%s']\n", title, terms_combined, rlang::as_label(x$algorithm)))
  }

  invisible(x)
}


#' @title Tidy Method for step_obwoe
#'
#' @description
#' Returns a tibble with information about the binning transformation. For
#' trained steps, returns one row per bin per feature, including bin labels,
#' WoE values, and IV contributions. For untrained steps, returns a placeholder
#' tibble.
#'
#' @param x A step_obwoe object.
#' @param ... Additional arguments (currently unused).
#'
#' @return A tibble with columns:
#' \describe{
#'   \item{terms}{Character. Feature name.}
#'   \item{bin}{Character. Bin label or interval.}
#'   \item{woe}{Numeric. Weight of Evidence value for the bin.}
#'   \item{iv}{Numeric. Information Value contribution of the bin, as fitted
#'     by \code{\link{obwoe}}; its sum over a feature's bins is the feature's
#'     total IV. For a multinomial outcome \code{woe} and \code{iv} are
#'     matrix columns with one column per class.}
#'   \item{is_na_bin}{Logical. \code{TRUE} for the missing-value bin.}
#'   \item{is_special_bin}{Logical. \code{TRUE} for a special-value bin (see
#'     \code{special_values} in \code{\link{control.obwoe}}).}
#'   \item{event_level}{Character. Label of the outcome value treated as the
#'     event (\code{"1"} for a numeric 0/1 outcome); \code{NA} for a
#'     multinomial outcome, for an untrained step and for steps prepped
#'     without this record.}
#'   \item{id}{Character. Step identifier.}
#' }
#'
#' @export
#' @method tidy step_obwoe
#' @importFrom tibble tibble as_tibble
tidy.step_obwoe <- function(x, ...) {
  # Steps prepped without an event record report NA.
  event <- if (length(x$event_label) == 1L) {
    as.character(x$event_label)
  } else {
    NA_character_
  }
  if (x$trained) {
    if (length(x$binning_results) == 0L) {
      # No features processed successfully
      return(
        tibble::tibble(
          terms = character(0L),
          bin = character(0L),
          woe = numeric(0L),
          iv = numeric(0L),
          is_na_bin = logical(0L),
          is_special_bin = logical(0L),
          event_level = character(0L),
          id = character(0L)
        )
      )
    }

    # Build tibble with one row per bin
    result_list <- lapply(names(x$binning_results), function(feat) {
      res <- x$binning_results[[feat]]

      n_bins <- length(res$bin)
      # Fitted values as stored; without is_na_bin, a trailing numerical
      # "NA" bin or a categorical "NA" bin is the missing-value bin.
      rb <- .ob_reported_bins(res)

      tibble::tibble(
        terms = rep(feat, n_bins),
        bin = res$bin,
        woe = res$woe,
        # bins x classes matrix for a multinomial outcome, like woe
        iv = if (is.matrix(res$iv) && nrow(res$iv) == n_bins) res$iv else rb$iv,
        is_na_bin = rb$is_na_bin,
        is_special_bin = rb$is_special_bin,
        event_level = rep(event, n_bins),
        id = rep(x$id, n_bins)
      )
    })

    out <- do.call(rbind, result_list)
    tibble::as_tibble(out)
  } else {
    # Untrained: return placeholder
    tibble::tibble(
      terms = recipes::sel2char(x$terms),
      bin = NA_character_,
      woe = NA_real_,
      iv = NA_real_,
      is_na_bin = NA,
      is_special_bin = NA,
      event_level = NA_character_,
      id = x$id
    )
  }
}


#' @title Tunable Parameters for step_obwoe
#'
#' @description
#' Returns information about which parameters of step_obwoe can be tuned
#' using the \code{tune} package.
#'
#' @param x A step_obwoe object.
#' @param ... Additional arguments (currently unused).
#'
#' @return A tibble describing tunable parameters.
#'
#' @export
#' @method tunable step_obwoe
#' @importFrom tibble tibble
tunable.step_obwoe <- function(x, ...) {
  tibble::tibble(
    name = c("algorithm", "min_bins", "max_bins", "bin_cutoff"),
    call_info = list(
      list(pkg = "OptimalBinningWoE", fun = "obwoe_algorithm"),
      list(pkg = "OptimalBinningWoE", fun = "obwoe_min_bins"),
      list(pkg = "OptimalBinningWoE", fun = "obwoe_max_bins"),
      list(pkg = "OptimalBinningWoE", fun = "obwoe_bin_cutoff")
    ),
    source = "recipe",
    component = "step_obwoe",
    component_id = x$id
  )
}


#' @title Required Packages for step_obwoe
#'
#' @description
#' Lists the packages required to execute the step_obwoe transformation.
#'
#' @param x A step_obwoe object.
#' @param ... Additional arguments (currently unused).
#'
#' @return A character vector of package names.
#'
#' @export
#' @method required_pkgs step_obwoe
required_pkgs.step_obwoe <- function(x, ...) {
  c("OptimalBinningWoE", "recipes")
}


# ============================================================================ #
# Dials Parameters for Hyperparameter Tuning
# ============================================================================ #

#' @title Binning Algorithm Parameter
#'
#' @description
#' A qualitative tuning parameter for selecting the optimal binning algorithm
#' in \code{\link{step_obwoe}}.
#'
#' @param values A character vector of algorithm names to include in the
#'   parameter space. If \code{NULL} (default), the set is chosen by
#'   \code{outcome_type}.
#' @param outcome_type Outcome the step is tuned for, used only when
#'   \code{values} is \code{NULL}: \code{"binary"} (default) gives
#'   \code{"auto"} and every algorithm id except \code{"jedi_mwoe"}, which
#'   requires three or more classes, and \code{"oslp"} (see Details);
#'   \code{"multinomial"} gives \code{"auto"}
#'   and the ids that support a multinomial target (\code{"jedi_mwoe"}).
#'   \code{\link{step_obwoe}} supports binary outcomes only, so the
#'   multinomial set is for tuning \code{\link{obwoe}} fits outside a
#'   recipe, for example in a resampling loop written by the user.
#'
#' @return A \code{dials} qualitative parameter object.
#'
#' @details
#' The algorithms are organized into three groups:
#'
#' \strong{Universal} (support both numerical and categorical features):
#' \code{"auto"}, \code{"jedi"}, \code{"jedi_mwoe"}, \code{"cm"}, \code{"dp"},
#' \code{"dmiv"}, \code{"fetb"}, \code{"mob"}, \code{"orbe"}, \code{"sketch"},
#'   \code{"udt"}
#'
#' \strong{Numerical only}:
#' \code{"bb"}, \code{"ewb"}, \code{"fast_mdlp"}, \code{"ir"}, \code{"kmb"},
#' \code{"ldb"}, \code{"lpdb"}, \code{"mblp"}, \code{"mdlp"}, \code{"mrblp"},
#' \code{"oslp"}, \code{"ubsd"}
#'
#' \strong{Categorical only}:
#' \code{"gmb"}, \code{"ivb"}, \code{"mba"}, \code{"milp"}, \code{"sab"},
#' \code{"sblp"}, \code{"swb"}
#'
#' The default binary set leaves out \code{"oslp"}: it is a greedy merging
#' heuristic close to \code{"mrblp"} whose pre-binning at quantiles of the
#' distinct values can give bins of very unequal size (see
#' \code{\link{ob_numerical_oslp}}). It stays valid when passed in
#' \code{values}.
#'
#' When tuning with mixed feature types, consider restricting \code{values}
#' to universal algorithms only.
#'
#' @seealso \code{\link{step_obwoe}}, \code{\link{obwoe}}
#'
#' @examples
#' # Default set for a binary outcome
#' obwoe_algorithm()
#'
#' # Multinomial outcome
#' obwoe_algorithm(outcome_type = "multinomial")
#'
#' # Restrict to universal algorithms for mixed data
#' obwoe_algorithm(values = c("jedi", "mob", "dp", "cm"))
#'
#' # Numerical-only algorithms
#' obwoe_algorithm(values = c("mdlp", "fast_mdlp", "ewb", "ir"))
#'
#' @export
#' @importFrom dials new_qual_param
obwoe_algorithm <- function(values = NULL,
                            outcome_type = c("binary", "multinomial")) {
  outcome_type <- match.arg(outcome_type)
  if (is.null(values)) {
    reg <- .get_algorithm_registry()
    multi <- names(reg)[vapply(reg, function(r) isTRUE(r$multinomial), logical(1))]
    values <- if (outcome_type == "binary") {
      # oslp is close to mrblp with a less stable pre-binning; opt-in only
      setdiff(.valid_algorithms(), c(multi, "oslp"))
    } else {
      c("auto", intersect(.valid_algorithms(), multi))
    }
  }

  dials::new_qual_param(
    type = "character",
    values = values,
    label = c(obwoe_algorithm = "Binning Algorithm")
  )
}


#' @title Minimum Bins Parameter
#'
#' @description
#' A quantitative tuning parameter for the minimum number of bins in
#' \code{\link{step_obwoe}}.
#'
#' @param range A two-element integer vector specifying the minimum and maximum
#'   values for the parameter. Default is \code{c(2L, 5L)}.
#' @param trans A transformation object from the \code{scales} package, or
#'   \code{NULL} for no transformation. Default is \code{NULL}.
#'
#' @return A \code{dials} quantitative parameter object.
#'
#' @details
#' The minimum number of bins constrains the algorithm to create at least
#' this many bins. Setting \code{min_bins = 2} allows maximum flexibility,
#' while higher values ensure more granular discretization.
#'
#' For credit scoring applications, \code{min_bins} is typically set between
#' 2 and 4 to avoid forcing artificial splits on weakly predictive variables.
#'
#' @seealso \code{\link{step_obwoe}}, \code{\link{obwoe_max_bins}}
#'
#' @examples
#' obwoe_min_bins()
#' obwoe_min_bins(range = c(3L, 7L))
#'
#' @export
#' @importFrom dials new_quant_param
obwoe_min_bins <- function(range = c(2L, 5L), trans = NULL) {
  dials::new_quant_param(
    type = "integer",
    range = range,
    inclusive = c(TRUE, TRUE),
    trans = trans,
    label = c(obwoe_min_bins = "Minimum Bins")
  )
}


#' @title Maximum Bins Parameter
#'
#' @description
#' A quantitative tuning parameter for the maximum number of bins in
#' \code{\link{step_obwoe}}.
#'
#' @param range A two-element integer vector specifying the minimum and maximum
#'   values for the parameter. Default is \code{c(5L, 20L)}.
#' @param trans A transformation object from the \code{scales} package, or
#'   \code{NULL} for no transformation. Default is \code{NULL}.
#'
#' @return A \code{dials} quantitative parameter object.
#'
#' @details
#' The maximum number of bins limits algorithm complexity and helps prevent
#' overfitting. Higher values allow more granular discretization but may
#' capture noise rather than signal.
#'
#' For credit scoring applications, \code{max_bins} is typically set between
#' 5 and 10 to balance predictive power with interpretability. Values above
#' 15 are rarely necessary and may indicate overfitting.
#'
#' @seealso \code{\link{step_obwoe}}, \code{\link{obwoe_min_bins}}
#'
#' @examples
#' obwoe_max_bins()
#' obwoe_max_bins(range = c(4L, 12L))
#'
#' @export
#' @importFrom dials new_quant_param
obwoe_max_bins <- function(range = c(5L, 20L), trans = NULL) {
  dials::new_quant_param(
    type = "integer",
    range = range,
    inclusive = c(TRUE, TRUE),
    trans = trans,
    label = c(obwoe_max_bins = "Maximum Bins")
  )
}


#' @title Bin Cutoff Parameter
#'
#' @description
#' A quantitative tuning parameter for the minimum bin support (proportion
#' of observations per bin) in \code{\link{step_obwoe}}.
#'
#' @param range A two-element numeric vector specifying the minimum and maximum
#'   values for the parameter. Default is \code{c(0.01, 0.10)}.
#' @param trans A transformation object from the \code{scales} package, or
#'   \code{NULL} for no transformation. Default is \code{NULL}.
#'
#' @return A \code{dials} quantitative parameter object.
#'
#' @details
#' The bin cutoff specifies the minimum proportion of observations that each
#' bin should contain. Engines aim for it in their own ways;
#' \code{\link{obwoe}} reports bins below it and merges them when
#' \code{enforce_constraints = TRUE}. This serves as a regularization
#' mechanism:
#'
#' \itemize{
#'   \item Lower values (e.g., 0.01) allow smaller bins, capturing subtle
#'     patterns but risking unstable WoE estimates.
#'   \item Higher values (e.g., 0.10) enforce larger bins, producing more
#'     stable estimates but potentially missing important patterns.
#' }
#'
#' For credit scoring, values between 0.02 and 0.05 are typical. Regulatory
#' guidelines often require minimum bin sizes for model stability.
#'
#' @seealso \code{\link{step_obwoe}}, \code{\link{control.obwoe}}
#'
#' @examples
#' obwoe_bin_cutoff()
#' obwoe_bin_cutoff(range = c(0.02, 0.08))
#'
#' @export
#' @importFrom dials new_quant_param
obwoe_bin_cutoff <- function(range = c(0.01, 0.10), trans = NULL) {
  dials::new_quant_param(
    type = "double",
    range = range,
    inclusive = c(TRUE, TRUE),
    trans = trans,
    label = c(obwoe_bin_cutoff = "Bin Support Cutoff")
  )
}
