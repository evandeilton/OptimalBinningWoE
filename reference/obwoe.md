# Unified Optimal Binning and Weight of Evidence Transformation

Master interface for optimal discretization and Weight of Evidence (WoE)
computation across numerical and categorical predictors. This function
serves as the primary entry point for the **OptimalBinningWoE** package,
providing automatic feature type detection, a default algorithm chosen
from the target type (`"auto"`), and unified output structures for
seamless integration into credit scoring and predictive modeling
workflows.

## Usage

``` r
obwoe(
  data,
  target,
  feature = NULL,
  min_bins = 2,
  max_bins = 7,
  algorithm = "auto",
  control = control.obwoe(),
  event_level = c("second", "first"),
  algorithm_args = list()
)
```

## Arguments

- data:

  A `data.frame` containing the predictor variables (features) and the
  response variable (target). All features to be binned must be present
  in this data frame. The data frame should not contain list-columns.

- target:

  Character string specifying the column name of the response variable.
  Accepted codings:

  - numeric `0`/`1`: binary, `1` is the event (`event_level` has no
    effect);

  - numeric `0, 1, ..., K-1` with \\K \ge 3\\: multinomial;

  - factor, character or logical with two distinct values: binary, the
    event chosen by `event_level`. Factor levels keep their order
    (unused levels are dropped), character values are ordered as
    `sort(unique(target))` (the order
    [`factor()`](https://rdrr.io/r/base/factor.html) uses, which follows
    the collation of the current locale), and logical values are ordered
    `FALSE`, `TRUE`;

  - factor or character with three or more distinct values: multinomial,
    coded `0, ..., K-1` in level order.

  Any other numeric coding (for example `1`/`2`, `0`/`2` or non-integer
  values) is an error, and so are missing values in the target. For a
  factor or character target, `obwoe()` reports the event level in a
  message, which
  [`suppressMessages()`](https://rdrr.io/r/base/message.html) silences.

- feature:

  Optional character vector specifying which columns to process. If
  `NULL` (default), all columns except `target` are processed. A feature
  whose binning fails (for example one with only missing values, or one
  the algorithm does not support) is kept with `error = TRUE`, and one
  warning per call names every such feature and the reason:
  `"Binning failed for <k> feature(s): <feature> (<reason>), ..."`
  (condition class `"obwoe_binning_failed"`; the reason for a feature
  with only missing values is `"all values missing"`).

- min_bins:

  Integer specifying the minimum number of bins. Must satisfy \\2 \le\\
  `min_bins` \\\le\\ `max_bins`. Algorithms may produce fewer bins if
  the data has insufficient unique values. Default is 2.

  Read as a floor, but it frequently behaves as the binding constraint
  rather than a safety net. Several algorithms stop merging as soon as
  their own criterion is satisfied, which can be well before `max_bins`,
  so `min_bins` ends up setting the partition. On the German Credit
  `amount` variable with `max_bins = 5`, the default binning returns two
  bins and an IV of 0.0016; requesting `min_bins = 4` returns an IV of
  0.0824 on the same data and the same algorithm. Raising it is a
  legitimate way to ask for a finer partition, and worth trying when a
  continuous predictor collapses to two bins under a larger `max_bins`.

- max_bins:

  Integer specifying the maximum number of bins. Controls the
  granularity of discretization. Higher values capture more detail but
  risk overfitting. Typical values range from 5 to 10 for credit scoring
  applications. Default is 7.

- algorithm:

  Character string specifying the binning algorithm. Use `"auto"`
  (default) for automatic selection based on target type: `"jedi"` for
  binary targets, `"jedi_mwoe"` for multinomial. This is a fixed rule,
  not a search: no algorithm is compared or chosen by IV. `"jedi_mwoe"`
  with a binary target is an error. See Details for the complete
  algorithm taxonomy.

- control:

  A list of control parameters created by
  [`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md),
  or a plain named list of its arguments (validated by
  [`control.obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md)).
  Sets the bin cutoff, pre-binning, convergence limits and the requested
  monotonic trend (see "Monotonic trend and engine arguments" in
  Details).

- event_level:

  Which of the two ordered values of a factor, character or logical
  binary target is the event (coded 1): `"second"` (default) or
  `"first"`. Ignored for numeric `0`/`1` and multinomial targets. The
  tidymodels package yardstick treats the first level as the event by
  default; use `event_level = "first"` to match it.

- algorithm_args:

  Named list of further arguments of the engine function
  (`ob_numerical_<algorithm>()` or `ob_categorical_<algorithm>()`), for
  example `list(divergence_method = "kl")` with `algorithm = "dmiv"`.
  Names are checked once per call against the formal arguments of the
  engine functions of `algorithm`: a name that neither function has is
  an error, and a name that only the function of the other feature type
  has is dropped for this type. Arguments that `obwoe()` sets itself
  (`feature`, `target`, `min_bins`, `max_bins`, `bin_cutoff`,
  `max_n_prebins`, `convergence_threshold`, `max_iterations`,
  `bin_separator`) are rejected with a pointer to the argument that sets
  them. When `control$monotonic_trend` is not `"engine"`, setting the
  engine's shape argument here as well is an error. Default
  [`list()`](https://rdrr.io/r/base/list.html).

## Value

An S3 object of class `"obwoe"` containing:

- `results`:

  Named list where each element contains the binning result for a single
  feature, including:

  `id`

  :   Bin index, `1, ..., J`

  `bin`

  :   Character vector of bin labels: intervals `"(-Inf;7]"`,
      `"(7;10]"`, ..., `"(39;+Inf]"` for a numerical feature, the
      categories of the bin joined by `bin_separator` for a categorical
      one, `"special:<value>"` for a special-value bin, and `"NA"` for
      the missing-value bin

  `woe`

  :   Numeric vector of Weight of Evidence per bin (see "Weight of
      evidence and information value" in Details); a bins x classes
      matrix for a multinomial target

  `iv`

  :   Information Value contribution per bin, shaped as `woe`

  `total_iv`

  :   Sum of `iv` (over bins and classes)

  `count`

  :   Integer vector of observation counts per bin

  `count_pos`

  :   Integer vector of positive (event) counts per bin (binary target)

  `count_neg`

  :   Integer vector of negative (non-event) counts per bin (binary
      target)

  `event_rate`

  :   `count_pos / count` (binary target)

  `class_counts`, `class_rates`

  :   Bins x classes matrices of counts and within-bin class shares
      (multinomial target)

  `woe_engine`, `iv_engine`

  :   WoE and IV per bin as the engine computed them, `NA` in the
      special-value and missing-value bins. For categorical `dmiv`,
      `woe_engine` is the engine's log odds (`bin_method = "woe1"`; see
      "Weight of evidence and information value" in Details)

  `total_iv_engine`

  :   The engine's total IV: its own `total_iv` when it reports one,
      otherwise the sum of `iv_engine`

  `cutpoints`

  :   Numeric vector of bin boundaries (numerical only); the
      special-value and missing-value bins have no cut point

  `is_na_bin`

  :   Logical vector, `TRUE` only for the missing-value bin (see
      "Missing and special values" in Details)

  `is_special_bin`

  :   Logical vector, `TRUE` only for the special-value bins

  `special_value`

  :   Numeric vector, the special code of each special-value bin and
      `NA` for the other bins

  `pooled_levels`

  :   Character vector of the levels pooled into `other_label`
      (categorical only; empty when none)

  `other_label`

  :   Label of the pooled level, usually `"(other)"`, or `NA` when no
      level was pooled (categorical only)

  `below_cutoff`

  :   Logical vector, `TRUE` for the bins holding less than `bin_cutoff`
      of the rows (always `FALSE` for the special-value and
      missing-value bins; see "Binning constraints" in Details)

  `n_post_merges`

  :   Number of bins merged after the search by
      `control.obwoe(enforce_constraints = TRUE)`; `0` otherwise

  `converged`

  :   Logical indicating algorithm convergence

  `iterations`

  :   Integer count of optimization iterations

  Other per-bin fields of an engine (for example `woe_se`, `woe_lower`
  and `woe_upper` of `orbe`, or `divergence` of `dmiv`) are kept as the
  engine returned them, with `NA` for the special-value and
  missing-value bins.

- `summary`:

  Data frame with one row per feature containing: `feature` (name),
  `type` (numerical/categorical), `algorithm` (used), `n_bins` (count,
  the special-value and missing-value bins included), `total_iv` (sum of
  `iv`), `converged`, `iterations`, `error` (logical flag), `n_obs`
  (rows), `n_na` (missing values), `na_pct` (share of missing values,
  `n_na / n_obs`), `n_special` (rows holding a special value),
  `total_iv_engine`, and the constraint diagnostics `min_bin_count`,
  `min_bin_pct` (the smallest bin other than the special-value and
  missing-value bins, as a share of the rows that are neither missing
  nor special), `n_bins_below_cutoff`, `n_empty_cells`, `monotonic`,
  `n_monotonic_violations`, `n_equal_adjacent`, `n_post_merges` and
  `constraints_met` (see "Binning constraints" in Details; `NA` for a
  feature whose binning failed)

- `target`:

  Name of the target column

- `target_type`:

  Detected type: `"binary"` or `"multinomial"`

- `event_level`:

  Label of the event of a binary target (the factor, character or
  logical value coded 1, or `"1"` for a numeric 0/1 target); `NA` for a
  multinomial target

- `target_levels`:

  Class labels in code order (`0, 1, ...`)

- `n_features`:

  Number of features processed

- `algorithm_args`:

  The validated `algorithm_args`

- `call`:

  The matched function call for reproducibility

## Details

### Theoretical Foundation

Weight of Evidence (WoE) transformation is a staple of credit scoring
methodology, originating from information theory and the concept of
evidential support (Good, 1950; Kullback, 1959). For a bin \\i\\, the
WoE is defined as:

\$\$WoE_i = \ln\left(\frac{p_i}{n_i}\right) =
\ln\left(\frac{N\_{i,1}/N_1}{N\_{i,0}/N_0}\right)\$\$

where:

- \\N\_{i,1}\\ = number of events (target=1) in bin \\i\\

- \\N\_{i,0}\\ = number of non-events (target=0) in bin \\i\\

- \\N_1\\, \\N_0\\ = total events and non-events, respectively

- \\p_i = N\_{i,1}/N_1\\ = proportion of events in bin \\i\\

- \\n_i = N\_{i,0}/N_0\\ = proportion of non-events in bin \\i\\

The Information Value (IV) quantifies the total predictive power of a
binning:

\$\$IV = \sum\_{i=1}^{k} (p_i - n_i) \times WoE_i = \sum\_{i=1}^{k}
(p_i - n_i) \times \ln\left(\frac{p_i}{n_i}\right)\$\$

where \\k\\ is the number of bins. IV is the symmetrized
Kullback-Leibler divergence (Jeffreys divergence) between the event and
non-event distributions. The values `obwoe()` reports add a smoothing
constant to these shares; see the next section.

### Weight of evidence and information value

Every algorithm searches the partition with its own criterion, but the
reported WoE and IV follow one convention, computed after the search
from the final bins and the data. With \\b_j\\ events and \\g_j\\
non-events in bin \\j = 1, \dots, J\\ (\\J\\ counts the special-value
bins and the missing-value bin when there are any), \\B = \sum_j b_j\\,
\\G = \sum_j g_j\\ and the smoothing constant \\a\\ =
`control.obwoe(woe_smoothing = 0.5)`:

\$\$p_j = \frac{b_j + a}{B + aJ}, \qquad q_j = \frac{g_j + a}{G +
aJ},\$\$ \$\$WoE_j = \ln(p_j / q_j), \qquad IV_j = (p_j - q_j)\\ WoE_j,
\qquad \mathrm{total\\iv} = \sum_j IV_j.\$\$

A positive WoE marks a bin whose event rate is above the overall rate.
The event is the target value 1, or the level chosen by `event_level`.
Counts are recounted from the data, with numerical bins taken as the
intervals \\(c\_{j-1}, c_j\]\\ of the cut points, as
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md)
and
[`obwoe_sql`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md)
apply them. With `woe_smoothing = 0` the shares are unsmoothed; a bin
without events or without non-events then has `NA` WoE and IV,
`total_iv` is `NA`, and a warning names the feature.

The values each engine computes for itself, under its own smoothing, are
kept in `woe_engine`, `iv_engine` and `total_iv_engine` (for `orbe`,
`woe_engine` is the posterior-mean WoE that goes with `woe_lower` and
`woe_upper`). `obwoe()` runs numerical `dmiv` with `bin_method = "woe"`
and categorical `dmiv` with `bin_method = "woe1"`: the categorical
engine orders its bins by its own WoE before merging, so `bin_method`
can change its groups, and `"woe1"` keeps the engine's partition. Its
`woe_engine` is then a log odds; the reported `woe` follows the
convention above in every case. `algorithm_args = list(bin_method = )`
overrides the choice.

For a multinomial target (`jedi_mwoe`), class \\k\\ is taken as the
event and all other classes as non-events, which gives bins x classes
matrices `woe` and `iv`; `total_iv` is the sum over bins and classes.
`jedi_mwoe` requires a target with three or more classes.

### Algorithm Taxonomy

The package provides 29 algorithm identifiers (22 numerical and 17
categorical implementations). Several engines are named after methods
they do not run; the Mechanism column states what the code does, in the
vocabulary of the `mechanism_numerical` and `mechanism_categorical`
columns of
[`obwoe_algorithms`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_algorithms.md),
and "exact" marks the searches that find the best contiguous partition
of the ordered pre-bins under the engine's own objective. The algorithm
reference vignette
([`vignette("algorithms", package = "OptimalBinningWoE")`](https://evandeilton.github.io/OptimalBinningWoE/articles/algorithms.md))
describes each engine.

**Universal Algorithms** (both numerical and categorical):

|  |  |  |
|----|----|----|
| **ID** | **Name** | **Mechanism** |
| `jedi` | JEDI (no entropy is computed) | Greedy merging under an IV criterion |
| `jedi_mwoe` | JEDI for K \> 2 classes | Greedy merging under a one-vs-rest IV criterion summed over classes |
| `cm` | ChiMerge | Statistical merging (chi-square) |
| `dp` | Dynamic Programming | Exact dynamic programming over levels ordered by event rate (categorical); greedy merging under a WoE criterion, no DP table (numerical) |
| `dmiv` | Metric Divergence Measures | Divergence-driven merging (nine measures) |
| `fetb` | Fisher's Exact Test | Statistical merging (Fisher p-value) |
| `mob` | Monotonic Optimal Binning | Greedy merging under an IV (numerical) or WoE (categorical) criterion |
| `orbe` | Order-Restricted Bayesian Evidence | Exact Bayesian score maximization (leave-one-out predictive score or Beta-Binomial evidence); selects the number of bins; shape constraint inside the search (numerical) |
| `sketch` | Sketching | Exact dynamic programming over quantile-sketch candidate cuts (numerical); Count-Min heavy hitters, then greedy IV merging (categorical) |
| `udt` | UDT (no tree) | Recursive entropy partitioning into candidate cuts, then greedy merging (numerical); Jensen-Shannon divergence-driven merging (categorical) |

**Numerical-Only Algorithms**:

|  |  |
|----|----|
| **ID** | **Mechanism** |
| `bb` | Greedy minimum-IV merging (named Branch and Bound; no search tree) |
| `ewb` | Distribution-based initialization: equal-width start, then greedy IV merging |
| `fast_mdlp` | Recursive entropy partitioning (Fayyad-Irani MDLP) |
| `ir` | Isotonic regression (PAVA) on pre-bin event rates |
| `kmb` | Distribution-based initialization: evenly spaced centroids, i.e. equal width (named K-Means; no k-means iteration) |
| `ldb` | Density-based: cuts at local minima of a kernel density |
| `lpdb` | Density-based: cuts at extrema and inflection points of a kernel density (no polynomial is fitted) |
| `mblp` | Greedy merging under an IV criterion with monotonicity (named LP; no linear program is solved) |
| `mdlp` | Bottom-up merging by an MDL cost |
| `mrblp` | Greedy merging under an IV criterion with monotonicity (no likelihood-ratio pre-binning) |
| `oslp` | Greedy merging under an IV criterion (named LP; no linear program is solved) |
| `ubsd` | Distribution-based initialization: mean and standard-deviation edges, then greedy IV merging |

**Categorical-Only Algorithms**:

|  |  |
|----|----|
| **ID** | **Mechanism** |
| `gmb` | Greedy merging under an IV criterion |
| `ivb` | Exact dynamic programming over levels ordered by event rate |
| `mba` | Greedy merging under an IV criterion |
| `milp` | Greedy merging under an IV criterion (named MILP; no integer program is solved) |
| `sab` | Exact dynamic programming over levels ordered by shrunk event rate (named simulated annealing; no annealing is run) |
| `sblp` | Exact dynamic programming over levels ordered by event rate, with its own smoothing |
| `swb` | Divergence-driven merging (Jensen-Shannon; no sliding window) |

### Automatic Type Detection

Feature types are detected as follows:

- **Numerical**: `numeric` or `integer` vectors not of class `factor`

- **Categorical**: `character`, `factor`, or `logical` vectors

When `algorithm = "auto"`, the function selects:

- `"jedi"` for binary targets (recommended for most use cases)

- `"jedi_mwoe"` for multinomial targets (K \> 2 classes)

### Missing and special values

Missing values never reach the binning engine. `NA` and `NaN`, and for
categorical features also the level `"NA"` (with a warning naming the
feature), are set aside, and the engine bins the other rows. When a
feature has missing values, they always form one more bin of their own,
whatever its size, labeled `"NA"`, placed last and flagged by
`is_na_bin`. It is never merged with another bin or pooled with rare
levels, its WoE and IV are estimated from its rows with the smoothing of
`control.obwoe(woe_smoothing = )` and the event and non-event totals of
all rows, and `cutpoints` hold only the interval boundaries. A WoE
estimated from few rows is unstable: a missing-value bin of two rows
that are both events gets a large WoE set by those two rows and the
smoothing.
[`obwoe_apply`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md),
[`obwoe_sql`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md),
[`step_obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md)
and
[`obwoe_scorecard`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_scorecard.md)
score missing values with that bin. The SQL of
[`obwoe_sql()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md)
reads `NULL` as missing; a `NaN` stored in a database column is not
`NULL` (except where the database stores it as `NULL`, as SQLite does),
so convert it to `NULL` before scoring. A feature without missing values
at fit time has no such bin; missing values met at scoring time then get
`na_woe`, with a warning.

Special values are codes of a numerical feature that carry a meaning of
their own (for example `-1` for "not applicable"), declared with
`control.obwoe(special_values = )`: one numeric vector for every
numerical feature, or a named list by feature. Rows whose value equals a
declared code (exact equality of doubles) are set aside like missing
values, so the engine and its cut points see only the other rows. Each
code present in the data gets one bin, labeled `"special:<value>"` (the
code with the fewest significant digits, 15 to 17, that read back as the
identical double), flagged by `is_special_bin` and holding the code in
`special_value`. The special-value bins follow the interval bins in
increasing order of their codes and come before the missing-value bin;
they are never merged, take part in \\J\\, \\B\\ and \\G\\ of the WoE
and IV, and are left out of the size and monotonicity checks. At scoring
time a value equal to the code of a special-value bin goes to that bin
before any interval is tried, in
[`obwoe_apply()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_apply.md),
[`step_obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/step_obwoe.md),
[`obwoe_scorecard()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_scorecard.md)
and
[`obwoe_sql()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_sql.md)
(`WHEN col = <value>` branches after the `IS NULL` branch). A declared
code absent from the training data gets no bin, and at scoring time it
falls in its interval like any other value. Special values do not apply
to categorical features.

### Rare levels and sample size

Levels of a categorical feature with fewer than
`control.obwoe(min_level_count = )` non-missing rows (default 20) are
pooled into one level, `"(other)"`, before the engine runs, and take
part in the search as one level. The result lists them in
`pooled_levels`; at scoring time they, and levels never seen, go to the
bin that holds `"(other)"`. When fewer than two distinct levels remain,
the feature is reported with one bin (plus the missing-value bin) and a
warning. `obwoe()` also warns when the events or non-events are fewer
than `5 * max_bins`, and when a categorical feature has more than
`max(50, n / 20)` levels.

### Binning constraints

After fitting, each feature is checked against the requested bin range,
`bin_cutoff` and `monotonic_trend`. Sizes are shares of the rows the
engine binned (neither missing nor special); the special-value and
missing-value bins are left out of every check below except
`n_empty_cells`. Event rates \\b_j / n_j\\ are compared as exact
fractions, and bins without rows are skipped in the rate checks. The
summary reports:

- `min_bin_count`, `min_bin_pct`: rows of the smallest bin, and their
  share of the rows the engine binned;

- `n_bins_below_cutoff`: bins holding less than `bin_cutoff` of the rows
  (flagged per bin in `below_cutoff`);

- `n_empty_cells`: bins, the special-value and missing-value bins
  included, without events or without non-events (for a multinomial
  target, bins where some class has no rows);

- `monotonic`: `TRUE` when the event rate is weakly monotone across the
  bins in cut order (numerical features with a binary target; `NA`
  otherwise);

- `n_monotonic_violations`: adjacent steps against the overall
  direction, which is the direction from the first to the last bin
  (ascending when their rates are equal); `0` exactly when `monotonic`
  is `TRUE`;

- `n_equal_adjacent`: adjacent bins with the same event rate, in cut
  order for a numerical feature and in order of event rate for a
  categorical one (there, the number of bins minus the number of
  distinct rates); `NA` for a multinomial target;

- `n_post_merges`: bins merged by
  `control.obwoe(enforce_constraints = TRUE)`;

- `constraints_met`: `TRUE` when the number of bins lies in
  `[min_bins, max_bins]`, no bin is below `bin_cutoff`, and, for a
  numerical feature with a binary target and a requested
  `monotonic_trend` other than `"engine"` and `"none"`, the event rate
  follows it: non-decreasing for `"ascending"`, non-increasing for
  `"descending"`, either for `"auto"`, no rise after a fall for `"peak"`
  and no fall after a rise for `"valley"` (a monotone profile is both a
  peak and a valley). A feature with a single bin does not meet the
  constraints.

One warning per call (condition class `"obwoe_constraints_not_met"`)
names the features with `constraints_met = FALSE`, and a second one
(class `"obwoe_trend_not_met"`) names those whose event rate does not
follow the requested `monotonic_trend`. Engines treat `bin_cutoff` in
their own ways, and some return bins below it. With
`control.obwoe(enforce_constraints = TRUE)` such bins are merged after
the search (see
[`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md));
by default the engine's partition is kept.

### Monotonic trend and engine arguments

`control.obwoe(monotonic_trend = )` requests a shape of the WoE across
bins and is translated into each engine's own argument, as below.
`"engine"` (default) passes nothing, so the engine's default applies. A
dash means the engine cannot honor the value: `obwoe()` then stops with
an error listing the engines that can, before any feature is binned. No
request is replaced by a different one; for example `ir` with
`auto_monotonicity = FALSE` fits an increasing trend, so it honors
`"ascending"` but not `"none"`. Engines absent from the table (among
them the default `jedi`, every categorical engine except `dp`, and
`jedi_mwoe`) honor only `"engine"`. In the table, "num" and "cat" mark
the numerical and categorical engines.

|  |  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|----|
| **Engine** | **Argument (default)** | `"auto"` | `"ascending"` | `"descending"` | `"none"` | `"peak"` | `"valley"` |
| `bb` (num) | `is_monotonic` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `dmiv` (num) | `is_monotonic` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `dp` (cat) | `monotonic_trend` (`"auto"`) | `"auto"` | `"ascending"` | `"descending"` | `"none"` | \- | \- |
| `dp` (num) | `monotonic_trend` (`"auto"`) | `"auto"` | `"ascending"` | `"descending"` | `"none"` | \- | \- |
| `ewb` (num) | `is_monotonic` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `fast_mdlp` (num) | `force_monotonicity` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `ir` (num) | `auto_monotonicity` (`TRUE`) | `TRUE` | `FALSE` | \- | \- | \- | \- |
| `kmb` (num) | `enforce_monotonic` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `ldb` (num) | `enforce_monotonic` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `lpdb` (num) | `enforce_monotonic` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `mblp` (num) | `force_monotonic_direction` (`0`) | `0` | `1` | `-1` | \- | \- | \- |
| `orbe` (num) | `monotonic_trend` (`"auto"`) | `"auto"` | `"ascending"` | `"descending"` | `"none"` | `"peak"` | `"valley"` |
| `sketch` (num) | `monotonic` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `udt` (num) | `monotonicity_direction` (`"none"`) | `"auto"` | `"increasing"` | `"decreasing"` | `"none"` | \- | \- |

Any other argument of an engine function goes through `algorithm_args`,
for example
`obwoe(data, "y", algorithm = "orbe", algorithm_args = list(criterion = "evidence"))`.

### IV Interpretation Guidelines

The package grades IV with the usual rule-of-thumb bands. The cut-offs
0.02, 0.10 and 0.30 are usually credited to Siddiqi (2006); the top band
is a common extension that Navas-Palencia (2020, Table 3) labels
"over-prediction". The bands are conventions, not statistical tests. IV
is computed in sample: it grows with the number of bins and, for
categorical features, with the number of levels, so it overstates the
predictive value of fine partitions and high-cardinality features. Check
them on held-out data.

|              |                                              |
|--------------|----------------------------------------------|
| **IV Range** | **Predictive Power**                         |
| \< 0.02      | Unpredictive                                 |
| 0.02 - 0.10  | Weak                                         |
| 0.10 - 0.30  | Medium                                       |
| 0.30 - 0.50  | Strong                                       |
| \>= 0.50     | Suspicious (look for leakage or overfitting) |

### Computational Considerations

Time complexity varies by algorithm:

- **JEDI, ChiMerge, MOB**: \\O(n \log n + k^2 m)\\ where \\n\\ =
  observations, \\k\\ = bins, \\m\\ = iterations

- **Dynamic programming over ordered levels**, with \\L\\ = pre-bins
  left after pre-binning and \\k\\ bins: `ivb` solves one program for
  every \\k \le\\ `max_bins` in \\O(K L^2)\\ in total (\\K\\ =
  `max_bins`); `sblp` and `sab` cost \\O(k L^2)\\ and categorical `dp`
  \\O(k L^3)\\ for each \\k\\ in `[min_bins, max_bins]`

- **Numerical sketch**: \\O(k C^3)\\ for each \\k\\, over \\C \le 36\\
  candidate cut points, plus \\O(n \log C)\\ to assign the rows to the
  intervals between candidates

- **Equal Width**: \\O(n)\\ (fastest, but unsupervised start)

- **MILP, numerical DP**: greedy merging; no integer program is solved
  and no DP table is built

For large datasets (\\n \> 10^6\\), consider:

1.  Using `algorithm = "sketch"`, which for numerical features searches
    a fixed grid of quantile-sketch candidates, so the search cost does
    not grow with \\n\\ (the data still have to fit in memory)

2.  Reducing `max_n_prebins` via
    [`control.obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md)

3.  Sampling the data before binning

## References

Good, I. J. (1950). Probability and the Weighing of Evidence. *Griffin,
London*.

Kullback, S. (1959). Information Theory and Statistics. *Wiley, New
York*.

Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
Intelligent Credit Scoring. *John Wiley & Sons*.
[doi:10.1002/9781119201731](https://doi.org/10.1002/9781119201731)

Thomas, L. C., Edelman, D. B., & Crook, J. N. (2002). Credit Scoring and
Its Applications. *SIAM Monographs on Mathematical Modeling and
Computation*.
[doi:10.1137/1.9780898718317](https://doi.org/10.1137/1.9780898718317)

Navas-Palencia, G. (2020). Optimal Binning: Mathematical Programming
Formulation. *arXiv preprint arXiv:2001.08025*.
[doi:10.48550/arXiv.2001.08025](https://doi.org/10.48550/arXiv.2001.08025)

Zeng, G. (2014). A Necessary Condition for a Good Binning Algorithm in
Credit Scoring. *Applied Mathematical Sciences*, 8(65), 3229-3242.

## See also

[`control.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md)
for control parameters and the monotonic trend,
[`obwoe_algorithms`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_algorithms.md)
to list all available algorithms with capabilities,
[`print.obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/print.obwoe.md)
for display methods,
[`ob_apply_woe_num`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_apply_woe_num.md)
and
[`ob_apply_woe_cat`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_apply_woe_cat.md)
to apply WoE transformations to new data.

For individual algorithms with full parameter control:
[`ob_numerical_jedi`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_jedi.md),
[`ob_categorical_jedi`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_jedi.md),
[`ob_numerical_mdlp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mdlp.md),
[`ob_categorical_ivb`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_ivb.md).

## Examples

``` r
# \donttest{
# =============================================================================
# Example 1: Basic Usage with Mixed Feature Types
# =============================================================================
set.seed(42)
n <- 2000

# Simulate credit scoring data
df <- data.frame(
  # Numerical features
  age = pmax(18, pmin(80, rnorm(n, 45, 15))),
  income = exp(rnorm(n, 10, 0.8)),
  debt_ratio = rbeta(n, 2, 5),
  credit_history_months = rpois(n, 60),

  # Categorical features
  education = sample(c("High School", "Bachelor", "Master", "PhD"),
    n,
    replace = TRUE, prob = c(0.35, 0.40, 0.20, 0.05)
  ),
  employment = sample(c("Employed", "Self-Employed", "Unemployed", "Retired"),
    n,
    replace = TRUE, prob = c(0.60, 0.20, 0.10, 0.10)
  ),

  # Binary target (default probability varies by features)
  target = rbinom(n, 1, 0.15)
)

# Process all features with automatic algorithm selection
result <- obwoe(df, target = "target")
print(result)
#> Optimal Binning Weight of Evidence
#> ===================================
#> 
#> Target: target ( binary )
#> Event: 1
#> Features processed: 6 
#> 
#> Results:  6  successful
#> 
#> Top features by IV:
#>   employment: IV = 0.0260 (4 bins, jedi)
#>   credit_history_months: IV = 0.0184 (4 bins, jedi)
#>   income: IV = 0.0089 (4 bins, jedi)
#>   debt_ratio: IV = 0.0083 (4 bins, jedi)
#>   education: IV = 0.0051 (4 bins, jedi)
#>   ... and 1 more

# View detailed summary
print(result$summary)
#>                 feature        type algorithm n_bins    total_iv converged
#> 1                   age   numerical      jedi      3 0.002419865      TRUE
#> 2                income   numerical      jedi      4 0.008873185      TRUE
#> 3            debt_ratio   numerical      jedi      4 0.008295600      TRUE
#> 4 credit_history_months   numerical      jedi      4 0.018382398      TRUE
#> 5             education categorical      jedi      4 0.005116611      TRUE
#> 6            employment categorical      jedi      4 0.025964426      TRUE
#>   iterations error n_obs n_na na_pct n_special total_iv_engine min_bin_count
#> 1          2 FALSE  2000    0      0         0     0.002240807           306
#> 2          2 FALSE  2000    0      0         0     0.009202297           100
#> 3          2 FALSE  2000    0      0         0     0.009121470           100
#> 4          2 FALSE  2000    0      0         0     0.019333587           214
#> 5          0 FALSE  2000    0      0         0     0.004793127           103
#> 6          0 FALSE  2000    0      0         0     0.026934398           185
#>   min_bin_pct n_bins_below_cutoff n_empty_cells monotonic
#> 1      0.1530                   0             0      TRUE
#> 2      0.0500                   0             0      TRUE
#> 3      0.0500                   0             0      TRUE
#> 4      0.1070                   0             0      TRUE
#> 5      0.0515                   0             0        NA
#> 6      0.0925                   0             0        NA
#>   n_monotonic_violations n_equal_adjacent n_post_merges constraints_met
#> 1                      0                0             0            TRUE
#> 2                      0                0             0            TRUE
#> 3                      0                0             0            TRUE
#> 4                      0                0             0            TRUE
#> 5                     NA                0             0            TRUE
#> 6                     NA                0             0            TRUE

# Access results for a specific feature
age_bins <- result$results$age
print(data.frame(
  bin = age_bins$bin,
  woe = round(age_bins$woe, 3),
  iv = round(age_bins$iv, 4),
  count = age_bins$count
))
#>                                  bin    woe    iv count
#> 1             (-Inf;40.127922993223] -0.022 2e-04   741
#> 2 (40.127922993223;59.8565377908643] -0.021 2e-04   953
#> 3            (59.8565377908643;+Inf]  0.113 2e-03   306

# =============================================================================
# Example 2: Using a Specific Algorithm
# =============================================================================

# Use MDLP for numerical features (entropy-based)
result_mdlp <- obwoe(df,
  target = "target",
  feature = c("age", "income"),
  algorithm = "mdlp",
  min_bins = 3,
  max_bins = 6
)

cat("\nMDLP Results:\n")
#> 
#> MDLP Results:
print(result_mdlp$summary)
#>   feature      type algorithm n_bins    total_iv converged iterations error
#> 1     age numerical      mdlp      3 0.010698216      TRUE          8 FALSE
#> 2  income numerical      mdlp      3 0.008449322      TRUE          7 FALSE
#>   n_obs n_na na_pct n_special total_iv_engine min_bin_count min_bin_pct
#> 1  2000    0      0         0     0.010698216           100        0.05
#> 2  2000    0      0         0     0.008449322           400        0.20
#>   n_bins_below_cutoff n_empty_cells monotonic n_monotonic_violations
#> 1                   0             0     FALSE                      1
#> 2                   0             0      TRUE                      0
#>   n_equal_adjacent n_post_merges constraints_met
#> 1                0             0            TRUE
#> 2                0             0            TRUE

# =============================================================================
# Example 3: Custom Control Parameters
# =============================================================================

# Fine-tune algorithm behavior
ctrl <- control.obwoe(
  bin_cutoff = 0.02, # Minimum 2% per bin
  max_n_prebins = 30, # Allow more initial bins
  convergence_threshold = 1e-8
)

result_custom <- obwoe(df,
  target = "target",
  feature = "debt_ratio",
  algorithm = "jedi",
  control = ctrl
)

cat("\nCustom JEDI Result:\n")
#> 
#> Custom JEDI Result:
print(result_custom$results$debt_ratio$bin)
#> [1] "(-Inf;0.0851803746813483]"             
#> [2] "(0.0851803746813483;0.119174049746063]"
#> [3] "(0.119174049746063;0.345076107506241]" 
#> [4] "(0.345076107506241;+Inf]"              

# =============================================================================
# Example 4: Comparing Multiple Algorithms
# =============================================================================

algorithms <- c("jedi", "mdlp", "ewb", "mob")
iv_comparison <- sapply(algorithms, function(algo) {
  tryCatch(
    {
      res <- obwoe(df, target = "target", feature = "income", algorithm = algo)
      res$summary$total_iv
    },
    error = function(e) NA_real_
  )
})

cat("\nAlgorithm Comparison (IV for 'income'):\n")
#> 
#> Algorithm Comparison (IV for 'income'):
print(sort(iv_comparison, decreasing = TRUE))
#>         jedi          mob          ewb         mdlp 
#> 0.0088731845 0.0079960821 0.0036604566 0.0003402702 

# =============================================================================
# Example 5: Feature Selection Based on IV
# =============================================================================

# Process all features and select those with IV > 0.02
result_all <- obwoe(df, target = "target")

strong_features <- result_all$summary[
  result_all$summary$total_iv >= 0.02 & !result_all$summary$error,
  c("feature", "total_iv", "n_bins")
]
strong_features <- strong_features[order(-strong_features$total_iv), ]

cat("\nFeatures with IV >= 0.02 (predictive):\n")
#> 
#> Features with IV >= 0.02 (predictive):
print(strong_features)
#>      feature   total_iv n_bins
#> 6 employment 0.02596443      4

# =============================================================================
# Example 6: Handling Algorithm Compatibility
# =============================================================================

# MDLP only works for numerical - will fail for categorical
result_mixed <- obwoe(df,
  target = "target",
  algorithm = "mdlp"
)
#> Warning: Binning failed for 2 feature(s): education (Algorithm 'mdlp' does not support categorical features), employment (Algorithm 'mdlp' does not support categorical features).

# Check for errors
cat("\nCompatibility check:\n")
#> 
#> Compatibility check:
print(result_mixed$summary[, c("feature", "type", "error")])
#>                 feature        type error
#> 1                   age   numerical FALSE
#> 2                income   numerical FALSE
#> 3            debt_ratio   numerical FALSE
#> 4 credit_history_months   numerical FALSE
#> 5             education categorical  TRUE
#> 6            employment categorical  TRUE
# }
```
