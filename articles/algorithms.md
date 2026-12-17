# Algorithm Reference: the Binning Engines by Mechanism

``` r

library(OptimalBinningWoE)
```

## Scope

``` r

alg <- obwoe_algorithms()
c(algorithms = nrow(alg),
  numerical = sum(alg$numerical),
  categorical = sum(alg$categorical),
  both = sum(alg$numerical & alg$categorical),
  multinomial = sum(alg$multinomial))
#>  algorithms   numerical categorical        both multinomial 
#>          29          22          17          10           1
```

The package ships **29 algorithm identifiers** covering **39
algorithm/feature-type combinations**: 22 accept numerical features, 17
accept categorical ones, 10 accept both, and 1 accepts a multinomial
target.

Several engines are named for methods they do not implement, so each
entry below states what the code does and, separately, whether the name
describes it.
[`obwoe_algorithms()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_algorithms.md)
records the same classification: the search that decides the partition
(`mechanism_numerical`, `mechanism_categorical`) and whether that search
is exact (`exact_numerical`, `exact_categorical`), that is, whether it
finds the best contiguous grouping of the ordered pre-bins under the
engine’s own objective for each number of bins it considers.

``` r

alg[, c("algorithm", "mechanism_numerical", "exact_numerical",
        "mechanism_categorical", "exact_categorical")]
#>    algorithm                         mechanism_numerical exact_numerical
#> 1         cm                         statistical merging           FALSE
#> 2       dmiv                   divergence-driven merging           FALSE
#> 3         dp greedy merging under an IV or WoE criterion           FALSE
#> 4       fetb                         statistical merging           FALSE
#> 5       jedi greedy merging under an IV or WoE criterion           FALSE
#> 6  jedi_mwoe greedy merging under an IV or WoE criterion           FALSE
#> 7        mob greedy merging under an IV or WoE criterion           FALSE
#> 8       orbe           exact Bayesian score maximization            TRUE
#> 9     sketch                   exact dynamic programming            TRUE
#> 10       udt              recursive entropy partitioning           FALSE
#> 11       gmb                                        <NA>              NA
#> 12       ivb                                        <NA>              NA
#> 13       mba                                        <NA>              NA
#> 14      milp                                        <NA>              NA
#> 15       sab                                        <NA>              NA
#> 16      sblp                                        <NA>              NA
#> 17       swb                                        <NA>              NA
#> 18        bb greedy merging under an IV or WoE criterion           FALSE
#> 19       ewb           distribution-based initialization           FALSE
#> 20 fast_mdlp              recursive entropy partitioning           FALSE
#> 21        ir                         isotonic regression           FALSE
#> 22       kmb           distribution-based initialization           FALSE
#> 23       ldb                               density-based           FALSE
#> 24      lpdb                               density-based           FALSE
#> 25      mblp greedy merging under an IV or WoE criterion           FALSE
#> 26      mdlp                          bottom-up MDL cost           FALSE
#> 27     mrblp greedy merging under an IV or WoE criterion           FALSE
#> 28      oslp greedy merging under an IV or WoE criterion           FALSE
#> 29      ubsd           distribution-based initialization           FALSE
#>                          mechanism_categorical exact_categorical
#> 1                          statistical merging             FALSE
#> 2                    divergence-driven merging             FALSE
#> 3                    exact dynamic programming              TRUE
#> 4                          statistical merging             FALSE
#> 5  greedy merging under an IV or WoE criterion             FALSE
#> 6  greedy merging under an IV or WoE criterion             FALSE
#> 7  greedy merging under an IV or WoE criterion             FALSE
#> 8            exact Bayesian score maximization              TRUE
#> 9                          streaming summaries             FALSE
#> 10                   divergence-driven merging             FALSE
#> 11 greedy merging under an IV or WoE criterion             FALSE
#> 12                   exact dynamic programming              TRUE
#> 13 greedy merging under an IV or WoE criterion             FALSE
#> 14 greedy merging under an IV or WoE criterion             FALSE
#> 15                   exact dynamic programming              TRUE
#> 16                   exact dynamic programming              TRUE
#> 17                   divergence-driven merging             FALSE
#> 18                                        <NA>                NA
#> 19                                        <NA>                NA
#> 20                                        <NA>                NA
#> 21                                        <NA>                NA
#> 22                                        <NA>                NA
#> 23                                        <NA>                NA
#> 24                                        <NA>                NA
#> 25                                        <NA>                NA
#> 26                                        <NA>                NA
#> 27                                        <NA>                NA
#> 28                                        <NA>                NA
#> 29                                        <NA>                NA
```

Code references name the C++ function, in `src/OBN_<ID>_v5.cpp` for a
numerical engine, `src/OBC_<ID>_v5.cpp` for a categorical one, and
`src/common/` for shared helpers.

## Two ways to run an algorithm

**Through
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)**,
which detects feature types, dispatches, and returns a model object the
rest of the package understands:

``` r

data_path <- system.file("extdata", "germancredit.csv.gz",
                         package = "OptimalBinningWoE")
gc_data <- utils::read.csv(gzfile(data_path), stringsAsFactors = FALSE)
gc_data$target <- as.integer(1L - gc_data$credit_risk)
gc_data$credit_risk <- NULL

fit <- obwoe(gc_data, target = "target", feature = c("duration", "purpose"),
             algorithm = "jedi", min_bins = 2, max_bins = 5)
fit$summary[, c("feature", "type", "algorithm", "n_bins", "total_iv")]
#>    feature        type algorithm n_bins total_iv
#> 1 duration   numerical      jedi      5   0.2567
#> 2  purpose categorical      jedi      5   0.1514
```

**Or by calling the engine directly**, which returns a plain list for
one feature:

``` r

direct <- ob_numerical_jedi(target = gc_data$target,
                            feature = gc_data$duration,
                            min_bins = 2, max_bins = 5)
data.frame(bin = direct$bin, count = direct$count,
           woe = round(direct$woe, 4), iv = round(direct$iv, 4))
#>                     bin count     woe     iv
#> 1       (-Inf;7.000000]    87 -1.3122 0.1068
#> 2  (7.000000;16.000000]   346 -0.3380 0.0367
#> 3 (16.000000;24.000000]   337  0.0957 0.0031
#> 4 (24.000000;33.000000]    60  0.1542 0.0015
#> 5      (33.000000;+Inf]   170  0.7767 0.1147
```

### Engine arguments and the monotonic trend through `obwoe()`

[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
sets `min_bins`, `max_bins`, `bin_cutoff`, `max_n_prebins`,
`convergence_threshold`, `max_iterations` and, for categorical features,
`bin_separator`. Any other argument of the engine function goes through
`algorithm_args`, a named list checked against the formal arguments of
the engine; a misspelled name is an error.

``` r

via_obwoe <- obwoe(gc_data, target = "target", feature = "duration",
                   algorithm = "dmiv",
                   algorithm_args = list(divergence_method = "kl"))
direct_dmiv <- ob_numerical_dmiv(target = gc_data$target,
                                 feature = gc_data$duration,
                                 min_bins = 2, max_bins = 7,
                                 divergence_method = "kl")

c(`through obwoe()` = via_obwoe$results$duration$divergence_method,
  `direct wrapper`  = direct_dmiv$divergence_method)
#> through obwoe()  direct wrapper 
#>            "kl"            "kl"
identical(via_obwoe$results$duration$cutpoints, direct_dmiv$cutpoints)
#> [1] TRUE
```

The shape of the WoE across bins has a common switch,
`control.obwoe(monotonic_trend = )`, which
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
translates into each engine’s own argument. `"engine"` (the default)
passes nothing and keeps the engine’s default. The table lists every
engine with a shape argument and the value it receives; a dash means the
engine cannot honor the request, and
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
stops with an error naming the engines that can. All other engines, the
default `jedi` among them, honor only `"engine"`.

| Engine | Argument (default) | `"auto"` | `"ascending"` | `"descending"` | `"none"` | `"peak"` | `"valley"` |
|----|----|----|----|----|----|----|----|
| `bb` (numerical) | `is_monotonic` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `dmiv` (numerical) | `is_monotonic` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `dp` (categorical) | `monotonic_trend` (`"auto"`) | `"auto"` | `"ascending"` | `"descending"` | `"none"` | \- | \- |
| `dp` (numerical) | `monotonic_trend` (`"auto"`) | `"auto"` | `"ascending"` | `"descending"` | `"none"` | \- | \- |
| `ewb` (numerical) | `is_monotonic` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `fast_mdlp` (numerical) | `force_monotonicity` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `ir` (numerical) | `auto_monotonicity` (`TRUE`) | `TRUE` | `FALSE` | \- | \- | \- | \- |
| `kmb` (numerical) | `enforce_monotonic` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `ldb` (numerical) | `enforce_monotonic` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `lpdb` (numerical) | `enforce_monotonic` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `mblp` (numerical) | `force_monotonic_direction` (`0`) | `0` | `1` | `-1` | \- | \- | \- |
| `orbe` (numerical) | `monotonic_trend` (`"auto"`) | `"auto"` | `"ascending"` | `"descending"` | `"none"` | `"peak"` | `"valley"` |
| `sketch` (numerical) | `monotonic` (`TRUE`) | `TRUE` | \- | \- | `FALSE` | \- | \- |
| `udt` (numerical) | `monotonicity_direction` (`"none"`) | `"auto"` | `"increasing"` | `"decreasing"` | `"none"` | \- | \- |

On data with a U-shaped event rate, `orbe` at its default (monotone) and
with `"none"` and `"valley"`:

``` r

set.seed(11)
u <- data.frame(x = rnorm(5000))
u$y <- rbinom(5000, 1, plogis(-1.5 + 1.2 * u$x^2))
sapply(c("engine", "none", "valley"), function(tr) {
  obwoe(u, target = "y", feature = "x", algorithm = "orbe",
        control = control.obwoe(monotonic_trend = tr))$summary$n_bins
})
#> engine   none valley 
#>      4      7      7
```

## Coverage

``` r

coverage <- alg
coverage$feature_types <- ifelse(coverage$numerical & coverage$categorical, "both",
                          ifelse(coverage$numerical, "numerical", "categorical"))
coverage$target <- ifelse(coverage$multinomial, "multinomial (3+ classes)", "binary")
coverage[order(coverage$feature_types, coverage$algorithm),
         c("algorithm", "feature_types", "target")]
#>    algorithm feature_types                   target
#> 1         cm          both                   binary
#> 2       dmiv          both                   binary
#> 3         dp          both                   binary
#> 4       fetb          both                   binary
#> 5       jedi          both                   binary
#> 6  jedi_mwoe          both multinomial (3+ classes)
#> 7        mob          both                   binary
#> 8       orbe          both                   binary
#> 9     sketch          both                   binary
#> 10       udt          both                   binary
#> 11       gmb   categorical                   binary
#> 12       ivb   categorical                   binary
#> 13       mba   categorical                   binary
#> 14      milp   categorical                   binary
#> 15       sab   categorical                   binary
#> 16      sblp   categorical                   binary
#> 17       swb   categorical                   binary
#> 18        bb     numerical                   binary
#> 19       ewb     numerical                   binary
#> 20 fast_mdlp     numerical                   binary
#> 21        ir     numerical                   binary
#> 22       kmb     numerical                   binary
#> 23       ldb     numerical                   binary
#> 24      lpdb     numerical                   binary
#> 25      mblp     numerical                   binary
#> 26      mdlp     numerical                   binary
#> 27     mrblp     numerical                   binary
#> 28      oslp     numerical                   binary
#> 29      ubsd     numerical                   binary
```

## The quantity being optimized

Most engines here optimize Information Value, and all of them report it,
so it is worth stating what that is. For bins $`i`$ with event counts
$`e_i`$ (target = 1) and non-event counts $`n_i`$ (target = 0), and
totals $`E, N`$:

``` math
\mathrm{WoE}_i = \ln\frac{e_i/E}{n_i/N}, \qquad
\mathrm{IV} = \sum_i \left(\frac{e_i}{E} - \frac{n_i}{N}\right)\mathrm{WoE}_i
```

Events are the numerator in every engine, so WoE is positive where the
event share exceeds the non-event share. (Texts that put the “good”
class in the numerator flip the sign; `target = 1` is the event, which
in credit scoring is usually the bad outcome.)

IV is the symmetrized Kullback–Leibler divergence between the event and
non-event distributions — the Jeffreys divergence. Zeng (2013, §3.2)
states this identity explicitly, which is what makes the
divergence-based engine `dmiv` a generalization rather than a different
idea.

The **weight of evidence** itself long predates credit scoring. Good
(1985, p. 249) records that the log-likelihood-ratio form was first
published by Wrinch and Jeffreys (1921); that Turing named the quantity
informally in classified work at Bletchley Park in 1941; and that Good
(1950) published and popularized the term. Kullback–Leibler divergence
is its expectation.

**What the engines optimize, and what
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
reports.** Each engine searches its partition with its own criterion and
its own smoothing: most add a pseudo-count before taking the logarithm,
but the constant, its scaling, and whether the merge criterion uses the
same estimator as the engine’s reported IV vary. Some engines (numerical
`jedi` and `mob`; categorical `mba`, `sab` and `sketch`) choose merges
or partitions with an empirical-Bayes IV (`ob::eb_woe_iv()`) that
shrinks each bin’s event rate toward the overall rate, and report an IV
smoothed another way. Numerical `jedi` reports WoE and IV from raw
shares, with $`10^{-10}`$ standing in for an empty cell
(`calculate_woe_iv()`).

These differences stay inside the search. Once an engine has returned
its partition,
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
recounts the events $`e_j`$ and non-events $`n_j`$ of every bin from the
data (the missing-value bin included, so $`J`$ counts it) and reports
WoE and IV with one convention for all engines, with $`a`$ =
`control.obwoe(woe_smoothing = 0.5)`:

``` math
p_j = \frac{e_j + a}{E + aJ}, \quad q_j = \frac{n_j + a}{N + aJ}, \quad
\mathrm{WoE}_j = \ln\frac{p_j}{q_j}, \quad
\mathrm{IV} = \sum_j (p_j - q_j)\,\mathrm{WoE}_j .
```

The same $`p_j`$ and $`q_j`$ enter WoE and IV, so the reported IV is the
IV of the reported WoE, and two engines that return the same partition
report the same values. `woe_smoothing = 0` gives the unsmoothed
definition above (and `NA` where a bin has no events or no non-events).
Each engine’s own values stay available as `woe_engine`, `iv_engine` and
`total_iv_engine`. On `duration` with `max_bins = 6`, four engines with
different internal conventions return the same cut points, so they
report the same values:

``` r

same_cuts <- t(sapply(c("dp", "fetb", "bb", "dmiv"), function(a) {
  s <- obwoe(gc_data, target = "target", feature = "duration",
             algorithm = a, max_bins = 6)$summary
  c(total_iv = s$total_iv, total_iv_engine = s$total_iv_engine)
}))
round(same_cuts, 4)
#>      total_iv total_iv_engine
#> dp     0.2543          0.2591
#> fetb   0.2543          0.2543
#> bb     0.2543          0.2543
#> dmiv   0.2543          0.2543
```

## Choosing an algorithm

`algorithm = "auto"` resolves to `jedi` for a binary target and
`jedi_mwoe` for a multinomial one. It is a fixed alias, not a search.

On German Credit, with the binning fitted on four of five stratified
folds and the IV of its WoE measured on the fifth, the mean held-out IV
of `jedi` is within one standard error of that of the best engine on 18
of 20 variables (the exceptions: amount, present_residence). For most
variables the choice of engine is worth close to nothing.

| If you need | Reach for | Because |
|----|----|----|
| A sound general default | `jedi` | Fast, monotonicity-aware, rarely beaten by enough to matter |
| A multinomial target | `jedi_mwoe` | The only engine that accepts one |
| A statistical stopping rule | `cm` (categorical) | The significance level decides the bin count. In numerical `cm` it does not: `max_bins` does (see below) |
| IV-optimal bins given the ordering | `ivb`, `dp` (categorical), `sblp`, `sab` | Exact dynamic programming over the levels ordered by event rate (shrunk event rate in `sab`), each with its own smoothing of the IV |
| The bin count decided by the data, with the shape enforced | `orbe` | Exact search on a leave-one-out predictive score (default) or on the evidence with a prior over partitions: `max_bins` is a limit, not a target, and the WoE is strictly monotone (or a peak or valley) by construction, unless `min_bins` needs two bins that no shape admits (then with a warning) |
| WoE with a measure of uncertainty | `orbe` | Posterior-mean WoE with credible intervals; finite in bins without events |
| The bin count decided by theory | `fast_mdlp` | The only Fayyad–Irani criterion here; `max_bins`, `min_bins` and the default `force_monotonicity = TRUE` can still override it |
| Monotone event rates by construction | `ir` | Isotonic regression pools the violating bins, so event rates are monotone; the smoothed WoE can still break that order when adjacent bins tie in event rate (two bins with no events, for example) or when a bin is tiny; `bin_cutoff` only guards against the second case |
| Very high cardinality | `sketch` (categorical) | Heavy hitters are found with fixed-size Count-Min sketches; exact counts are still kept for every level |
| An equal-width start | `ewb` | Equal-width initialization, then supervised merging, honestly labeled hybrid |

## Reference, organized by mechanism

Grouping engines by what they *do* rather than by what they are called
produces a different and more useful taxonomy than the names suggest.
The headings below are the values of the `mechanism_numerical` and
`mechanism_categorical` columns of
[`obwoe_algorithms()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe_algorithms.md).

``` r

by_type <- rbind(
  data.frame(algorithm = alg$algorithm, type = "numerical",
             mechanism = alg$mechanism_numerical, exact = alg$exact_numerical),
  data.frame(algorithm = alg$algorithm, type = "categorical",
             mechanism = alg$mechanism_categorical, exact = alg$exact_categorical)
)
by_type <- by_type[!is.na(by_type$mechanism), ]
by_type[order(by_type$mechanism, by_type$type, by_type$algorithm), ]
#>    algorithm        type                                   mechanism exact
#> 26      mdlp   numerical                          bottom-up MDL cost FALSE
#> 23       ldb   numerical                               density-based FALSE
#> 24      lpdb   numerical                               density-based FALSE
#> 19       ewb   numerical           distribution-based initialization FALSE
#> 22       kmb   numerical           distribution-based initialization FALSE
#> 29      ubsd   numerical           distribution-based initialization FALSE
#> 31      dmiv categorical                   divergence-driven merging FALSE
#> 46       swb categorical                   divergence-driven merging FALSE
#> 39       udt categorical                   divergence-driven merging FALSE
#> 2       dmiv   numerical                   divergence-driven merging FALSE
#> 37      orbe categorical           exact Bayesian score maximization  TRUE
#> 8       orbe   numerical           exact Bayesian score maximization  TRUE
#> 32        dp categorical                   exact dynamic programming  TRUE
#> 41       ivb categorical                   exact dynamic programming  TRUE
#> 44       sab categorical                   exact dynamic programming  TRUE
#> 45      sblp categorical                   exact dynamic programming  TRUE
#> 9     sketch   numerical                   exact dynamic programming  TRUE
#> 40       gmb categorical greedy merging under an IV or WoE criterion FALSE
#> 34      jedi categorical greedy merging under an IV or WoE criterion FALSE
#> 35 jedi_mwoe categorical greedy merging under an IV or WoE criterion FALSE
#> 42       mba categorical greedy merging under an IV or WoE criterion FALSE
#> 43      milp categorical greedy merging under an IV or WoE criterion FALSE
#> 36       mob categorical greedy merging under an IV or WoE criterion FALSE
#> 18        bb   numerical greedy merging under an IV or WoE criterion FALSE
#> 3         dp   numerical greedy merging under an IV or WoE criterion FALSE
#> 5       jedi   numerical greedy merging under an IV or WoE criterion FALSE
#> 6  jedi_mwoe   numerical greedy merging under an IV or WoE criterion FALSE
#> 25      mblp   numerical greedy merging under an IV or WoE criterion FALSE
#> 7        mob   numerical greedy merging under an IV or WoE criterion FALSE
#> 27     mrblp   numerical greedy merging under an IV or WoE criterion FALSE
#> 28      oslp   numerical greedy merging under an IV or WoE criterion FALSE
#> 21        ir   numerical                         isotonic regression FALSE
#> 20 fast_mdlp   numerical              recursive entropy partitioning FALSE
#> 10       udt   numerical              recursive entropy partitioning FALSE
#> 30        cm categorical                         statistical merging FALSE
#> 33      fetb categorical                         statistical merging FALSE
#> 1         cm   numerical                         statistical merging FALSE
#> 4       fetb   numerical                         statistical merging FALSE
#> 38    sketch categorical                         streaming summaries FALSE
```

### Exact dynamic programming

Five engine variants solve an optimal-partition problem by Bellman
recursion rather than by greedy merging: having put the pre-bins in a
fixed order, they find, for each number of bins $`K`$ in
`[min_bins, max_bins]`, the contiguous partition of that order that
maximizes their own IV. Four are categorical (`ivb`, `dp`, `sblp`,
`sab`) and order the levels by event rate; the fifth is numerical
`sketch`, whose pre-bins are the intervals between candidate cut points.
The search is exact over the pre-bins; how the pre-bins are formed
(pooling of rare levels, the `max_n_prebins` limit) is a greedy step.
Categorical `dp` and numerical `sketch` maximize the IV formula that
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
reports (pseudo-count 0.5 per bin), and so does `sblp` at its default
`alpha = 0.5`; their objective covers only the bins they search, so it
leaves out the missing-value bin that
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
adds, and `dp` and `sketch` cap each WoE at $`\pm 20`$. `ivb` and `sab`
maximize an IV whose shares are shrunk toward the overall event rate.

**`ivb`**
([`ob_categorical_ivb()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_ivb.md))
— sorts levels by event rate, then runs an interval DP over cumulative
counts with a segment-IV cache, so each segment IV is $`O(1)`$ and the
search is $`O(K L^2)`$ for $`L`$ pre-bins (`CumulativeStatsCache` and
`IVCache`; recurrence in `perform_dynamic_programming()`, partition in
`backtrack_optimal_bins()`). No own parameters.

**`dp`, categorical**
([`ob_categorical_dp()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_dp.md))
— sorts the pre-bins by event rate (ties by count, then name) and runs
the shared exact DP `ob::partition_dp()` (`src/common/ob_core.h`) once
per $`K`$. Its objective is the smoothed IV the engine reports (a
pseudo-count of 0.5 per bin, shares normalized over the $`K`$ bins), so
one DP per $`K`$ is needed, and the $`K`$ with the largest IV is kept
(`perform_dynamic_programming()`). There is no trend test in the
recurrence: the pooled event rate of a run of consecutive sorted levels
lies between those of its first and last members, so every contiguous
partition has monotone event rates by construction. When there are more
than `max_bins` levels, `monotonic_trend` therefore only orders the
list: `"descending"` reverses it, and `"auto"` estimates the trend of
rates that are already sorted ascending, so it resolves to ascending.
With at most `max_bins` levels no DP runs
(`compute_bins_no_optimization()`): every level is a bin, in event-rate
order (reversed for `"descending"`, name order for `"none"`). Own
parameter: `monotonic_trend` (`"auto"`, `"ascending"`, `"descending"`,
`"none"`).

**`sblp`**
([`ob_categorical_sblp()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_sblp.md))
— merges rare levels with levels of similar smoothed event rate
(`handle_rare_categories()`), limits the number of pre-bins
(`ensure_max_prebins()`), sorts by exact event rate, then runs an
interval DP over prefix sums once per $`K`$ (`perform_binning()`). The
objective of a segment, `iv_from_counts()`, is the Laplace-smoothed IV
the engine reports, with `alpha` added once per bin; the $`K`$ with the
largest IV is kept (the smallest on ties). Own parameter: `alpha`
(Laplace constant). *Name note:* no logistic regression is fitted
anywhere.

**`sab`**
([`ob_categorical_sab()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_sab.md))
— sorts the levels by their shrunk event rate
$`(n_{pos} + m r_0)/(n + m)`$, with $`r_0`$ the overall rate and
$`m = 20`$; with more than `max_n_prebins` levels, merges the smallest
run of consecutive levels into the neighbor with the closer shrunk rate
(`prebin_runs()`); then, for each $`K`$, runs a DP (`run_dp()`)
maximizing the empirical-Bayes IV `ob::eb_woe_iv()` with every bin
holding at least `bin_cutoff` of the rows (the constraint is dropped
only when no partition satisfies it). Among these partitions it keeps
the one with the largest reported IV. It draws no random numbers. *Name
note:* despite “simulated annealing” in the name, no annealing is run;
`initial_temperature`, `cooling_rate`, `max_iterations`,
`convergence_threshold` and `adaptive_cooling` are not used (the first
two are range-checked).

**`sketch`, numerical**
([`ob_numerical_sketch()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_sketch.md))
— takes candidate cut points from a quantile sketch (below), assigns
every row to an interval between consecutive candidates, and runs an
exact DP over those intervals (`sketch_partition_dp()`, the
`ob::partition_dp()` recursion) for each $`K`$: the objective is the
normalized smoothed IV (pseudo-count 0.5), every bin holds at least
`bin_cutoff` of the rows, and with `monotonic = TRUE` the monotone
constraint enters the recursion in both directions. The number of bins
and the direction are then chosen by the BIC of the binned event-rate
model (`ob::bic_score()`), so `max_bins` is a ceiling
(`select_optimal_cutpoints()`). With $`n \le 50`$ the candidates are all
boundaries between distinct values; otherwise they are at most 36 sketch
quantiles, finer in the tails (`extract_candidates()`), so the search is
exact over a coarse grid.

### Exact Bayesian score maximization

**`orbe`**
([`ob_numerical_orbe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_orbe.md),
[`ob_categorical_orbe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_orbe.md))
scores a partition by the sum over its bins of a Beta-Binomial log
score, and maximizes that score by dynamic programming (`run_dp()`,
`src/common/orbe_core.h`). The state is the last bin of a partial
partition, and a bin may follow another only when its posterior WoE
respects the shape, so the minimum bin size, the number of bins and the
shape are constraints of the recursion and not corrections applied
afterwards. The number of bins is decided by the score and, under the
evidence in the numerical engine, the order-restriction factor; it is
selected between `min_bins` and `max_bins` and not driven to `max_bins`.

The score of a partition is chosen with `criterion`. `"predictive"`, the
default, is the leave-one-out log predictive probability of the rows; it
charges about one unit for a split into bins with equal observed rates,
favors out-of-sample accuracy and returns more bins. `"evidence"` is the
log marginal likelihood of the bins plus the log prior of the partition;
its charge for the same split grows as $`\tfrac{1}{2}\log n`$, so it
returns fewer bins. The cuts are chosen among many candidates, so with
the evidence `partition_prior = "bins"` (the default) gives a partition
with $`k`$ bins a prior weight inversely proportional to the number of
partitions into at most $`k`$ bins; a feature unrelated to the target
then gets a single bin with high probability (with `min_bins = 1`).
`partition_prior = "uniform"` makes every partition equally likely.
`bin_penalty` subtracts a further cost per additional bin under either
criterion.

With the predictive criterion the score is, apart from the bin penalty,
a sum over the rows, so the difference between two partitions has a
standard error. `se_rule` returns the partition with the fewest bins
among those within `se_rule` standard errors of the best score. The
default is 0 in both engines, which returns the partition with the best
score; with `se_rule = 1` (the one-standard-error rule) bins are kept
apart only when merging them lowers the score by more than one standard
error. It is used only with `criterion = "predictive"`; the evidence
ignores it.

When the selection gives fewer than `min_bins` bins (or one bin per
atom, if there are fewer atoms), the minimum bin size yields to
`min_bins`: the fit is redone with the most bins, up to `min_bins`, that
the shape admits at any size, and exactly that many, at the largest row
count per bin that admits them, found by bisection (lowering the minimum
only adds candidate bins). The shape takes precedence over `min_bins`
above two bins: a rate that rises and falls over three values gives two
monotone bins under `"auto"`. When the shape admits no split at all (two
values with equal posterior WoE, or an `"ascending"` or `"descending"`
trend against the data), two bins are returned without a shape, with a
warning. So a feature with at least two atoms gets at least two bins at
the default `min_bins = 2`, however rare one value is;
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
flags bins below `bin_cutoff` in its summary (`n_bins_below_cutoff`,
`constraints_met`). With `min_bins = 1` nothing is relaxed.

The predictive score has no order-restriction factor, so a turn costs it
nothing: use `monotonic_trend = "auto_unimodal"` with
`criterion = "evidence"`. For categorical features the levels are
ordered by their observed rates on the same rows, which only the
evidence charges for; with many levels and no signal the predictive
score forms spurious groups, and `criterion = "evidence"` is the choice
to test whether a feature has any signal. `order_probability` is
computed after the selection and describes the fit; it is not a test.

The atoms of the search are the distinct values of a numerical feature,
or the categories ordered by observed event rate $`e/n`$. With more than
`max_n_prebins` of them (at most 1000, fewer when `max_bins` is large),
adjacent atoms are grouped by frequency, which restricts the candidate
cuts (a value holding most of the rows can absorb its neighbors, so
groups are then split until there are at least `min_bins` atoms; `-Inf`
joins the smallest finite value);
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
passes its control value, 20 by default, so raise `max_n_prebins` in
[`control.obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/control.obwoe.md)
for a finer search. Through
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md),
the shape is set with `control.obwoe(monotonic_trend = )` and
`prior_strength`, `credible_level`, `bin_penalty`, `criterion`,
`se_rule` and `partition_prior` with `algorithm_args`. For categorical
features, with the evidence, `bin_cutoff = 0`, `min_bins = 1` and no
grouping of the categories into atoms, the search is exact over all
groupings; otherwise it is exact among groupings contiguous in the rate
order. The prior over partitions depends only on the number of bins, so
adding it to the best partition of each size keeps the search exact; the
order-restriction factor of the numerical engine is also applied to the
best partition of each size, not inside the recursion.

The reported WoE is the posterior mean
$`\psi(a + e_i) - \psi(b + n_i - e_i) - \mathrm{logit}(\pi_0)`$, finite
in bins without events, and comes with a posterior standard deviation
and a credible interval that are conditional on the selected bins.

### Recursive entropy partitioning

**`fast_mdlp`**
([`ob_numerical_fast_mdlp()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_fast_mdlp.md))
— the only engine implementing the Fayyad–Irani (1993) criterion as
published. It splits top-down, accepting a cut when the information gain
exceeds

``` math
\frac{\log_2(N_S-1)}{N_S} + \frac{\Delta}{N_S},
\qquad \Delta = \log_2(3^k - 2) - \bigl[k\,\mathrm{Ent}(S) - k_1\mathrm{Ent}(S_1) - k_2\mathrm{Ent}(S_2)\bigr]
```

where $`N_S`$ is the number of observations in the interval $`S`$ and
$`k, k_1, k_2`$ count the classes present in the interval and in its two
parts. For a binary target $`k = 2`$, so
$`\Delta = \log_2 7 - 2\,\mathrm{Ent}(S) + k_1\mathrm{Ent}(S_1) + k_2\mathrm{Ent}(S_2)`$;
the child terms stay in (`best_mdlp_cut()`). Own parameter:
`force_monotonicity`.

*Four caveats.* (1) `max_n_prebins` and `bin_cutoff` are accepted and
not used. (2) `max_bins` truncates by **best-first expansion**, not by
recursion order: `mdlp_cuts()` keeps a priority queue of the accepted
cut of every open interval, ordered by entropy reduction, pops the
largest, splits that interval, and stops after `max_bins - 1` cuts. The
result is the best-first prefix of the Fayyad–Irani tree. That is not a
global top-$`(K-1)`$ selection, because a child interval can offer a
larger gain than its parent. (3) When the criterion accepts fewer than
`min_bins - 1` cuts, `complete_min_bins()` adds cuts placed without
reference to the target (`force_min_bins()`), and keeps the accepted
cuts only when they encode the classes better than an all-target-blind
set by more than their own MDL cost. (4) The default
`force_monotonicity = TRUE` then merges the adjacent pair with the
closest WoE, until WoE is strictly monotone or `min_bins` bins remain
(`enforce_monotonicity()`), which can drop cuts the criterion accepted;
with `force_monotonicity = FALSE` this step is skipped.

**`udt`, numerical**
([`ob_numerical_udt()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_udt.md))
— grows an information-gain tree best-first and takes up to
`max_n_prebins` of its cuts as pre-bins
(`get_entropy_based_cutpoints()`; with no more distinct boundaries than
that, every boundary is a pre-bin). The partition is then decided by
merging: rare bins join the neighbor with the closer event rate, and the
adjacent pair with the smallest IV loss is merged down to `max_bins`; on
the first pass the merges continue down to `min_bins` and the step with
the best BIC (`ob::bic_score()`) is kept (`optimize_bins()`). Optional
monotonicity merges follow, and a split pass (`split_optimal_bin()`)
runs only when fewer than `min_bins` bins remain. Own parameters:
`laplace_smoothing`, `monotonicity_direction` (default `"none"`). *Name
note:* the method is supervised; the tree only proposes candidate cuts.

### Bottom-up MDL cost

**`mdlp`**
([`ob_numerical_mdlp()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_mdlp.md))
— merges, one at a time, the adjacent pair whose merge lowers the
description-length cost

``` math
\mathrm{MDL}(k) = \log_2(k-1) + \sum_i m_i\,\mathrm{Ent}(S_i)
```

where $`m_i`$ is the number of observations in bin $`i`$. Both terms
carry a plus sign: the model cost, and the bits needed to encode the
classes given the bins (`apply_mdl_merging()`). A merge never lowers the
data term (entropy is concave) and always lowers the model term by less
than one bit, so the loop stops at the first local optimum, where no
merge lowers the cost, and accepts only merges of near-identical
neighbors. It also stops once a merge brings the count to `max_bins` or
below, when `min_bins` is reached, or when `max_iterations` runs out
(with a warning). Three more passes then run, none of them MDL-optimal:
`enforce_max_bins()` keeps merging the cheapest pair until `max_bins` is
met, so in practice the bin limit decides the partition;
`merge_rare_bins()` merges bins below `bin_cutoff`; and, unless the WoE
is already monotone, `enforce_monotonicity()` merges WoE-violating
pairs, choosing the side by an IV-loss comparison rather than by MDL
cost. The bins that come back can therefore still contain adjacent pairs
whose merge would lower the MDL cost. Own parameter:
`laplace_smoothing`.

*Name note.* This is an MDL-flavored cost, but it is **not** the
Fayyad–Irani criterion: the term $`\log_2(3^k-2)`$ appears nowhere in
the engine, and the algorithm is agglomerative bottom-up where the cited
paper is recursive top-down, so the guarantees of that paper do not
transfer. The engine that implements the paper is the one named
`fast_mdlp`, whose name suggests it is merely a faster variant of this
one.

### Statistical merging

**`cm`**
([`ob_numerical_cm()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_cm.md),
[`ob_categorical_cm()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_cm.md))
— ChiMerge (Kerber, 1992): repeatedly merge the adjacent pair with the
smallest $`\chi^2`$, stop when the smallest exceeds a critical value.
Own parameters: `chi_merge_threshold`, `use_chi2_algorithm`, and
`init_method` on the numerical side. Setting `use_chi2_algorithm = TRUE`
selects the Chi2 extension of Liu and Setiono (1995): the same merge
swept over a decreasing schedule of significance levels (0.5 down to
0.001), with an inconsistency-rate check. Because `max_bins` is enforced
first, the schedule ends after its first level: numerical `cm` returns
the ChiMerge bins (without the rare-bin pass), and categorical `cm`
returns one ChiMerge pass at the first level of the schedule. In the
categorical engine the Chi2 path (`perform_chi2_binning()`) also skips
the `bin_cutoff` rare-level pass and the `max_n_prebins` limit of the
ChiMerge path (`perform_chimerge_binning()`), so the two can differ.

*Three implementation notes.* The statistic includes a **Yates
continuity correction** with the deviation clamped at zero,
$`\sum \max(|O-E| - 0.5,\ 0)^2/E`$, as in `chisq.test(correct = TRUE)`
(`calculate_chi_square()`). Kerber (1992, p. 124) prints the plain
Pearson sum $`\sum (O-E)^2/E`$ without a continuity correction, so the
Yates form is this package’s choice. The critical value is
`qchisq(1 - alpha, 1)` (`chi_square_critical_value()`; 3.841 for
`alpha = 0.05`), not a lookup table.

And, in the numerical engine, **`chi_merge_threshold` does not change
the result.** The initial bins are merged, smallest $`\chi^2`$ first,
down to `max_bins` right after pre-binning (`enforce_bin_limits()`),
before the significance test could be reached, so `chi_merge()` has no
merge left to decide; the Chi2 schedule (`chi2_algorithm()`) behaves the
same way. `max_bins` sets the bin count, and `bin_cutoff` and
monotonicity can only merge further. The categorical engine differs: it
merges down to `max_bins` and then keeps merging while the smallest
$`\chi^2`$ is below the critical value (`merge_bins_chimerge()`), so
there the significance level does decide the bin count.

**`fetb`**
([`ob_numerical_fetb()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_fetb.md),
[`ob_categorical_fetb()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_fetb.md))
— merges the adjacent pair whose 2×2 table is least distinguishable: the
pair with the highest **two-sided Fisher p-value**, computed in C++ with
the same tolerance for “as extreme” tables as
[`fisher.test()`](https://rdrr.io/r/stats/fisher.test.html)
(`fisher_two_sided_log_p()` in the numerical engine, `fisherLogPValue()`
in the categorical one). No own parameters.

*What it computes.* The p-value ranks the merges; it does not stop them.
There is no α: merging continues until `max_bins` is met
(`fisher_merge_loop()`; `mergeLoop()` in the categorical engine). Merges
are ranked by the two-sided p-value, not by the hypergeometric *point
probability* of the observed table, which is not a p-value. On the
categorical side, `max_n_prebins` is accepted and not used.

### Isotonic regression

**`ir`**
([`ob_numerical_ir()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_ir.md))
— an engine whose name survives inspection. Weighted Pool Adjacent
Violators on bin event rates (`applyIsotonicRegression()`), and the bins
that PAVA pools are then merged rather than having fitted values written
over them, so the reported counts and the isotonic fit stay consistent.
Own parameter: `auto_monotonicity`. `min_bins` is a target, not a
guarantee: pooling can legitimately end below it, and the help page says
so. The isotonic fit is exact; the partition is not searched, so
`exact_numerical` is `FALSE`.

*Three notes.* The pass is a single stack scan in which every bin is
pushed once and each pooling removes one block, so there are at most
$`k-1`$ poolings and PAVA is $`O(k)`$ in the number of pre-bins. The
pre-bins themselves are capped: `createRegularBins()` uses
`min(max_n_prebins, distinct values, max_bins)` bins at evenly spaced
ranks of the distinct values (quantiles when all values are distinct),
raised to `min_bins`, so with the default `max_bins = 5` the isotonic
fit sees at most five pre-bins and `max_n_prebins` changes nothing above
`max_bins`. And
[`?ob_numerical_ir`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_ir.md)
credits PAVA to Best and Chakravarti (1990), a paper about active-set
methods for isotonic regression; the algorithm goes back to Ayer, Brunk,
Ewing, Reid and Silverman (1955).

### Density-based

Both engines locate cut points from a Gaussian kernel density estimate,
computed by linear binning onto a grid followed by a direct convolution
(not an FFT), in the shared helper `gaussian_kde_grid()`
(`src/common/optimal_binning_common.h`; `ldb` reads the grid back at the
observations through `gaussian_kde_sorted()`). It is a binned estimator
in the family of Silverman (1982) and Wand (1994), with $`O(G^2)`$ cost
for $`G`$ grid points. The grid has 512 points and is not
user-adjustable, so structure narrower than 1/511 of the feature’s range
is not resolved. Which candidate cuts survive is then decided by greedy
merging (rare bins, monotonicity, and the smallest IV loss down to
`max_bins`).

**`ldb`**
([`ob_numerical_ldb()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_ldb.md))
— cuts at local minima of the density. Bandwidth
`0.9 * min(sd, IQR/1.34) * n^(-1/5)`, floored at `range / 1000`. That is
Silverman’s rule of thumb (1986, p. 48, eq. 3.31) with at least two
differences: `sd` is the population standard deviation (divisor $`n`$,
computed as $`E[x^2]-\bar x^2`$, which loses precision when the feature
has a large offset), and the floor applies whenever the rule gives a
smaller value. It therefore differs from
[`bw.nrd0()`](https://rdrr.io/r/stats/bandwidth.html) in both (and the
IQR is taken from order statistics without interpolation). Own
parameter: `enforce_monotonic`.

**`lpdb`**
([`ob_numerical_lpdb()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_lpdb.md))
— cuts at extrema *and inflection points*, found by finite differences
of the gridded density. Own parameters: `polynomial_degree`,
`enforce_monotonic`.

*Name note.* No polynomial is fitted. `polynomial_degree` is validated
(1 to 10) and not used, as the help page states. Its bandwidth also
drops the robustness term and the floor, using `0.9 * sd * n^(-1/5)`
with the population standard deviation, which makes it more
outlier-sensitive than `ldb`.

### Distribution-based initialization

These engines start from unsupervised bins and then merge them greedily
under an IV or WoE criterion.

**`ewb`**
([`ob_numerical_ewb()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_ewb.md))
— equal-width intervals (`create_prebins()`), then supervised merging.
Honestly labeled as hybrid. Own parameter: `is_monotonic`.

**`kmb`**
([`ob_numerical_kmb()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_kmb.md))
— centroids placed at `min + (i+0.5)·range/n_bins` and boundaries at
their midpoints (`createRegularBins()`). *Name note:* there is no
assignment/update iteration, so this is not Lloyd’s algorithm (1982) —
evenly spaced centroids with midpoint boundaries is equal-width binning
under another name. The initial bin count is also capped at `max_bins`,
so raising `max_n_prebins` above `max_bins` does nothing.

**`ubsd`**
([`ob_numerical_ubsd()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_ubsd.md))
— edges at $`\mu, \mu \pm \sigma, \mu \pm 2\sigma`$ unioned with
equal-width points (`create_initial_bins()`), then supervised
refinement. Own parameter: `laplace_smoothing`. It has no argument to
disable monotonicity enforcement: `enforce_monotonicity()` always runs.
The help page corrects the “unsupervised” in its name: only
initialization is unsupervised.

### Divergence-driven merging

**`dmiv`**
([`ob_numerical_dmiv()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_dmiv.md),
[`ob_categorical_dmiv()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_dmiv.md))
— merges by one of nine divergences: Hellinger, KL, triangular,
J-divergence, symmetric $`\chi^2`$, Jensen–Shannon (Lin, 1991), L1, L2,
L∞. Own parameters: `divergence_method` (default `"l2"`), `bin_method`,
and `is_monotonic` on the numerical side.

*Merge rule (numerical).* For the f-divergences (`he`, `kl`, `tr`,
`klj`, `sc`, `js`), each step merges the adjacent pair that leaves the
largest total divergence (`find_min_divergence_loss_merge()`). For the
distances (`l1`, `l2`, `ln`), merging two bins whose $`p - q`$ have the
same sign cannot lower the distance, so among those pairs the engine
merges the one whose event rates are least distinguishable by a Pearson
$`\chi^2`$ (`choose_merge()`, `pair_chi2()`); the distance decides only
when every adjacent pair straddles the sign of $`p - q`$. At the default
`"l2"` the merges of a monotone feature are therefore ranked by
$`\chi^2`$. Merging continues until `max_bins` is met.

*Merge rule (categorical).* The closest pair of bins under the selected
measure is merged, over all pairs and not only neighbors, until
`max_bins` is met (`perform_binning()`, `find_most_similar_bins()`). At
the default `"l2"` the distance between two bins is a multiple of the
difference of their event rates.

**`bin_method` selects the WoE the engine returns.** The default,
`"woe"`, is standard WoE: Laplace-smoothed shares in the numerical
engine, unsmoothed shares in the categorical one. `"woe1"` is Zeng’s
WOE1, $`\ln(e_i/n_i)`$ — a per-bin log-odds with no normalization by the
totals — so it differs from standard WoE by about the constant
$`\ln(N/E)`$ and a scorecard fitted on it carries a different intercept.
In the numerical engine the choice changes neither the cut points nor
the IV. The categorical engine sorts its bins by this WoE before merging
and breaks ties in divergence by that order, so there `bin_method` sets
the order of the bins and can change the level groups when divergences
tie.
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
runs numerical `dmiv` with `"woe"` and categorical `dmiv` with `"woe1"`,
which keeps the engine’s partition; the WoE and IV it reports follow its
own convention in either case, and the engine’s WoE stays in
`woe_engine`.

*Attribution note.*
[`?ob_categorical_dmiv`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_dmiv.md)
presents the **smoothed** form $`\ln((e_i+0.5)/(n_i+0.5))`$ as Zeng’s.
Zeng’s published WOE1 is unsmoothed; the pseudo-count is this package’s
own numerical-stability addition.

**`swb`**
([`ob_categorical_swb()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_swb.md))
and **`udt`, categorical**
([`ob_categorical_udt()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_udt.md))
— pool the categories below `bin_cutoff` into one bin, then repeatedly
merge the pair of bins (any two, with a 5% preference for pairs adjacent
in WoE order) with the smallest smoothed Jensen–Shannon divergence
(`greedy_similarity_merge()`), re-sorting the bins by WoE. *Name notes:*
`swb` slides no window — for unordered levels there is no axis to slide
along; `udt` builds no tree, and its `max_n_prebins` is validated and
not used.

### Streaming summaries

**`sketch`, categorical**
([`ob_categorical_sketch()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_categorical_sketch.md))
— uses fixed-size Count-Min sketches (Cormode and Muthukrishnan, 2005)
to decide which categories are heavy hitters
(`CountMinSketch::heavy_hitters()`); the others are pooled. The
resulting bins are then merged greedily by empirical-Bayes IV loss
(`optimize_bins()`). It does **not** make memory independent of the
number of levels: the class counts of every distinct level are kept
exactly and the bin statistics are read from them, so only the
heavy-hitter decision is approximate. Own parameters: `sketch_width`,
`sketch_depth`.

**The numerical sketch.**
[`ob_numerical_sketch()`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_sketch.md)
(classified above under exact dynamic programming) proposes its
candidate cuts from a multi-level compactor for approximate quantiles;
every bin statistic is then computed exactly from the feature and target
vectors, which the engine keeps. The compactor uses the **same capacity
at every level** and a **deterministic parity rule** to choose which
item of a compacted pair survives: the lower one on even levels, the
upper one on odd levels (`KLLSketch`). Karnin, Lang and Liberty (2016)
obtain their optimal bound from geometrically decreasing capacities and
a randomized coin flip; neither is present here. The code derives a
worst-case rank error of about $`2nH/k`$ with $`H = \log_2(n/k)`$
levels, that is $`O(\log(n/k)/k)`$, and
[`?ob_numerical_sketch`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_sketch.md)
states the same bound next to the $`\varepsilon \approx O(1/k)`$ of the
original randomized algorithm, which is not established for this
variant. `max_n_prebins` is not used: the candidate quantile grid is
fixed. Own parameters: `sketch_k` and `monotonic`.

### Greedy merging under an IV or WoE criterion

The largest group. All follow the same shape — pre-bin, merge rare bins,
merge until `max_bins`, repair monotonicity — and differ in three
choices: how the levels are ordered, how the merge direction is decided,
and which IV or WoE expression selects the merge.

| Engine | Types | Ordering / direction rule | Merge criterion |
|----|----|----|----|
| `jedi` | both | Numerical: both directions merged, the one whose trend is reached wins, else a monotone one, then the higher empirical-Bayes IV. Categorical: bins ordered by WoE | Numerical: least loss of empirical-Bayes total IV. Categorical: least IV loss |
| `jedi_mwoe` | both | Numerical: monotonicity only for two classes. Categorical: alternating divergence and IV-loss merges | Least one-vs-rest IV loss summed over classes |
| `mob` | both | Numerical: both directions merged, the one whose trend is reached wins, else a monotone one, then the higher IV. Categorical: bins ordered by WoE | Numerical: minimum IV loss after merge. Categorical: event-rate similarity, then smallest adjacent WoE difference |
| `mrblp` | numerical | As `mob` | Minimum IV loss after merge |
| `mblp` | numerical | Correlation of bin index and WoE | Minimum IV loss after merge |
| `oslp` | numerical | As `mob` | Merges that keep the largest total IV |
| `bb` | numerical | Both directions simulated, higher IV wins | Merge that keeps the largest total IV |
| `dp` | numerical | Pearson correlation of feature and target | Smallest adjacent WoE difference |
| `gmb` | categorical | Event rate, adjacent only | Highest post-merge total IV |
| `mba` | categorical | Shrunk event rate | Least loss of empirical-Bayes IV |
| `milp` | categorical | Event-rate similarity for pre-bins and rare levels, then WoE order | Minimum loss of $`|IV|`$ |

Own parameters: `laplace_smoothing` for numerical `mob`, `mrblp`,
`oslp`; `force_monotonic_direction` for `mblp`; `is_monotonic` for `bb`;
`monotonic_trend` for numerical `dp`; none for the rest.

**`jedi` and `jedi_mwoe` are the package author’s own construction**,
combining adjacent published techniques rather than implementing a named
method — there is no paper to cite and none is claimed. The numerical
heuristic is: pre-binning at evenly spaced ranks of the distinct values;
merge bins below `bin_cutoff` into the smaller neighbor; for each trend
direction, merge violating adjacent pairs until the WoE is monotone or
`min_bins` is reached, then merge until `max_bins`, each time taking the
adjacent pair whose merge loses the least empirical-Bayes IV (each bin’s
rate shrunk toward the overall rate by 50 pseudo-observations), and
iterate until total IV stops changing by more than
`convergence_threshold`; keep the direction whose trend is reached, else
a monotone result over a non-monotone one, with the larger
empirical-Bayes IV deciding between equals (`fit()`,
`find_min_iv_merge()`). Numerical `jedi_mwoe` is a similar procedure
with one-vs-rest IV per class, imposing monotonicity only for a
two-class target. *Name note:* despite “Joint Entropy-Driven” in the
name, no entropy is computed; the merges are entirely WoE/IV-driven.

**`bb`** is named “Branch and Bound” but neither branches nor bounds:
each step merges the adjacent pair that keeps the largest total IV and
never reconsiders (`fit()`). **`dp`, numerical** is named “Dynamic
Programming” and builds no DP table; its own source comment says so.
**`milp`** solves no mixed-integer program, and its help page says so.
**`mblp`** and **`oslp`** contain no linear program. **`mrblp`** does no
likelihood-ratio pre-binning: the word “likelihood” appears only in
comments.

[`?ob_numerical_oslp`](https://evandeilton.github.io/OptimalBinningWoE/reference/ob_numerical_oslp.md)
describes `oslp` as greedy merging with results close to `mrblp`, and
does not recommend it when a globally optimal partition is required.

## Measured behavior

All algorithm/feature-type combinations that accept a binary target
(`jedi_mwoe` requires three or more classes) on the bundled German
Credit data, identical constraints:

``` r

run_all <- function(feature, type) {
  ids <- setdiff(alg$algorithm[alg[[type]]], "jedi_mwoe")
  out <- lapply(ids, function(a) {
    r <- try(suppressWarnings(suppressMessages(
      obwoe(gc_data, target = "target", feature = feature,
            algorithm = a, min_bins = 2, max_bins = 5))), silent = TRUE)
    if (inherits(r, "try-error") || r$summary$error) {
      data.frame(algorithm = a, bins = NA_integer_, total_iv = NA_real_)
    } else {
      data.frame(algorithm = a, bins = r$summary$n_bins,
                 total_iv = round(r$summary$total_iv, 4))
    }
  })
  do.call(rbind, out)
}
num_res <- run_all("duration", "numerical")
knitr::kable(num_res[order(-num_res$total_iv), ], row.names = FALSE,
             caption = "Numerical engines on `duration`")
```

| algorithm | bins | total_iv |
|:----------|-----:|---------:|
| ewb       |    5 |   0.2747 |
| oslp      |    5 |   0.2728 |
| ubsd      |    5 |   0.2680 |
| udt       |    4 |   0.2631 |
| sketch    |    4 |   0.2616 |
| lpdb      |    5 |   0.2609 |
| jedi      |    5 |   0.2567 |
| mblp      |    5 |   0.2537 |
| dmiv      |    5 |   0.2531 |
| dp        |    5 |   0.2531 |
| fetb      |    5 |   0.2531 |
| mob       |    5 |   0.2531 |
| bb        |    5 |   0.2531 |
| mrblp     |    5 |   0.2531 |
| cm        |    4 |   0.2481 |
| orbe      |    4 |   0.2481 |
| ir        |    5 |   0.2338 |
| kmb       |    4 |   0.2291 |
| mdlp      |    3 |   0.1910 |
| ldb       |    4 |   0.1811 |
| fast_mdlp |    2 |   0.1557 |

Numerical engines on `duration` {.table}

``` r

cat_res <- run_all("purpose", "categorical")
knitr::kable(cat_res[order(-cat_res$total_iv), ], row.names = FALSE,
             caption = "Categorical engines on `purpose`")
```

| algorithm | bins | total_iv |
|:----------|-----:|---------:|
| dmiv      |    5 |   0.1514 |
| jedi      |    5 |   0.1514 |
| mob       |    5 |   0.1514 |
| gmb       |    5 |   0.1514 |
| milp      |    5 |   0.1514 |
| dp        |    5 |   0.1507 |
| ivb       |    5 |   0.1507 |
| sblp      |    5 |   0.1507 |
| fetb      |    5 |   0.1505 |
| sketch    |    5 |   0.1495 |
| mba       |    5 |   0.1495 |
| sab       |    5 |   0.1495 |
| udt       |    5 |   0.1442 |
| swb       |    5 |   0.1442 |
| orbe      |    3 |   0.1411 |
| cm        |    2 |   0.1295 |

Categorical engines on `purpose` {.table}

Read those as a sanity check, not a ranking. IV measured on the same
data that produced the bins rewards more bins automatically, and one
variable cannot separate engines differing by thousandths. A defensible
comparison needs held-out data.

On the machine that built this document, the slowest numerical engine
(udt) binned a 100,000-row feature in 0.03 seconds.

## Known limitations

Collected so they are findable.

**Parameters accepted and not used.** `polynomial_degree` in `lpdb`;
`max_n_prebins` in `fast_mdlp`, numerical `sketch`, and categorical
`fetb` and `udt`; `max_iterations` in numerical `sketch` and categorical
`dp`, `sab` and `sblp`; `bin_cutoff` in `fast_mdlp`;
`initial_temperature`, `cooling_rate` and `adaptive_cooling` in `sab`.
Some of these are validated and then ignored. In numerical `cm`,
`chi_merge_threshold` is read but cannot change the result (see `cm`
above).

**`convergence_threshold` rarely acts.** `jedi`, `jedi_mwoe` and `ubsd`
stop an outer loop on a change in total IV. Many other engines accept it
without reading it: numerical `bb`, `dmiv`, `dp`, `ewb`, `fetb`, `ir`,
`kmb`, `ldb`, `lpdb`, `mblp`, `mdlp`, `mob`, `mrblp`, `oslp` and
`sketch`, and categorical `cm`, `dp`, `milp`, `sab` and `sblp`. In
categorical `ivb` it is read but cannot change the result.

**Levels beyond `max_n_prebins` in `ivb`.** When more levels survive the
rare-level merge than `max_n_prebins` allows, `ivb` **folds** the excess
into the smallest of the retained levels rather than dropping it
(`ensure_max_prebins()`), so every observation stays in the binning. The
levels that keep their own identity are the `max_n_prebins` most
frequent. With `bin_cutoff = 0.05` at most 20 levels can survive the
rare-level merge, so with the default `max_n_prebins = 20` the cap only
binds at a lower cutoff; the folded pool can then mix very different
event rates, and a larger `max_n_prebins` avoids it. `gmb` instead
merges adjacent levels in event-rate order, choosing the merge that
keeps the largest total IV, until `max_n_prebins` remain.

**`min_bins` against `bin_cutoff`.** In `ldb`, the rare-bin merge never
goes below `min_bins` (`merge_bins()`), so bins below `bin_cutoff`
survive once only `min_bins` bins are left, as when the pre-binning
already yields `min_bins` bins: with `set.seed(20260930)` and
`rnorm(1e5)` the only density minima found lie in the sparse tails, so
the default `min_bins = 3` gives bins of 5, 99,988 and 7 observations.
The numerical `cm` rare-bin pass goes the other way: it does not
re-check `min_bins` between the merges of one sweep and can end below it
(`merge_rare_bins()`).

**An empty cell has an unclamped WoE in numerical `jedi`.** The class
share of a bin without events is floored at $`10^{-10}`$ and the log
ratio is not clamped (`calculate_woe_iv()`), so such a bin gets an
engine WoE $`\ln(10^{-10}/q)`$, about $`-20`$ to $`-22`$ for class
shares of 5% to 30%, and an engine IV contribution of order one or more
that is an artifact of the floor, not predictive power. Most other
engines smooth the counts or clamp at $`\pm 20`$.
[`obwoe()`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
reports the common smoothed values and keeps these in `woe_engine` and
`iv_engine`.

**Multiclass monotonicity is not simultaneous.** In categorical
`jedi_mwoe`, `ensure_monotonic_order()` re-sorts by each class in turn
without re-checking earlier classes, so a later class’s sort can
reintroduce a violation in an earlier one.

## References

Ayer, M., Brunk, H. D., Ewing, G. M., Reid, W. T., & Silverman, E.
(1955). An empirical distribution function for sampling with incomplete
information. *Annals of Mathematical Statistics*, 26, 641–647.

Barlow, R. E., Bartholomew, D. J., Bremner, J. M., & Brunk, H. D.
(1972). *Statistical Inference Under Order Restrictions*. Wiley.

Best, M. J., & Chakravarti, N. (1990). Active set algorithms for
isotonic regression: a unifying framework. *Mathematical Programming*,
47, 425–439.

Cormode, G., & Muthukrishnan, S. (2005). An improved data stream
summary: the count-min sketch and its applications. *Journal of
Algorithms*, 55(1), 58–75.

Fayyad, U. M., & Irani, K. B. (1993). Multi-interval discretization of
continuous-valued attributes for classification learning. *IJCAI-93*,
1022–1027.

Fisher, R. A. (1922). On the interpretation of χ² from contingency
tables, and the calculation of P. *Journal of the Royal Statistical
Society*, 85(1), 87–94.

Good, I. J. (1950). *Probability and the Weighing of Evidence*. Charles
Griffin.

Good, I. J. (1985). Weight of evidence: a brief survey. In *Bayesian
Statistics 2*, 249–270. Elsevier.

Karnin, Z., Lang, K., & Liberty, E. (2016). Optimal quantile
approximation in streams. *FOCS 2016*, 71–78.

Kerber, R. (1992). ChiMerge: discretization of numeric attributes.
*AAAI-92*, 123–128.

Kullback, S., & Leibler, R. A. (1951). On information and sufficiency.
*Annals of Mathematical Statistics*, 22(1), 79–86.

Lin, J. (1991). Divergence measures based on the Shannon entropy. *IEEE
Transactions on Information Theory*, 37(1), 145–151.

Liu, H., & Setiono, R. (1995). Chi2: feature selection and
discretization of numeric attributes. *ICTAI-95*, 388–391.

Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE
Transactions on Information Theory*, 28(2), 129–137.

Navas-Palencia, G. (2020). Optimal binning: mathematical programming
formulation. arXiv:2001.08025.

Parzen, E. (1962). On estimation of a probability density function and
mode. *Annals of Mathematical Statistics*, 33(3), 1065–1076.

Rosenblatt, M. (1956). Remarks on some nonparametric estimates of a
density function. *Annals of Mathematical Statistics*, 27(3), 832–837.

Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing
Intelligent Credit Scoring*. Wiley.

Silverman, B. W. (1982). Algorithm AS 176: kernel density estimation
using the fast Fourier transform. *Journal of the Royal Statistical
Society, Series C*, 31(1), 93–99.

Silverman, B. W. (1986). *Density Estimation for Statistics and Data
Analysis*. Chapman & Hall.

Wand, M. P. (1994). Fast computation of multivariate kernel estimators.
*Journal of Computational and Graphical Statistics*, 3(4), 433–445.

Wrinch, D., & Jeffreys, H. (1921). On certain fundamental principles of
scientific inquiry. *Philosophical Magazine*, 42, 369–390.

Zeng, G. (2013). Metric divergence measures and information value in
credit scoring. *Journal of Mathematics*, 2013, article 848271.

Zeng, G. (2014). A necessary condition for a good binning algorithm in
credit scoring. *Applied Mathematical Sciences*, 8(65), 3229–3242.
