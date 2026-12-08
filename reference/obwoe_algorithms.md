# List Available Algorithms

Returns a data frame with the available binning algorithms and the
feature and target types each supports, optionally filtered by `type`.

## Usage

``` r
obwoe_algorithms(
  type = c("all", "numerical", "categorical", "universal", "numerical_only",
    "categorical_only", "multinomial")
)
```

## Arguments

- type:

  Which algorithms to list:

  `"all"`

  :   Every algorithm (default).

  `"numerical"`

  :   Algorithms that bin numerical features.

  `"categorical"`

  :   Algorithms that bin categorical features.

  `"universal"`

  :   Algorithms that bin both feature types.

  `"numerical_only"`

  :   Algorithms that bin numerical features only.

  `"categorical_only"`

  :   Algorithms that bin categorical features only.

  `"multinomial"`

  :   Algorithms that accept a target with three or more classes.

  The filter selects rows only; the columns are the same for every
  `type`. `"auto"` is an `algorithm` value of
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
  that resolves to one of the listed ids and is not listed itself.

## Value

A data frame with one row per algorithm id and the columns:

- `algorithm`:

  The id passed to `obwoe(algorithm = )`.

- `numerical`, `categorical`, `multinomial`:

  Logical: supported feature and target types.

- `mechanism_numerical`, `mechanism_categorical`:

  The search that decides the partition, `NA` when the feature type is
  unsupported: `"exact dynamic programming"`,
  `"exact Bayesian score maximization"`,
  `"recursive entropy partitioning"`, `"bottom-up MDL cost"`,
  `"statistical merging"` (chi-square or Fisher test),
  `"isotonic regression"`, `"density-based"` (kernel density cut
  points), `"distribution-based initialization"` (unsupervised initial
  bins, then supervised merging), `"divergence-driven merging"`,
  `"streaming summaries"` (sketch-based candidates) or
  `"greedy merging under an IV or WoE criterion"`. Several engines are
  named after methods they do not run; this column states what the code
  does.

- `exact_numerical`, `exact_categorical`:

  Logical, `NA` when the feature type is unsupported. `TRUE` when the
  engine finds, for each number of bins it considers, the best partition
  of its ordered pre-bins into contiguous groups under its own
  objective; the pre-bins themselves may come from a heuristic step.
  Categorical `dp`, `sblp` (at `alpha = 0.5`) and numerical `sketch`
  maximize the IV formula that
  [`obwoe`](https://evandeilton.github.io/OptimalBinningWoE/reference/obwoe.md)
  reports, over the bins they search (without the missing-value bin)
  and, in `dp` and `sketch`, with each WoE capped at \\\pm 20\\; `ivb`,
  `sab` and `orbe` use their own smoothing or score.

- `monotonic_control_numerical`, `monotonic_control_categorical`:

  The engine argument that `control.obwoe(monotonic_trend = )` sets,
  `NA` when the engine has none for that feature type (it then honors
  only `"engine"`).

## Examples

``` r
obwoe_algorithms()
#>    algorithm numerical categorical multinomial
#> 1         cm      TRUE        TRUE       FALSE
#> 2       dmiv      TRUE        TRUE       FALSE
#> 3         dp      TRUE        TRUE       FALSE
#> 4       fetb      TRUE        TRUE       FALSE
#> 5       jedi      TRUE        TRUE       FALSE
#> 6  jedi_mwoe      TRUE        TRUE        TRUE
#> 7        mob      TRUE        TRUE       FALSE
#> 8       orbe      TRUE        TRUE       FALSE
#> 9     sketch      TRUE        TRUE       FALSE
#> 10       udt      TRUE        TRUE       FALSE
#> 11       gmb     FALSE        TRUE       FALSE
#> 12       ivb     FALSE        TRUE       FALSE
#> 13       mba     FALSE        TRUE       FALSE
#> 14      milp     FALSE        TRUE       FALSE
#> 15       sab     FALSE        TRUE       FALSE
#> 16      sblp     FALSE        TRUE       FALSE
#> 17       swb     FALSE        TRUE       FALSE
#> 18        bb      TRUE       FALSE       FALSE
#> 19       ewb      TRUE       FALSE       FALSE
#> 20 fast_mdlp      TRUE       FALSE       FALSE
#> 21        ir      TRUE       FALSE       FALSE
#> 22       kmb      TRUE       FALSE       FALSE
#> 23       ldb      TRUE       FALSE       FALSE
#> 24      lpdb      TRUE       FALSE       FALSE
#> 25      mblp      TRUE       FALSE       FALSE
#> 26      mdlp      TRUE       FALSE       FALSE
#> 27     mrblp      TRUE       FALSE       FALSE
#> 28      oslp      TRUE       FALSE       FALSE
#> 29      ubsd      TRUE       FALSE       FALSE
#>                            mechanism_numerical
#> 1                          statistical merging
#> 2                    divergence-driven merging
#> 3  greedy merging under an IV or WoE criterion
#> 4                          statistical merging
#> 5  greedy merging under an IV or WoE criterion
#> 6  greedy merging under an IV or WoE criterion
#> 7  greedy merging under an IV or WoE criterion
#> 8            exact Bayesian score maximization
#> 9                    exact dynamic programming
#> 10              recursive entropy partitioning
#> 11                                        <NA>
#> 12                                        <NA>
#> 13                                        <NA>
#> 14                                        <NA>
#> 15                                        <NA>
#> 16                                        <NA>
#> 17                                        <NA>
#> 18 greedy merging under an IV or WoE criterion
#> 19           distribution-based initialization
#> 20              recursive entropy partitioning
#> 21                         isotonic regression
#> 22           distribution-based initialization
#> 23                               density-based
#> 24                               density-based
#> 25 greedy merging under an IV or WoE criterion
#> 26                          bottom-up MDL cost
#> 27 greedy merging under an IV or WoE criterion
#> 28 greedy merging under an IV or WoE criterion
#> 29           distribution-based initialization
#>                          mechanism_categorical exact_numerical
#> 1                          statistical merging           FALSE
#> 2                    divergence-driven merging           FALSE
#> 3                    exact dynamic programming           FALSE
#> 4                          statistical merging           FALSE
#> 5  greedy merging under an IV or WoE criterion           FALSE
#> 6  greedy merging under an IV or WoE criterion           FALSE
#> 7  greedy merging under an IV or WoE criterion           FALSE
#> 8            exact Bayesian score maximization            TRUE
#> 9                          streaming summaries            TRUE
#> 10                   divergence-driven merging           FALSE
#> 11 greedy merging under an IV or WoE criterion              NA
#> 12                   exact dynamic programming              NA
#> 13 greedy merging under an IV or WoE criterion              NA
#> 14 greedy merging under an IV or WoE criterion              NA
#> 15                   exact dynamic programming              NA
#> 16                   exact dynamic programming              NA
#> 17                   divergence-driven merging              NA
#> 18                                        <NA>           FALSE
#> 19                                        <NA>           FALSE
#> 20                                        <NA>           FALSE
#> 21                                        <NA>           FALSE
#> 22                                        <NA>           FALSE
#> 23                                        <NA>           FALSE
#> 24                                        <NA>           FALSE
#> 25                                        <NA>           FALSE
#> 26                                        <NA>           FALSE
#> 27                                        <NA>           FALSE
#> 28                                        <NA>           FALSE
#> 29                                        <NA>           FALSE
#>    exact_categorical monotonic_control_numerical monotonic_control_categorical
#> 1              FALSE                        <NA>                          <NA>
#> 2              FALSE                is_monotonic                          <NA>
#> 3               TRUE             monotonic_trend               monotonic_trend
#> 4              FALSE                        <NA>                          <NA>
#> 5              FALSE                        <NA>                          <NA>
#> 6              FALSE                        <NA>                          <NA>
#> 7              FALSE                        <NA>                          <NA>
#> 8               TRUE             monotonic_trend                          <NA>
#> 9              FALSE                   monotonic                          <NA>
#> 10             FALSE      monotonicity_direction                          <NA>
#> 11             FALSE                        <NA>                          <NA>
#> 12              TRUE                        <NA>                          <NA>
#> 13             FALSE                        <NA>                          <NA>
#> 14             FALSE                        <NA>                          <NA>
#> 15              TRUE                        <NA>                          <NA>
#> 16              TRUE                        <NA>                          <NA>
#> 17             FALSE                        <NA>                          <NA>
#> 18                NA                is_monotonic                          <NA>
#> 19                NA                is_monotonic                          <NA>
#> 20                NA          force_monotonicity                          <NA>
#> 21                NA           auto_monotonicity                          <NA>
#> 22                NA           enforce_monotonic                          <NA>
#> 23                NA           enforce_monotonic                          <NA>
#> 24                NA           enforce_monotonic                          <NA>
#> 25                NA   force_monotonic_direction                          <NA>
#> 26                NA                        <NA>                          <NA>
#> 27                NA                        <NA>                          <NA>
#> 28                NA                        <NA>                          <NA>
#> 29                NA                        <NA>                          <NA>

# Ids for a mixed set of numerical and categorical features
obwoe_algorithms(type = "universal")$algorithm
#>  [1] "cm"        "dmiv"      "dp"        "fetb"      "jedi"      "jedi_mwoe"
#>  [7] "mob"       "orbe"      "sketch"    "udt"      

# Ids to tune over for numerical features only
obwoe_algorithms(type = "numerical")$algorithm
#>  [1] "cm"        "dmiv"      "dp"        "fetb"      "jedi"      "jedi_mwoe"
#>  [7] "mob"       "orbe"      "sketch"    "udt"       "bb"        "ewb"      
#> [13] "fast_mdlp" "ir"        "kmb"       "ldb"       "lpdb"      "mblp"     
#> [19] "mdlp"      "mrblp"     "oslp"      "ubsd"     

# Engines whose search is exact for categorical features
alg <- obwoe_algorithms(type = "categorical")
alg$algorithm[alg$exact_categorical]
#> [1] "dp"   "orbe" "ivb"  "sab"  "sblp"
```
