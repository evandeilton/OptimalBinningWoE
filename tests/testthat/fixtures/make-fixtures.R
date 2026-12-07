# Builds the reference fixtures used by test-fixtures.R. Run it with the
# OptimalBinningWoE 1.15.0 release installed, from the package root:
#   Rscript tests/testthat/fixtures/make-fixtures.R
library(OptimalBinningWoE)
stopifnot(packageVersion("OptimalBinningWoE") == "1.15.0")

gc <- read.csv(gzfile(system.file("extdata", "germancredit.csv.gz",
  package = "OptimalBinningWoE"
)))
gc$bad <- 1L - gc$credit_risk
gc$credit_risk <- NULL
data(credit_data, package = "modeldata")
cd <- stats::na.omit(credit_data)
cd$bad <- as.integer(cd$Status == "bad")
cd$Status <- NULL
for (v in names(cd)) if (is.factor(cd[[v]])) cd[[v]] <- as.character(cd[[v]])

algos <- obwoe_algorithms()
algos <- algos[!algos$multinomial, ]

# Partition of one feature: numeric cut points, or sorted level sets per bin.
partition_of <- function(res, is_num, sep = "%;%") {
  if (is_num) {
    return(as.numeric(res$cutpoints))
  }
  lapply(strsplit(as.character(res$bin), sep, fixed = TRUE), sort)
}

cutpoints_of <- function(df) {
  feats <- setdiff(names(df), "bad")
  out <- list()
  for (a in algos$algorithm) {
    for (f in feats) {
      is_num <- is.numeric(df[[f]])
      ok <- if (is_num) algos$numerical[algos$algorithm == a] else
        algos$categorical[algos$algorithm == a]
      if (!ok) next
      fit <- suppressWarnings(obwoe(df[, c(f, "bad")], "bad", f, algorithm = a))
      res <- fit$results[[f]]
      if (isTRUE(res$error)) next
      out[[a]][[f]] <- partition_of(res, is_num)
    }
  }
  out
}

set.seed(1)
cutpoints <- list(german = cutpoints_of(gc), credit_data = cutpoints_of(cd))

# Full outputs of the exported engine functions at their defaults.
engine_calls <- list()
num_fns <- grep("^ob_numerical_", ls("package:OptimalBinningWoE"), value = TRUE)
cat_fns <- grep("^ob_categorical_", ls("package:OptimalBinningWoE"), value = TRUE)
for (fn in num_fns) {
  for (f in c("duration", "amount", "age")) {
    args <- list(feature = gc[[f]], target = gc$bad)
    if (grepl("dmiv", fn)) args$bin_method <- "woe1"
    engine_calls[[fn]][[f]] <- suppressWarnings(do.call(fn, args))
  }
}
for (fn in cat_fns) {
  for (f in c("credit_history", "purpose", "savings")) {
    args <- list(feature = gc[[f]], target = gc$bad)
    if (grepl("dmiv", fn)) args$bin_method <- "woe1"
    engine_calls[[fn]][[f]] <- suppressWarnings(do.call(fn, args))
  }
}

saveRDS(cutpoints, "tests/testthat/fixtures/cutpoints-1.15.0.rds", version = 2)
saveRDS(engine_calls, "tests/testthat/fixtures/engines-1.15.0.rds", version = 2)
