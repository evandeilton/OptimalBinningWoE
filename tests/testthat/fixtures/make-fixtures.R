# Builds the reference fixtures used by test-fixtures.R. Run it with the
# OptimalBinningWoE 1.15.0 release installed, from the package root:
#   Rscript tests/testthat/fixtures/make-fixtures.R
# The ORBE entries and the numerical JEDI, MOB, MRBLP and OSLP entries are
# refitted at the end with the checkout's code.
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

# Objects fitted by 1.15.0 and what obwoe_apply() and obwoe_sql() returned for
# them, including missing values and unseen categories.
cd_na <- credit_data
cd_na$bad <- as.integer(cd_na$Status == "bad")
legacy_fits <- list(
  german = obwoe(gc[, c("duration", "purpose", "savings", "bad")], "bad"),
  income_jedi = obwoe(cd_na[, c("Income", "bad")], "bad", "Income",
    algorithm = "jedi"
  ),
  income_udt = obwoe(cd_na[, c("Income", "bad")], "bad", "Income",
    algorithm = "udt"
  ),
  home_dp = obwoe(cd_na[, c("Home", "bad")], "bad", "Home", algorithm = "dp")
)
score_gc <- gc[1:30, c("duration", "purpose", "savings")]
score_gc$duration[1:2] <- NA
score_gc$purpose[3:4] <- c(NA, "unseen level")
score_gc$savings[5] <- NA
score_cd <- cd_na[c(which(is.na(cd_na$Income))[1:5], which(is.na(cd_na$Home))[1:3], 1:20),
  c("Income", "Home")]
score_cd$Home <- as.character(score_cd$Home)
score_cd$Home[28] <- "unseen level"
legacy_data <- list(
  german = score_gc, income_jedi = score_cd, income_udt = score_cd,
  home_dp = score_cd
)
legacy <- list(fits = legacy_fits, data = legacy_data, apply = list(), sql = list())
for (nm in names(legacy_fits)) {
  legacy$apply[[nm]] <- obwoe_apply(legacy_data[[nm]], legacy_fits[[nm]],
    na_woe = -0.5
  )
  legacy$sql[[nm]] <- as.character(obwoe_sql(legacy_fits[[nm]],
    style = "case", comment = FALSE, na_value = -0.5
  ))
}
# A prepped step_obwoe() and what bake() returned for it.
step_train <- cd_na[1:1500, c("Income", "Home", "bad")]
step_train$bad <- factor(step_train$bad)
step_train$Home <- as.character(step_train$Home)
legacy$step <- recipes::prep(
  step_obwoe(recipes::recipe(bad ~ Income + Home, data = step_train),
    recipes::all_predictors(),
    outcome = "bad", algorithm = "jedi", na_woe = -0.5
  ),
  training = step_train, retain = FALSE
)
legacy$step_data <- score_cd
legacy$bake <- recipes::bake(legacy$step, new_data = score_cd)
saveRDS(legacy, "tests/testthat/fixtures/legacy-1.15.0.rds", version = 2)

# ORBE entries follow the engine defaults of the version in this checkout
# (criterion = "predictive", se_rule = 0) and are refitted with it loaded.
pkgload::load_all(".", quiet = TRUE)
for (nm in c("german", "credit_data")) {
  df <- if (nm == "german") gc else cd
  for (f in names(cutpoints[[nm]]$orbe)) {
    is_num <- is.numeric(df[[f]])
    ctrl <- if (is_num) control.obwoe() else control.obwoe(min_level_count = 0)
    fit <- suppressWarnings(obwoe(df[, c(f, "bad")], "bad", f,
      algorithm = "orbe", control = ctrl
    ))
    cutpoints[[nm]]$orbe[[f]] <- partition_of(fit$results[[f]], is_num)
  }
}
for (f in names(engine_calls$ob_numerical_orbe)) {
  engine_calls$ob_numerical_orbe[[f]] <- ob_numerical_orbe(gc[[f]], gc$bad)
}
for (f in names(engine_calls$ob_categorical_orbe)) {
  engine_calls$ob_categorical_orbe[[f]] <- ob_categorical_orbe(gc[[f]], gc$bad)
}

# So do the numerical engines that choose the trend by trying both.
two_way <- c("jedi", "mob", "mrblp", "oslp")
for (nm in c("german", "credit_data")) {
  df <- if (nm == "german") gc else cd
  for (a in two_way) {
    for (f in names(cutpoints[[nm]][[a]])) {
      if (!is.numeric(df[[f]])) next
      fit <- suppressWarnings(obwoe(df[, c(f, "bad")], "bad", f, algorithm = a))
      cutpoints[[nm]][[a]][[f]] <- partition_of(fit$results[[f]], TRUE)
    }
  }
}
for (fn in paste0("ob_numerical_", two_way)) {
  for (f in names(engine_calls[[fn]])) {
    engine_calls[[fn]][[f]] <- get(fn)(gc[[f]], gc$bad)
  }
}
saveRDS(cutpoints, "tests/testthat/fixtures/cutpoints-1.15.0.rds", version = 2)
saveRDS(engine_calls, "tests/testthat/fixtures/engines-1.15.0.rds", version = 2)
