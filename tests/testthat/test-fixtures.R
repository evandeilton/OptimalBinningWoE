# Partitions and engine outputs must match the reference values produced by
# OptimalBinningWoE 1.15.0, and by this version for ORBE and numerical JEDI,
# MOB, MRBLP and OSLP (built by fixtures/make-fixtures.R). The reporting layer
# of obwoe() may recompute WoE and IV, but never the partition.
# Counts, labels and level sets must be identical; doubles are compared to a
# relative 1e-12, since math libraries differ in the last bits across platforms.
fixture_tol <- 1e-12

# Engine output against its reference: the same names and types, identical
# integer, logical and character fields, doubles to fixture_tol.
expect_fixture_equal <- function(out, ref, info = NULL) {
  expect_identical(names(out), names(ref), info = info)
  for (k in names(ref)) {
    if (is.double(ref[[k]]) && is.double(out[[k]])) {
      expect_equal(out[[k]], ref[[k]], tolerance = fixture_tol, info = paste(info, k))
    } else {
      expect_identical(out[[k]], ref[[k]], info = paste(info, k))
    }
  }
}

fixture_path <- function(name) testthat::test_path("fixtures", name)

fixture_german <- function() {
  gc <- german_credit()
  gc$bad <- gc$target
  gc$target <- NULL
  gc
}

fixture_credit_data <- function() {
  data(credit_data, package = "modeldata", envir = environment())
  cd <- stats::na.omit(credit_data)
  cd$bad <- as.integer(cd$Status == "bad")
  cd$Status <- NULL
  for (v in names(cd)) if (is.factor(cd[[v]])) cd[[v]] <- as.character(cd[[v]])
  cd
}

# Partition of one fitted feature: cut points, or sorted level sets per bin.
fixture_partition <- function(res, is_num, sep = "%;%") {
  if (is_num) {
    return(as.numeric(res$cutpoints))
  }
  lapply(strsplit(as.character(res$bin), sep, fixed = TRUE), sort)
}

check_partitions <- function(df, reference) {
  for (a in names(reference)) {
    for (f in names(reference[[a]])) {
      is_num <- is.numeric(df[[f]])
      ctrl <- if (is_num) control.obwoe() else control.obwoe(min_level_count = 0)
      fit <- suppressWarnings(suppressMessages(
        obwoe(df[, c(f, "bad")], "bad", f, algorithm = a, control = ctrl)
      ))
      res <- fit$results[[f]]
      expect_false(isTRUE(res$error), info = paste(a, f))
      if (is_num) {
        expect_equal(fixture_partition(res, is_num), reference[[a]][[f]],
          tolerance = fixture_tol, info = paste(a, f)
        )
      } else {
        expect_identical(fixture_partition(res, is_num), reference[[a]][[f]],
          info = paste(a, f)
        )
      }
    }
  }
}

test_that("obwoe() partitions on German credit match the reference", {
  skip_on_cran()
  skip_if_no_german()
  ref <- readRDS(fixture_path("cutpoints-1.15.0.rds"))
  check_partitions(fixture_german(), ref$german)
})

test_that("obwoe() partitions on complete credit_data rows match the reference", {
  skip_on_cran()
  skip_if_not_installed("modeldata")
  ref <- readRDS(fixture_path("cutpoints-1.15.0.rds"))
  check_partitions(fixture_credit_data(), ref$credit_data)
})

test_that("exported engine functions return the reference output", {
  skip_on_cran()
  skip_if_no_german()
  gc <- fixture_german()
  ref <- readRDS(fixture_path("engines-1.15.0.rds"))
  for (fn in names(ref)) {
    for (f in names(ref[[fn]])) {
      args <- list(feature = gc[[f]], target = gc$bad)
      if (grepl("dmiv", fn)) args$bin_method <- "woe1"
      out <- suppressWarnings(do.call(fn, args))
      expect_fixture_equal(out, ref[[fn]][[f]], info = paste(fn, f))
    }
  }
})

test_that("ORBE engine output is unchanged", {
  skip_on_cran()
  skip_if_no_german()
  gc <- fixture_german()
  ref <- readRDS(fixture_path("engines-1.15.0.rds"))
  expect_fixture_equal(ob_numerical_orbe(gc$duration, gc$bad),
                       ref$ob_numerical_orbe$duration)
  expect_fixture_equal(ob_categorical_orbe(gc$purpose, gc$bad),
                       ref$ob_categorical_orbe$purpose)
})
