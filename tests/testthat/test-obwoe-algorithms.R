# Mechanism metadata of obwoe_algorithms() and the engine help pages.

mechanism_vocabulary <- c(
  "exact dynamic programming", "exact Bayesian score maximization",
  "recursive entropy partitioning", "bottom-up MDL cost",
  "statistical merging", "isotonic regression", "density-based",
  "distribution-based initialization", "divergence-driven merging",
  "streaming summaries", "greedy merging under an IV or WoE criterion"
)

test_that("obwoe_algorithms() lists 29 ids with the mechanism columns", {
  al <- obwoe_algorithms()
  expect_identical(nrow(al), 29L)
  expect_identical(sum(al$numerical), 22L)
  expect_identical(sum(al$categorical), 17L)
  expect_identical(names(al), c(
    "algorithm", "numerical", "categorical", "multinomial",
    "mechanism_numerical", "mechanism_categorical",
    "exact_numerical", "exact_categorical",
    "monotonic_control_numerical", "monotonic_control_categorical"
  ))
  expect_type(al$mechanism_numerical, "character")
  expect_type(al$mechanism_categorical, "character")
  expect_type(al$exact_numerical, "logical")
  expect_type(al$exact_categorical, "logical")
  expect_type(al$monotonic_control_numerical, "character")
  expect_type(al$monotonic_control_categorical, "character")
})

test_that("mechanism and exactness are NA exactly where the type is unsupported", {
  al <- obwoe_algorithms()
  for (ty in c("numerical", "categorical")) {
    mech <- al[[paste0("mechanism_", ty)]]
    ex <- al[[paste0("exact_", ty)]]
    expect_identical(is.na(mech), !al[[ty]])
    expect_identical(is.na(ex), !al[[ty]])
    expect_true(all(mech[al[[ty]]] %in% mechanism_vocabulary))
    # An exact search is one of the two exact mechanisms, and vice versa.
    expect_identical(
      ex[al[[ty]]],
      grepl("^exact ", mech[al[[ty]]])
    )
  }
})

test_that("exact searches are the engines whose code solves a DP", {
  al <- obwoe_algorithms()
  expect_identical(
    sort(al$algorithm[al$exact_categorical %in% TRUE]),
    c("dp", "ivb", "orbe", "sab", "sblp")
  )
  expect_identical(
    sort(al$algorithm[al$exact_numerical %in% TRUE]),
    c("orbe", "sketch")
  )
  # Engines named after exact methods that they do not run
  row <- function(a) al[al$algorithm == a, ]
  expect_false(row("bb")$exact_numerical)
  expect_false(row("dp")$exact_numerical)
  expect_false(row("mblp")$exact_numerical)
  expect_false(row("oslp")$exact_numerical)
  expect_false(row("milp")$exact_categorical)
  expect_identical(row("orbe")$mechanism_numerical, "exact Bayesian score maximization")
  expect_identical(row("sab")$mechanism_categorical, "exact dynamic programming")
  expect_identical(row("kmb")$mechanism_numerical, "distribution-based initialization")
})

test_that("monotonic_control_* match the engine formals and the shape map", {
  al <- obwoe_algorithms()
  map <- OptimalBinningWoE:::.ob_monotonic_map()
  for (ty in c("numerical", "categorical")) {
    ctl <- al[[paste0("monotonic_control_", ty)]]
    for (i in seq_len(nrow(al))) {
      a <- al$algorithm[i]
      entry <- map[[ty]][[a]]
      if (!al[[ty]][i]) {
        expect_true(is.na(ctl[i]), info = paste(ty, a))
        next
      }
      fn <- OptimalBinningWoE:::.ob_engine_function(a, ty)
      expect_true(is.function(fn), info = paste(ty, a))
      if (is.null(entry)) {
        expect_true(is.na(ctl[i]), info = paste(ty, a))
      } else {
        expect_identical(ctl[i], entry$argument, info = paste(ty, a))
        expect_true(ctl[i] %in% names(formals(fn)), info = paste(ty, a))
      }
    }
  }
  # Every map entry belongs to a supported type of a listed algorithm
  for (ty in names(map)) {
    expect_true(all(names(map[[ty]]) %in% al$algorithm[al[[ty]]]))
  }
  expect_identical(
    al$monotonic_control_categorical[al$algorithm == "dp"], "monotonic_trend"
  )
  expect_true(is.na(al$monotonic_control_categorical[al$algorithm == "orbe"]))
})

test_that("engine help titles claim only the mechanism the code runs", {
  rd_dir <- testthat::test_path("..", "..", "man")
  skip_if_not(dir.exists(rd_dir), "Rd sources not available")
  al <- obwoe_algorithms()

  rd_section <- function(rd, tag) {
    sec <- rd[vapply(rd, function(x) identical(attr(x, "Rd_tag"), tag), TRUE)]
    paste(unlist(sec), collapse = " ")
  }
  never <- "branch[- ]and[- ]bound|mixed[- ]integer|linear program|global(ly)? optim|k-means"
  exact_words <- "\\bexact\\b(?!\\s+test)|dynamic programming"

  n_checked <- 0L
  for (ty in c("numerical", "categorical")) {
    for (a in al$algorithm[al[[ty]]]) {
      f <- file.path(rd_dir, sprintf("ob_%s_%s.Rd", ty, a))
      expect_true(file.exists(f), info = f)
      rd <- tools::parse_Rd(f)
      title <- tolower(gsub("\\s+", " ", rd_section(rd, "\\title")))
      desc <- tolower(gsub("\\s+", " ", rd_section(rd, "\\description")))
      exact <- al[[paste0("exact_", ty)]][al$algorithm == a]
      expect_false(grepl(never, title), info = paste(f, title))
      if (!exact) {
        expect_false(grepl(exact_words, title, perl = TRUE), info = paste(f, title))
        expect_false(grepl("global(ly)? optim", desc), info = f)
      }
      n_checked <- n_checked + 1L
    }
  }
  expect_identical(n_checked, 39L)
})
