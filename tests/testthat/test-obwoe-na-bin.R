# Arquivo pesado: roda no CI e localmente (NOT_CRAN=true), mas não no CRAN,
# para manter o check do CRAN abaixo de 10 minutos no Windows.
skip_on_cran()

# obwoe() gives missing values a bin of their own, whatever its size, with
# WoE and IV estimated by the package formula and never merged.

# credit_data with the factor target Status (event level "good").
nab_cd <- function() {
  data(credit_data, package = "modeldata", envir = environment())
  credit_data
}

# Package formula over all J bins: a = 0.5, p = (b + a) / (B + aJ),
# q = (g + a) / (G + aJ), WoE = log(p / q), IV = (p - q) WoE.
nab_formula <- function(b, g, a = 0.5) {
  J <- length(b)
  p <- (b + a) / (sum(b) + a * J)
  q <- (g + a) / (sum(g) + a * J)
  list(woe = log(p / q), iv = (p - q) * log(p / q))
}

# Fit quietly; engine diagnostics are not under test here.
nab_fit <- function(df, target, features, ...) {
  set.seed(1)
  suppressMessages(suppressWarnings(obwoe(df[, c(features, target)], target,
    features, ...
  )))
}

# Checks the NA bin of one fitted binary feature against the data.
nab_check <- function(r, x, ev, info) {
  miss <- is.na(x) | (is.character(x) | is.factor(x)) & as.character(x) %in% "NA"
  J <- length(r$bin)
  expect_identical(r$is_na_bin, c(rep(FALSE, J - 1L), TRUE), info = info)
  expect_identical(r$bin[J], "NA", info = info)
  expect_equal(r$count[J], sum(miss), info = info)
  expect_equal(r$count_pos[J], sum(ev[miss]), info = info)
  expect_equal(r$count_neg[J], sum(!ev[miss]), info = info)
  # No other bin holds a missing value.
  parts <- strsplit(r$bin[-J], "%;%", fixed = TRUE)
  expect_false(any(vapply(parts, function(p) "NA" %in% p, TRUE)), info = info)
  f <- nab_formula(r$count_pos, r$count_neg)
  expect_equal(r$woe, f$woe, tolerance = 1e-12, info = info)
  expect_equal(r$iv, f$iv, tolerance = 1e-12, info = info)
  expect_equal(r$total_iv, sum(r$iv), tolerance = 1e-12, info = info)
  expect_true(is.finite(r$woe[J]), info = info)
}

test_that("every binary algorithm gives each feature with NA its own estimated bin", {
  skip_if_not_installed("modeldata")
  skip_on_cran()
  d <- nab_cd()
  ev <- d$Status == "good"
  num <- c("Income", "Assets", "Debt")
  cat <- c("Home", "Marital", "Job")
  al <- obwoe_algorithms()
  al <- al[!al$multinomial, ]
  expect_identical(nrow(al), 28L)
  for (i in seq_len(nrow(al))) {
    a <- al$algorithm[i]
    feats <- c(if (al$numerical[i]) num, if (al$categorical[i]) cat)
    fit <- nab_fit(d, "Status", feats, algorithm = a)
    for (f in feats) {
      r <- fit$results[[f]]
      lab <- paste(a, f)
      expect_null(r$error, label = lab)
      nab_check(r, d[[f]], ev, lab)
      # n_empty_cells counts every bin with an empty cell, the NA bin too.
      s <- fit$summary[fit$summary$feature == f, ]
      expect_identical(s$n_empty_cells,
        as.integer(sum(r$count_pos == 0 | r$count_neg == 0)),
        info = lab
      )
    }
  }
})

test_that("jedi on credit_data reports the estimated WoE of small NA bins", {
  skip_if_not_installed("modeldata")
  d <- nab_cd()
  fit <- nab_fit(d, "Status", c("Job", "Debt", "Income"), algorithm = "jedi")
  job <- fit$results$Job
  J <- length(job$bin)
  expect_equal(c(job$count[J], job$count_pos[J], job$count_neg[J]), c(2, 0, 2))
  expect_equal(job$woe[J], -2.545, tolerance = 1e-3)
  expect_true(job$iv[J] > 0)
  debt <- fit$results$Debt
  J <- length(debt$bin)
  expect_equal(debt$count[J], 18)
  expect_equal(debt$woe[J], -1.834, tolerance = 1e-3)
  inc <- fit$results$Income
  expect_equal(inc$woe[length(inc$bin)], -1.2144, tolerance = 1e-4)
  expect_equal(fit$summary$total_iv[fit$summary$feature == "Income"], 0.3920,
    tolerance = 1e-4
  )
  # The 2-row Job NA bin has no event, so it is an empty cell.
  expect_true(fit$summary$n_empty_cells[fit$summary$feature == "Job"] >= 1L)
})

test_that("the multinomial engine gives the NA bin one-vs-rest WoE per class", {
  skip_if_not_installed("modeldata")
  d <- nab_cd()
  d$y3 <- ifelse(d$Status == "bad", 2L, ifelse(d$Records == "yes", 1L, 0L))
  feats <- c("Income", "Debt", "Home", "Job")
  fit <- nab_fit(d, "y3", feats, algorithm = "jedi_mwoe")
  for (f in feats) {
    r <- fit$results[[f]]
    J <- length(r$bin)
    miss <- is.na(d[[f]])
    expect_identical(r$bin[J], "NA", info = f)
    expect_identical(r$is_na_bin, c(rep(FALSE, J - 1L), TRUE), info = f)
    expect_equal(sum(r$count[J]), sum(miss), info = f)
    cc <- as.matrix(r$class_counts)
    expect_equal(unname(cc[J, ]), tabulate(d$y3[miss] + 1L, 3), info = f)
    for (k in 1:3) {
      fk <- nab_formula(cc[, k], rowSums(cc) - cc[, k])
      expect_equal(unname(r$woe[, k]), fk$woe, tolerance = 1e-12, info = f)
      expect_equal(unname(r$iv[, k]), fk$iv, tolerance = 1e-12, info = f)
    }
    expect_equal(r$total_iv, sum(r$iv), tolerance = 1e-12, info = f)
  }
})

test_that("NA bins of one and two rows are estimated and kept apart", {
  skip_if_not_installed("modeldata")
  d <- nab_cd()
  d <- d[stats::complete.cases(d[, c("Income", "Home")]), ]
  ev <- d$Status == "good"
  al <- obwoe_algorithms()
  al <- al[!al$multinomial, ]
  for (n_na in 1:2) {
    dd <- d
    dd$Income[seq_len(n_na)] <- NA
    dd$Home[seq_len(n_na)] <- NA
    for (i in seq_len(nrow(al))) {
      a <- al$algorithm[i]
      feats <- c(if (al$numerical[i]) "Income", if (al$categorical[i]) "Home")
      fit <- nab_fit(dd, "Status", feats, algorithm = a)
      for (f in feats) {
        lab <- paste(a, f, n_na)
        r <- fit$results[[f]]
        nab_check(r, dd[[f]], ev, lab)
        expect_equal(r$count[length(r$bin)], n_na, info = lab)
      }
    }
  }
})

test_that("the NA bin follows the special-value bins and both are estimated", {
  skip_if_not_installed("modeldata")
  d <- nab_cd()
  ev <- d$Status == "good"
  for (a in c("jedi", "mob", "cm", "udt")) {
    fit <- nab_fit(d, "Status", "Assets",
      algorithm = a, control = control.obwoe(special_values = 0)
    )
    r <- fit$results$Assets
    J <- length(r$bin)
    expect_identical(r$bin[(J - 1L):J], c("special:0", "NA"), info = a)
    expect_identical(r$is_special_bin, c(rep(FALSE, J - 2L), TRUE, FALSE), info = a)
    zero <- !is.na(d$Assets) & d$Assets == 0
    expect_equal(r$count[J - 1L], sum(zero), info = a)
    expect_equal(r$count_pos[J - 1L], sum(ev[zero]), info = a)
    nab_check(r, d$Assets, ev, a)
  }
})

test_that("enforce_constraints never merges the NA bin", {
  skip_if_not_installed("modeldata")
  d <- nab_cd()
  ev <- d$Status == "good"
  feats <- c("Job", "Debt", "Income", "Home")
  for (a in c("jedi", "mob", "dp")) {
    fit <- nab_fit(d, "Status", feats,
      algorithm = a,
      control = control.obwoe(enforce_constraints = TRUE, bin_cutoff = 0.1)
    )
    for (f in feats) {
      r <- fit$results[[f]]
      lab <- paste(a, f)
      nab_check(r, d[[f]], ev, lab)
      expect_false(r$below_cutoff[length(r$bin)], info = lab)
    }
  }
  # Job keeps its 2-row NA bin while a small level bin is merged away.
  job <- nab_fit(d, "Status", "Job",
    algorithm = "jedi",
    control = control.obwoe(enforce_constraints = TRUE, bin_cutoff = 0.1)
  )
  expect_true(job$summary$n_post_merges >= 1L)
  expect_equal(job$results$Job$count[length(job$results$Job$bin)], 2)
})

test_that("rare-level pooling leaves the NA bin apart", {
  skip_if_not_installed("modeldata")
  d <- nab_cd()
  ev <- d$Status == "good"
  for (a in c("jedi", "mob", "udt")) {
    fit <- nab_fit(d, "Status", c("Home", "Marital"),
      algorithm = a, control = control.obwoe(min_level_count = 400)
    )
    for (f in c("Home", "Marital")) {
      r <- fit$results[[f]]
      lab <- paste(a, f)
      expect_true(length(r$pooled_levels) > 0, info = lab)
      expect_false("NA" %in% r$pooled_levels, info = lab)
      nab_check(r, d[[f]], ev, lab)
    }
  }
})

test_that("an NA bin with an empty cell does not fail constraints_met", {
  x <- c(rep(1:4, each = 50), NA, NA, NA)
  y <- c(rep(c(0, 1, 0, 1, 1, 0, 1, 1), 25), 1, 1, 1)
  fit <- nab_fit(data.frame(x = x, y = y), "y", "x",
    algorithm = "ewb", min_bins = 2, max_bins = 4
  )
  r <- fit$results$x
  J <- length(r$bin)
  expect_equal(c(r$count[J], r$count_pos[J], r$count_neg[J]), c(3, 3, 0))
  expect_identical(fit$summary$n_empty_cells, 1L)
  expect_true(fit$summary$constraints_met)
  f <- nab_formula(r$count_pos, r$count_neg)
  expect_equal(r$woe, f$woe, tolerance = 1e-12)
})

test_that("a -999 code declared in special_values gets its own bin", {
  skip_if_not_installed("modeldata")
  d <- nab_cd()
  ev <- d$Status == "good"
  miss <- is.na(d$Income)
  na_fit <- nab_fit(d, "Status", "Income", algorithm = "jedi")$results$Income
  coded <- d
  coded$Income[miss] <- -999
  sp <- nab_fit(coded, "Status", "Income",
    algorithm = "jedi", control = control.obwoe(special_values = -999)
  )$results$Income
  J <- length(sp$bin)
  expect_identical(sp$bin[J], "special:-999")
  expect_identical(sp$is_special_bin[J], TRUE)
  expect_equal(sp$count[J], sum(miss))
  expect_equal(sp$count_pos[J], sum(ev[miss]))
  # Same rows, same J: the same WoE as the NA bin.
  expect_identical(sp$cutpoints, na_fit$cutpoints)
  expect_equal(sp$woe[J], na_fit$woe[length(na_fit$bin)], tolerance = 1e-12)
  # Undeclared, the code is an ordinary value in the lowest bin.
  plain <- nab_fit(coded, "Status", "Income", algorithm = "jedi")
  sc <- obwoe_apply(coded[miss, , drop = FALSE], plain)
  expect_true(all(sc$Income_bin == plain$results$Income$bin[1]))
  expect_false(any(plain$results$Income$is_na_bin))
  expect_true(plain$results$Income$count[1] > sum(miss))
})
