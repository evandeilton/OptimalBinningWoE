# ob_numerical_jedi(): choice between an increasing and a decreasing trend.

# Data with the given events per distinct value, n_bin rows each.
events_to_data <- function(events, n_bin) {
  list(
    x = rep(seq_along(events), each = n_bin),
    y = unlist(lapply(events, function(e) rep(1:0, c(e, n_bin - e))))
  )
}

test_that("a rise survives when most of the WoE increments go down", {
  # Four of the five increments are negative, but the signal is one jump up.
  d <- events_to_data(c(20, 19, 18, 100, 99, 98), 200)
  up <- ob_numerical_jedi(d$x, d$y, min_bins = 2)
  expect_identical(as.numeric(up$cutpoints), 3)
  expect_gt(diff(up$woe), 2)
  expect_true(up$converged)

  # The mirrored feature gives the mirrored partition.
  down <- ob_numerical_jedi(-d$x, d$y, min_bins = 2)
  expect_identical(as.numeric(down$cutpoints), -4)
  expect_equal(down$woe, rev(up$woe))
})

test_that("a clear trend keeps its bins in both directions", {
  d <- events_to_data(c(20, 50, 80, 110), 200)
  expect_identical(as.numeric(ob_numerical_jedi(d$x, d$y)$cutpoints), c(1, 2, 3))
  expect_identical(as.numeric(ob_numerical_jedi(-d$x, d$y)$cutpoints), c(-4, -3, -2))
})

test_that("a monotone result is preferred when min_bins stops the merging", {
  # Toward a decrease the merging stops at min_bins before the WoE decreases.
  d <- events_to_data(c(60, 59, 20, 60, 100, 99), 200)
  r <- ob_numerical_jedi(d$x, d$y, min_bins = 3)
  expect_gte(length(r$woe), 3)
  expect_false(is.unsorted(r$woe))

  # Neither direction is reached, but one of the results is monotone.
  d <- events_to_data(c(115, 115, 117, 109, 110), 120)
  r <- ob_numerical_jedi(d$x, d$y, min_bins = 3)
  expect_length(r$woe, 3)
  expect_false(is.unsorted(rev(r$woe)))
})

test_that("the WoE is monotone whenever more than min_bins bins remain", {
  set.seed(31)
  for (i in 1:60) {
    x <- if (i %% 2) rnorm(400) else round(rnorm(400), 1)
    y <- rbinom(400, 1L, plogis(0.3 * x * (i %% 3) - 1))
    r <- ob_numerical_jedi(x, y, min_bins = 2)
    d <- diff(r$woe)
    expect_true(all(d >= 0) || all(d <= 0))
    expect_lte(length(r$woe), 5)
    expect_identical(sum(r$count), 400L)
  }
})
