# ob_numerical_mob(), ob_numerical_mrblp() and ob_numerical_oslp(): choice of
# the trend and merging of the WoE violations.

engines <- list(mob = ob_numerical_mob, mrblp = ob_numerical_mrblp, oslp = ob_numerical_oslp)

# Data with the given events per distinct value, n_bin rows each.
events_to_data <- function(events, n_bin) {
  list(
    x = rep(seq_along(events), each = n_bin),
    y = unlist(lapply(events, function(e) rep(1:0, c(e, n_bin - e))))
  )
}

is_monotone <- function(w) !is.unsorted(w) || !is.unsorted(rev(w))

test_that("a rise survives when most of the WoE increments go down", {
  # Four of the five increments are negative, but the signal is one jump up.
  d <- events_to_data(c(20, 19, 18, 100, 99, 98), 200)
  for (a in names(engines)) {
    up <- engines[[a]](d$x, d$y, min_bins = 2)
    expect_identical(as.numeric(up$cutpoints), 3, info = a)
    expect_gt(diff(up$woe), 2)
    expect_true(up$converged, info = a)

    # The mirrored feature gives the mirrored partition.
    down <- engines[[a]](-d$x, d$y, min_bins = 2)
    expect_identical(as.numeric(down$cutpoints), -4, info = a)
    expect_equal(down$woe, rev(up$woe), info = a)
  }
})

test_that("a tie between the directions goes to the majority direction", {
  # A symmetric hump: both results have the same IV, up to rounding.
  d <- events_to_data(c(17, 27, 60, 83, 83, 60, 27, 17), 100)
  for (a in names(engines)) {
    expect_false(is.unsorted(engines[[a]](d$x, d$y)$woe), info = a)
  }
})

test_that("only the bins that break the order are merged", {
  # The third value breaks the rise; pooled with the second, the result is
  # below the first, so the first three are merged and the rest is kept.
  d <- events_to_data(c(50, 60, 10, 90, 120, 150), 200)
  for (a in names(engines)) {
    r <- engines[[a]](d$x, d$y, min_bins = 2, max_bins = 6)
    expect_identical(as.numeric(r$cutpoints), c(3, 4, 5), info = a)
    expect_false(is.unsorted(r$woe), info = a)
  }
})

test_that("a clear trend keeps its bins in both directions", {
  d <- events_to_data(c(20, 50, 80, 110), 200)
  for (a in names(engines)) {
    expect_identical(as.numeric(engines[[a]](d$x, d$y)$cutpoints), c(1, 2, 3), info = a)
    expect_identical(as.numeric(engines[[a]](-d$x, d$y)$cutpoints), c(-4, -3, -2), info = a)
  }
})

test_that("a monotone result is preferred when min_bins stops the merging", {
  # Toward a decrease the merging stops at min_bins before the WoE decreases.
  d <- events_to_data(c(60, 59, 20, 60, 100, 99), 200)
  for (a in names(engines)) {
    r <- engines[[a]](d$x, d$y, min_bins = 3)
    expect_gte(length(r$woe), 3)
    expect_false(is.unsorted(r$woe), info = a)
  }
})

test_that("the WoE is monotone whenever more than min_bins bins remain", {
  set.seed(31)
  for (i in 1:40) {
    x <- if (i %% 2) rnorm(400) else round(rnorm(400), 1)
    y <- rbinom(400, 1L, plogis(0.3 * x * (i %% 3) - 1))
    for (a in names(engines)) {
      r <- engines[[a]](x, y, min_bins = 2)
      expect_true(is_monotone(r$woe), info = a)
      expect_lte(length(r$woe), 5)
      expect_identical(sum(r$count), 400L, info = a)
    }
  }
})
