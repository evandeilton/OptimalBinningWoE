#' @section Missing values:
#' Missing values of \code{feature} (\code{NA}, and the level \code{"NA"},
#' with a warning of class \code{"obwoe_literal_na"}) always get a bin of
#' their own, whatever their number, labeled \code{"NA"}, placed last and
#' flagged by \code{is_na_bin}; it is never merged with another bin. The
#' engine groups the levels of the other rows, so the other bins are those
#' of the non-missing rows. With that bin present, \code{woe}, \code{iv} and
#' \code{total_iv} of every bin are computed over all rows by the formula of
#' \code{\link{obwoe}} (smoothing 0.5, the missing-value bin counted among the
#' bins; one class against the rest for a multinomial target), the engine's
#' own values are kept in \code{woe_engine}, \code{iv_engine} and
#' \code{total_iv_engine}, and other per-bin fields are \code{NA} for that
#' bin. An engine that reports no \code{total_iv}
#' (\code{ob_categorical_fetb}) gains one, and its \code{total_iv_engine} is
#' the sum of \code{iv_engine}. The engine's scalar summaries, such as
#' \code{total_divergence}, \code{total_iv_corrected} and \code{log_score},
#' describe the non-missing rows only, while \code{total_iv} covers all rows.
#' Without missing values the output is the engine's. A feature whose values
#' are all missing, or whose non-missing rows lack a target class, is an
#' error, as is a single non-missing level for \code{ob_categorical_cm},
#' \code{ob_categorical_dmiv} and \code{ob_categorical_ivb}, which need two.
