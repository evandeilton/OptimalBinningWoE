#' @section Missing values:
#' Rows whose \code{feature} is \code{NA} or \code{NaN} are dropped before
#' binning, so the bins and counts cover the other rows only, and a warning of
#' class \code{"obwoe_engine_na"} gives their number. \code{\link{obwoe}}
#' calls the engine on the non-missing rows and gives missing values a bin of
#' their own.
