#' @section Missing values:
#' Rows whose \code{feature} is \code{NA} or \code{NaN} are placed in a bin of
#' their own, labeled \code{"NA"}, and a warning of class
#' \code{"obwoe_engine_na"} gives their number. \code{\link{obwoe}} calls the
#' engine on the non-missing rows and adds its own missing-value bin.
