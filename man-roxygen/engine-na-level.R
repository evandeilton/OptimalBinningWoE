#' @section Missing values:
#' Missing values of \code{feature} become a level labeled \code{"NA"}, which
#' the engine can group with other levels, and a warning of class
#' \code{"obwoe_engine_na"} gives their number. \code{\link{obwoe}} calls the
#' engine on the non-missing rows and gives missing values a bin of their own.
