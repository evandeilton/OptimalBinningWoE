# CRAN Submission Comments — OptimalBinningWoE 1.16.0

## Summary

This release follows 1.15.0 closely because it corrects reported results:
`obwoe()` and every function that reads a fit report WoE and IV with one
convention for all algorithms, missing values get a bin of their own and are
scored with it, and the SQL of `obwoe_sql()` is corrected for DuckDB,
BigQuery, Oracle, SQLite, Hive and SQL Server. The cut points and level groups
the engines find are unchanged on complete data without rare levels. Details
are in `NEWS.md`.

---

## R CMD check results

0 errors | 0 warnings | 2 notes

* "Days since last update: 1": see the summary above.
* "Skipping checking HTML validation: no command 'tidy' found": HTML Tidy is
  not installed on the local machine.

---

## Test environments

* **Local**: Ubuntu 26.04.1 LTS, x86_64-pc-linux-gnu, R 4.6.1,
  `R CMD check --as-cran`.

---

## Dependencies

New Suggests: `DBI`, `duckdb`, `RSQLite` and `modeldata`, used only in
tests and in one vignette, and only when installed.

---

## Downstream dependencies

One reverse dependency on CRAN: `scorecraft` (Imports), by the same maintainer.
Four of its test expectations fail with 1.16.0: three check that its own
recomputation matches the WoE, IV and bin labels `obwoe()` reports, which now
use one smoothing convention and a new label format, and one expects a pipeline
run on a 300-row sample to give no warnings, where binning now warns. An updated
`scorecraft` will be submitted once this release is on CRAN.
