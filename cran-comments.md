# CRAN Submission Comments — OptimalBinningWoE 1.16.1

## Resubmission

Version 1.16.0 (submitted 2026-12-17) was archived by the incoming
pre-tests for one NOTE on r-devel-windows-x86_64: "Overall checktime 14 min >
10 min". The longest test files are now skipped on CRAN with `skip_on_cran()`;
they still run in GitHub Actions. The functions are the same as in 1.16.0.

---

## Summary

This release follows 1.15.0 closely because it corrects reported results:
`obwoe()` and every function that reads a fit report WoE and IV with one
convention for all algorithms, missing values get a bin of their own and are
scored with it, and the SQL of `obwoe_sql()` is corrected for DuckDB,
BigQuery, Oracle, SQLite, Hive and SQL Server. The numerical JEDI, MOB, MRBLP
and OSLP engines choose the direction of the trend better, and ORBE defaults to
its predictive score, so their cut points can change. The ChiMerge, JEDI and
ORBE engines are faster. Details are in `NEWS.md`.

---

## R CMD check results

0 errors | 0 warnings | 1 note

* "Skipping checking HTML validation: no command 'tidy' found": HTML Tidy is
  not installed on the local machine. The check passes on win-builder.

---

## Test environments

* **Local**: Ubuntu 26.04.1 LTS, x86_64-pc-linux-gnu, R 4.6.1,
  `R CMD check --as-cran`.
* **win-builder**: Windows Server 2022, R 4.6.2 and R-devel (2026-12-16 r91107):
  0 errors, 0 warnings, 0 notes.
* **GitHub Actions**: Ubuntu (R-devel, release and the three previous releases),
  macOS (release) and Windows (R-devel and release).

---

## Dependencies

New Suggests: `DBI`, `duckdb`, `RSQLite` and `modeldata`, used only in
tests and in one vignette, and only when installed.

---

## Downstream dependencies

One reverse dependency on CRAN: `scorecraft` (Imports), by the same maintainer.
With 1.16.1, six test expectations of `scorecraft` 0.3.3 fail. None of them
points to a defect in either package:

* Three check that its own recomputation matches the WoE, IV and bin labels
  that `obwoe()` reports, which now use one smoothing convention and a new label
  format.
* One expects a run on a 300-row sample to give no warnings, where binning now
  warns.
* Two compare approximations with a fixed tolerance, which the new cut points of
  its demo scorecard exceed slightly.

`scorecraft` 0.3.5, whose tests pass with this version, is being submitted.
