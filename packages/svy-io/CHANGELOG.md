# Changelog

All notable changes to **svy-io**, high-speed reading and writing of survey files (SAS, SPSS, Stata) as Polars frames via ReadStat, are recorded here. Releases follow [Semantic Versioning](https://semver.org/); the layout follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Part of the [svy](../svy/CHANGELOG.md) project.

## [Unreleased]

### Fixed

- **`user_na=True` reads SPSS columns that start with a null or hold no values.** When a numeric column had value labels and declared missing codes, and its first value was null or the file had no rows, `read_sav()` raised "labels must be the same type as data (numeric)". A text column with declared missing codes raised a similar error when it held no values. Both now keep their labels and codes, also with `n_max=0`. `labelled()` and `labelled_spss()` take text or numeric codes, but not both, when the data hold no values.
- **`read_sav()` and `read_por()` apply the missing codes declared on date, datetime and time columns.** With `coerce_temporals=True`, a single code raised an error. A range kept the declared dates as valid values and could turn valid dates into nulls, with no warning. With the range 1582-10-14 to 1900-01-01, 2020-01-01 became null and 1900-01-01 stayed. With `user_na=True`, both raised. Only the declared dates are now null by default. With `user_na=True` they stay as dates, and the codes in `meta["user_missing"]` and the values in `meta["labelled_columns"]` are in SPSS seconds. `zap_missing()` takes codes in SPSS seconds on these columns.
- **`read_dta(rows_skip=)` puts Stata's tagged missing values (`.a` to `.z`) on the right rows.** They were placed `rows_skip` rows too low and replaced the values there. The rows in `meta["tagged_missings"]` still count from the first row of the file.
- **SPSS missing ranges with an open end, such as `LO THRU 0` or `900 THRU HI`, are read with infinity at that end.** `meta["user_missing"]` and `meta["vars"]` gave `None` there and now give `(-inf, 0.0)` or `(900.0, inf)`, as `write_sav()` takes them. With `None`, `user_na=True` raised "na_range cannot contain missing values (None)", `zap_missing()` changed nothing, `zap_missing_with_meta()` kept the labels of the codes, and `write_sav()` raised a `TypeError` on the metadata. The default read left every value in place for `LO THRU HI`; it now reads them as null.
- **`zap_missing_with_meta()` removes the value labels of missing codes on numeric columns.** The values became null, but the labels of whole-number codes such as `9`, and of very small ones such as `0.00001`, stayed in `meta["value_labels"]`. Codes on text columns still match exactly: `"01"` is not `"1"`.
- **`write_sav()` writes the text user-missing codes of string columns exactly as given.** A code that looks like a number was written as that number (`"01"` and `"1.0"` as `"1"`), so on reading the file the value `"1"` became null and the declared code stayed in the data. A number given for a string column still means its text (`99` for `"99"`). A code longer than 8 bytes that looks like a number, such as `"000000099"`, was written as `"99"` and now raises a `ValueError`, because SPSS stores at most 8 bytes.

## [0.10.0] — 2026-12-11

### Changed

- **Breaking: svy-io needs Python 3.12 or later,** as svy does; its wheels are built for the stable ABI from 3.12 (`abi3-py312`).

### Fixed

- **Reading a file on Windows no longer crashes Python.** The Windows build left ReadStat without file I/O, so every SAS, SPSS and Stata read hit an access violation; writing was unaffected.
- **Reading on Windows converts character sets.** The Windows build stubbed out iconv, so reads failed with "File has an unsupported character set" and SAS catalogs gave no value labels. It now bundles [win-iconv](https://github.com/win-iconv/win-iconv) 0.0.11 (public domain), which converts through the Windows code-page API.

### Security

- **The bundled zlib is 1.4** (`libz-sys` 1.1.33), up from 1.3.2, which has CVE-2026-85091. svy-io was not exposed: ReadStat does not use the affected `gz*` write path.

## [0.9.0] — 2026-11-03

### Added

- **`write_xpt` writes value labels** through `value_labels=` and `formats_path=`. XPT has no place for them, so each labelled column gets the format `<COL>F.` (`$<COL>F.` for text), and `formats_path` receives a v5 XPT dataset `FORMATS` in PROC FORMAT CNTLIN layout (`FMTNAME`, `START`, `END`, `LABEL`, `TYPE`), loaded in SAS with `proc format cntlin=`. Names are cut to 8 characters in v5 and 31 in v8 (ReadStat's limit) and numbered when they collide. Labels without `formats_path` raise `ValueError`.

### Fixed

- **`write_sav` and `write_xpt` wrote a string value containing NUL (`\x00`) as an empty string.** They now raise `ValueError` naming each such column, as `write_dta` did. The native writers raise `INVALID_VALUE` naming the column and row.

## [0.8.0] — 2026-10-28

### Added

- **`write_sav` takes text user-missing codes for string columns**, up to SAV's 8 bytes. A text code on a numeric column, or an `na_range` on a string column (which the writer silently dropped), raises `ValueError`.

### Changed

- The SAV, DTA and XPT writers share one `write_common` module (Arrow input, cell access, string metadata, the ReadStat output guards) instead of three copies, and `core` is a directory module split along its old sections. Output is unchanged.
- **BREAKING: native readers and writers raise coded exceptions that name the format and the file.** Bad input raises `ReadStatValueError`, a `ValueError`: an unknown `encoding`, and malformed native writer arguments such as a label with a NUL or an XPT version other than 5 or 8, which were `RuntimeError`s. A file that cannot be opened or created raises the matching `OSError` (`FileNotFoundError`, `PermissionError`, ...) with `filename` set, instead of `RuntimeError`. Parse and write failures raise `ReadStatRuntimeError`, a `RuntimeError`. Each exception has a `code`: `INVALID_VALUE`, `UNSUPPORTED_ENCODING`, `READSTAT_BAD_STRING`, `READSTAT_PARSE_FAILED`, `READSTAT_WRITE_FAILED`, `IO_READ_FAILED`, `IO_WRITE_FAILED` or `IO_INTERNAL`. Both classes live in `svy_io.svyreadstat_rs`.

### Fixed

- **`write_xpt` wrote infinity as a value and NaN as +inf.** Both are now missing, as in haven; `write_dta` maps them to missing explicitly.
- **`read_sav` ignored string user-missing codes**, keeping them as ordinary values. They now read as haven does: null by default, kept and listed in `na_values` with `user_na=True`, and in `meta["user_missing"]` as strings, so `zap_missing` finds them (a code such as `"99"` stayed `"99"`, not `99.0`).
- **`write_dta` skipped the strL error for a string over 2 GiB**, whose length wrapped negative, and a native format version outside 0-255 wrapped to another version. The version now raises `INVALID_VALUE`.
- **A file that failed to parse read as an empty frame when `n_max=0`**, through `read_xpt` or the native readers.
- **A SAS catalog that failed to parse was reported only on stderr.** `read_sas`, `read_xpt` and `read_sas_arrow` now raise a `UserWarning` and read the data without value labels.
- **A failed write left a truncated file behind.** The output file is now removed.
- **A disk error during `write_sav`, `write_dta` or `write_xpt` went unreported**, leaving a truncated file. It now raises `READSTAT_WRITE_FAILED` and removes the file.
- **A crafted file with two variables of the same name failed with an Arrow message.** Values are now routed by variable index, and the read raises naming the variable.

- **`.zsav` files could not be read, and `write_sav(compress="zsav")` wrote a plain `.sav`.** The bundled zlib was built without its default allocator, so every zlib stream failed to open. Both directions now work and read back in haven; an unknown `compress` value raises instead of falling back to byte compression.
- **`write_sav` could write garbage for a user-missing value on a string column.** The value's buffer was freed before ReadStat read it, so the file could be unreadable. User-missing values on string columns wider than 8 bytes, which SPSS cannot store, now raise instead of being dropped.
- **`write_dta` wrote tagged missings (`TaggedNA`) as plain `.`.** Tags `.a` to `.z` are now written, so they survive a round trip; a tag outside `a`-`z` raises.
- **Writers silently dropped labels containing a NUL** (variable, value and file labels, XPT member names) and malformed native `user_missing`/`value_labels` entries. They now raise, and an XPT version other than 5 or 8 no longer silently becomes 8.
- **`write_dta` overflowed on datetimes near the int64 limit**, panicking in debug builds and writing a wrong date in release.
- **On Windows, `rows_skip + n_max` beyond 2,147,483,647 wrapped**, so a reader could silently return too few rows. A limit that a C `long` cannot hold now means no limit.
- **Readers leaked the ReadStat parser when the path contained a NUL**, about 190 bytes per call.
- **A Rust unit test of the callback panic guard reused a raw pointer after writing through its source**, which is undefined behaviour; it now re-derives the pointer.

## [0.7.1] — 2026-10-16

### Fixed

- **`write_dta` wrote format 119 by default, which Stata BE/SE cannot open.** It now writes 118 (every Stata 14+ edition), or 119 when the frame has more than 32,767 columns; asking for an older format with that many columns raises instead of writing a corrupt header.
- **Boolean columns were written to Stata as double.** They are now stored as byte 0/1.
- **Value labels with codes far apart, such as ±2 billion, were written out of order.** ReadStat's sort subtracted two int32 codes, which overflows.

## [0.7.0] — 2026-10-15

### Added

- **Python 3.15.** CI tests 3.11 to 3.15; the abi3 wheels already install there.

### Changed

- **`write_sav` and `write_dta` take value labels and user missings in one shape, through one normalizer.** `value_labels` may be `{col: {code: text}}` or `[{"col", "labels"}]` in both writers; `user_missing` takes the reader's `{col, na_values, na_range}` or `{col, values, range}`. Codes written as `"1"`, `1.0` or `1` are the same code, so labels read from any file write back.
- **`write_dta` writes dates as `%td` and datetimes as `%tc`** (they were written as missing), so they read back as dates. Times of day and durations are still refused.
- **`write_xpt` writes dates, datetimes and times** as SAS numbers with `DATE9.`, `DATETIME20.` and `TIME8.` formats (they were written as missing), and takes `var_labels`.
- **`read_sav`, `read_por` and `read_spss` take `normalize_names`.** `False` keeps names as the file has them; the default still lowercases them and turns dots into underscores.

### Fixed

- **A frame with no rows wrote a 0-byte file.** `write_sav`, `write_dta` and `write_xpt` now write its columns with no rows.
- **`write_sav` dropped labels and missings without a word.** Labels with non-text codes and missings keyed `na_values` were ignored; malformed entries and unknown columns now raise.
- **`write_dta` rejected labels read from a Stata or SPSS file**, whose codes arrive as text.
- **Invalid names failed with a ReadStat code (`rc=26`).** `write_dta` checks Stata 14+ names and `write_xpt` checks XPT names (length by version, ASCII) and says what is wrong.
- **`read_sav(user_na=True)` accepts value labels that share text.** Two codes with the same label (e.g. several occupation codes labelled "uncodeable") raised `labels must be unique`. Only codes must be unique, as in haven; the warning on shared label text is gone too.

## [0.6.1] — 2026-10-12

### Fixed

- **SPSS user-missing values are cast to the column dtype before `is_in`.** polars 2.0 dropped lossy coercion in `is_in`, so int user-missing codes (e.g. `[7, 9]`) against a Float64 column raised `InvalidOperationError`.

### Changed

- **Requires polars 2.0 or later** (was 1.34.0), as svy does.

## [0.6.0] — 2026-10-08

### Changed

- **BREAKING: `write_dta` writes integer columns as Stata integers.** Every integer column was cast to Float64 and stored as `double`. Each one (Int8 to Int64, UInt8 to UInt64) is now stored as the smallest Stata type that holds its non-missing values: `byte` (−127 to 100), `int` (−32,767 to 32,740) or `long` (−2,147,483,647 to 2,147,483,620), and `double` only beyond that. Nulls are written as `.`. Value labels attach to the integer variable, and Stata's `describe` shows the expected storage. A column holding `TaggedNA` values is still written as `double`.
- **BREAKING: `read_dta` returns integer storage as Int64.** Stata `byte`, `int` and `long` variables were read as Float64, so a code read back as `1.0` no longer matched the value label keyed `"1"`. They are now Int64 columns. They are not Int8/Int16/Int32 because arithmetic on those polars types overflows without an error. `.` and `.a` to `.z` are null, and tagged missings are reported and hydrated as for doubles. `float` and `double` storage still read as Float64. `meta["vars"][i]["kind"]` gives the storage type: `"int8"`, `"int16"`, `"int32"`, `"float"`, `"double"` or `"string"`; it was always `"double"` for numerics. SAS and SPSS files hold only doubles and strings, so their readers are unchanged. `read_stata_arrow` returns int64 columns the same way.

### Fixed

- **The readers work with polars 2.0.** Every SAS, SPSS and Stata read failed with `read_ipc() got an unexpected keyword argument 'memory_map'`, an argument polars 2.0 removed.

## [0.5.0] — 2026-09-30

### Added

- **SPSS and Stata readers accept zip archives.** `read_sav` reads the first `.sav` (else `.zsav`) member, `read_por` the first `.por`, `read_spss` the first `.sav`, `.zsav` or `.por` and dispatches on it, and `read_dta`/`read_stata`/`read_stata_arrow` the first `.dta`. As with `read_sas`, an archive with no matching member raises `FileNotFoundError` listing its files, several matches warn (at the caller's line) and use the first, and the extracted file is removed after the parse.
- **`read_sas` recognises SAS Transport (XPT) by content.** It dispatched to `read_xpt` only for `.xpt`/`.xport` names, so transport files published as `.ssp` or `.dat` failed with `rc=5` from the sas7bdat parser. The first bytes now decide, for paths, file objects and zip members alike; a zip may hold `.xpt`, `.xport` or `.ssp` members (a `.sas7bdat` is still preferred).
- **SAS CPORT files are refused with a hint.** `read_sas` and `read_xpt` name the format and point to PROC CIMPORT instead of a generic parse failure.
- **`read_xpt(rows_skip=, cols_skip=, encoding=)`.** The native reader already supported row and column selection; `encoding` (including `"utf8-lossy"`) is now passed to ReadStat as for the other readers.
- **`read_xpt(catalog_path=, catalog_encoding=)`.** A `.sas7bcat` format catalog labels XPT variables by format name, as it does `.sas7bdat` ones. `read_sas` forwards the catalog when it hands a file to `read_xpt`, including a catalog found in a zip.
- **`read_sas_arrow` reads XPT.** It sent every file to the sas7bdat parser, so transport files failed; it now recognises them by content like `read_sas` and refuses CPORT with the same hint. The table is returned raw, without `read_xpt`'s temporal coercion.

### Fixed

- **`read_sas` no longer drops `rows_skip` and `cols_skip` when it hands a file to `read_xpt`.**
- **Catalog labels reach variables whose format has a width.** ReadStat names the label set after the format with its width (`WORKSHOP5`), so a variable formatted `WORKSHOP5.` never matched the catalog's `WORKSHOP` and silently lost its labels, in `.sas7bdat` and XPT alike. The width is now ignored when matching; `fmt` keeps it.

## [0.4.0] — 2026-09-08

<!-- ### Added, ### Changed, ### Fixed, ### Deprecated, ### Removed, ### Security -->

### Added

- **`read_dta(encoding=)`.** ReadStat decodes Stata 13 and older files (format ≤ 117) as Windows-1252 and Stata 14+ as UTF-8; a byte sequence invalid in that encoding failed the whole read with an opaque `rc=17`. This is what a Stata 13 export holding UTF-8 free text does — the Nigeria GHS-Panel Wave 5 "other, specify" columns carry emoji whose bytes are undefined in CP1252. The option takes an iconv name (`"utf-8"`, `"latin1"`, …) and is forwarded to `readstat_set_file_character_encoding`, as `read_sav` and `read_sas` already do. `read_stata_arrow` takes the same option, and `read_por` gains it too.
- **Stata 13 and older files are checked for UTF-8 before falling back to Windows-1252.** Formats ≤ 117 declare no encoding and ReadStat assumes a code page, which accepts almost any byte, so a UTF-8 file usually decoded silently into mojibake and only failed when it hit one of the five bytes CP1252 leaves undefined (as emoji do). `read_dta` now validates such a file as strict UTF-8 first — data, labels and notes — and reads it as Windows-1252 only if that fails; legacy accented text is essentially never valid UTF-8, so genuinely old files are unaffected. The result is reported in `meta["encoding"]` (`"utf-8"`, `"windows-1252"`, or the explicit value), and an explicit `encoding=` skips detection. A file that is neither costs a second pass before the rc=17 error. SPSS and SAS headers declare their encoding, so their readers are unchanged.
- **`encoding="utf8-lossy"` on every reader.** The special value (polars' spelling) decodes as UTF-8 and replaces undecodable bytes with U+FFFD, reporting it in `meta["had_invalid_utf8"]`. It matters most for SPSS and SAS: those headers declare an encoding, so ReadStat always transcodes and one stray byte failed the whole read with no way through short of lying about the encoding.

### Changed

- **Parse errors carry ReadStat's message.** `Failed to parse SAV: rc=17` is now `… Unable to convert string to the requested encoding (invalid byte sequence) (rc=17)` across all readers, and that case appends a hint naming `encoding=`.
- **`had_invalid_utf8` covers labels and names too.** Only data strings set it before; variable labels, value labels, notes and the file label were replaced silently.

### Fixed

- **`cargo test` in the native crate builds again.** pyo3's `extension-module` feature was on unconditionally, so the test binary linked without libpython and failed on undefined symbols; it is now a crate feature that maturin enables from `pyproject.toml`, the same arrangement `svy-rs` uses. The SAS reader's unit tests also still called `parse_sas_impl` with the argument list from before the encoding parameters were added.

## [0.3.0] — 2026-08-26

### Added

- **The public surface is now pinned by a test.** Every name in `__all__` must resolve, be callable, appear once, and match what `from svy_io import *` actually yields; each documented alias must be the *same object* as its target; and every module must be imported by something. This guards a failure that has already happened: `svy` called `svy_io.write_spss` and `svy_io.write_sas`, neither of which has ever existed, and both calls shipped with a `# type: ignore[attr-defined]` silencing the type checker. Nothing failed until someone ran the writer. Verified with probes — adding a phantom name to `__all__` fails three of these tests, and adding a module nothing imports fails another.
- **`read_spss` dispatch and `get_user_missing_for_column` are tested.** Both were public and referenced by no test. `read_spss` is not a reader but a dispatcher that picks one by file extension, so the routing is the whole function: `.sav` now provably produces exactly what `read_sav` does, arguments are forwarded rather than dropped, the match is case-insensitive, and an unrecognized extension raises instead of guessing from content.


- **Readers surface the declared measurement level ([#130](https://github.com/samplics-org/svy/issues/130)).** Each entry in `meta["vars"]` now carries `measure` — `"nominal"`, `"ordinal"`, or `"scale"` — read from ReadStat's `readstat_variable_get_measure`. A format that carries no such attribute (Stata) or a variable whose writer never set one reports `None` rather than `"scale"`, so a caller can tell "declared continuous" from "never declared". Worth knowing before relying on it: SPSS defaults numeric variables to `"scale"` whether or not anyone meant it, so only `"nominal"` and `"ordinal"` are positive declarations.

### Removed

- **BREAKING: `VarMeta`, `ValueLabels`, `MissingRule` and `SvyMetadata` are no longer exported.** These dataclasses were public and nothing in the package ever constructed one. They also disagreed with what the readers return — `SvyMetadata.value_labels` was declared `Dict[str, ValueLabels]` where a reader hands back a `list` of plain dicts, and `VarMeta` lacked fields the native layer emits. Anyone importing them to type code against `read_sav` was being misled by them. Nothing in `svy` or in this package referenced them.
- **`utils.py`.** Six functions, 36 statements, 0% coverage — because `__init__` did not import it and nothing else in the package or the tests did either. Not undertested: unreachable.


- **The benchmark suite.** Three of its five tests were the same benchmark: `test_bench_stata_types_13`, `_14` and `_15` all read one file with no arguments, and reported 29.5 / 29.2 / 29.4 ms — one number, printed three times, under names promising three Stata formats. Half the file was commented out, so `make bench-spss` and `make bench-sas` selected zero tests and exited green. Nothing compared any number to a baseline. It cost ~6s on every test run and an 876 KB data file to say nothing actionable. `svy`'s harness (`bench_kernel.py`, `check_regression.py`, tracked `baselines/`) is the shape to copy if svy-io wants perf tracking later.

### Fixed

- **`ordered=True` did nothing.** The parameter is public on `read_dta`, `read_sas`, `as_factor`, `as_factor_expr` and `apply_value_labels`, and it had no effect on either path. The lazy one passed `ordering="physical"` to `pl.Categorical`, which polars deprecated in 1.32.0 and now ignores — and this package already requires polars ≥ 1.34, so it was inert for every supported version. The eager one never read the argument; it was marked "reserved". A `Categorical` sorts its categories alphabetically, so an education scale came back `Higher < None < Primary < Secondary`. `ordered=True` now builds a `pl.Enum`, which keeps the order it is given, and the scale sorts `None < Primary < Secondary < Higher`. Categories are ordered by the **numeric** value of the code: readers return value labels keyed by the code's string form, so the mapping iterates `"1", "10", "2"` and using that order directly would sequence an 11-category scale wrongly. Non-numeric codes keep their string order.
- **`ordered=True` now refuses what it cannot order.** `levels="default"` and `levels="both"` fall back to the raw value for anything unlabelled, so their categories depend on data the label set cannot describe; combining them with `ordered=True` raises rather than silently dropping the unlabelled values. `ordered=True` without value labels raises for the same reason — the code order is what defines the order.
- **Deprecation warnings fail the test run.** The suite carried a polars `DeprecationWarning` in its summary for releases while the deprecated argument silently did nothing. Note for anyone tempted to narrow the filter back to `error::DeprecationWarning:polars`: that form never matches. The module field is compared against the frame the warning is attributed to, and polars sets `stacklevel` to point at the calling code, so the qualified filter silently does nothing.


- **`write_dta` silently dropped value labels ([#129](https://github.com/samplics-org/svy/issues/129)).** The native writer accepted `value_labels_json` and never read it, so a `.dta` was written with its variable labels intact and its value labels gone — no error, and the loss only visible on read-back. The Stata writer now emits a label set per labelled column and points the variable at it, verified against `pandas.io.stata` for formats 113 through 119. The set is named after the column (Stata's own `label values v106 v106` convention) rather than the SAV writer's `{col}_labels`, because dta 113–117 allow only 33 bytes for the name and ReadStat truncates a longer one without complaint.
- **`write_dta` value-label validation.** Codes are now rejected when they fall outside `[-2147483647, 2147483620]` (Stata stores a code as int32 and reserves the top of that range for `.` through `.z`, so a wider code was truncated silently), when they name a column absent from the frame, and when they target a string column (Stata has no string value labels, unlike SPSS). `bool` and whole-`float` codes are canonicalized to plain integers, so `{True: "yes"}` writes code `1` instead of failing at the JSON boundary.

## [0.2.0] — 2026-07-23

### Changed

- **BREAKING: unified `user_missing` metadata schema.** Three producers emitted three shapes — `{var, discrete, ranges}` from the native layer, `{col, values, range}` from `read_sav(user_na=True)`, while `zap_missing` looked for `na_values`/`na_range` — so zapping the missing metadata returned by a real `read_sav` silently did nothing (the zap tests passed only on hand-crafted dicts). All readers now emit one haven-compatible schema, `{col, na_values, na_range}` per column, via `normalize_user_missing()` (tolerating the legacy shapes). Code that reads `user_missing` metadata must use the new keys.

### Fixed

- **Native-layer hardening.** Encoding parameters (and the SAS `catalog_encoding`) now flow into `readstat_set_file_character_encoding` (iconv) instead of being accepted and silently ignored, so legacy code-page files no longer arrive riddled with U+FFFD; invalid encoding names error, and metadata gains `had_invalid_utf8` so silent lossy decoding is detectable. `n_rows` is counted once per row independent of kept columns (it reported 0 when the first column was skipped); the native `n_max=0` off-by-one is fixed and `set_row_limit` is applied as a defense-in-depth guard for untrusted files. `write_xpt` and `write_sav` now derive and validate string widths from the data (width was hardcoded to 200 / silently capped, leaving truncated files) before writing any bytes. Hand-declared ReadStat externs were replaced with the bindgen bindings so signature drift is caught at build time.
- **Data-handling edge cases.** `n_max=0` now opens and validates the file and returns the full schema with zero rows (haven behavior) instead of a schemaless empty frame; `write_sav` encodes categorical columns against their own observed categories with per-column codes under a global `pl.StringCache` (was value labels for every cached string in cache order); `as_factor_expr(levels="labels")` maps unlabelled values to null; `LabelledSPSS.to_int()` keeps missing values `None` instead of `0`; `_stata_file_format` rejects nonexistent format codes; and `_adjust_temporals` narrows a bare `except` to polars/value errors with a warning.
- **Column-name collisions.** `_normalize_names` disambiguates two source names that normalize to the same column with numeric suffixes (was a duplicate-rename error) and renames `user_missing` columns alongside.

### Security

- **Private per-call temp dir for zip extraction.** `read_sas` extracted archive members to predictable paths in the shared system temp dir and never cleaned them up — cross-run collisions and symlink-planting exposure on multi-user machines, plus an unbounded temp leak from the `delete=False` spool of file-like inputs. All temp artifacts are now scoped to an `ExitStack` closed right after the native parse; spooled inputs are unlinked.

### Build

- Bump `pyo3` to 0.29 and `bytes` to 1.12.1 in the native extension.

## [0.1.1] — 2026-07-12

### Fixed

- **SAS datetime values are now decoded correctly.** Datetime formats were matched by a `"date"` prefix test, so `DATETIME` columns were sent through the days-since-1960 date path and lost their time-of-day. Datetime formats are now checked first and decoded against a true `Datetime` epoch, preserving the time component. Also fixes an `AttributeError` on variables with a null format on the default `read_sav` path.
- **Numeric ID columns stay numeric.** The magnitude/name-based temporal inference heuristics are now gated behind `infer_temporal_formats` (opt-in), so numeric identifier columns are no longer coerced to dates/times.
- **`as_factor(levels="both")` on numeric coded columns** no longer mis-handles literal separators; values are stringified before the `Categorical` cast.
- **`write_sav` no longer mutates the caller's `value_labels`.**
- **All file-like reader inputs** work again (a missing `tempfile` import crashed them).
- **FFI hardening.** Builder pre-allocation is clamped to 65,536 rows so a crafted header can no longer drive a multi-GB eager allocation and abort the process; ReadStat callbacks are wrapped in panic guards that raise Python exceptions instead of aborting; the XPT writer now emits all record batches (rows after the first batch were silently dropped) and handles StringView/dictionary columns.

### Packaging

- **Source builds and Intel macOS now work.** The sdist previously shipped without ReadStat's C sources (an `include` glob matched zero files), so every source build failed — and Intel Macs always hit that path because no `x86_64-apple-darwin` wheel was published. The sdist now bundles all ReadStat sources, and prebuilt Intel macOS wheels are published.

## [0.1.0] — 2026-05

First release tracked in this changelog. For earlier history, see the [Git tags](https://github.com/samplics-org/svy/tags).

[Unreleased]: https://github.com/samplics-org/svy/compare/svy-io-v0.10.0...HEAD
[0.10.0]: https://github.com/samplics-org/svy/releases/tag/svy-io-v0.10.0
[0.9.0]: https://github.com/samplics-org/svy/releases/tag/svy-io-v0.9.0
[0.8.0]: https://github.com/samplics-org/svy/releases/tag/svy-io-v0.8.0
[0.7.1]: https://github.com/samplics-org/svy/releases/tag/svy-io-v0.7.1
[0.7.0]: https://github.com/samplics-org/svy/releases/tag/svy-io-v0.7.0
[0.6.1]: https://github.com/samplics-org/svy/releases/tag/svy-io-v0.6.1
[0.6.0]: https://github.com/samplics-org/svy/releases/tag/svy-io-v0.6.0
[0.5.0]: https://github.com/samplics-org/svy/releases/tag/svy-io-v0.5.0
[0.4.0]: https://github.com/samplics-org/svy/releases/tag/svy-io-v0.4.0
[0.3.0]: https://github.com/samplics-org/svy/releases/tag/svy-io-v0.3.0
[0.2.0]: https://github.com/samplics-org/svy/releases/tag/svy-io-v0.2.0
[0.1.1]: https://github.com/samplics-org/svy/releases/tag/svy-io-v0.1.1
[0.1.0]: https://github.com/samplics-org/svy/releases/tag/svy-io-v0.1.0
