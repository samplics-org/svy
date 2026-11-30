# svy.serialize — Design Document

**Status:** Accepted 2026-07-10
**Scope:** svy roadmap step 1 — typed result serialization.
**Companions:** [svyLab decisions/002](../../../../../../svylab/docs/decisions/002-plan-driven-analysis.md)
(§Prerequisites), [backlog_and_roadmap.md](../../../../../../svylab/docs/backlog_and_roadmap.md) step 1.

---

## 1. Problem

`svy-agents` executes generated Python code that calls `svy` and captures the
output via `print(res)`. The stdout text is then parsed for JSON or stored as a
raw string blob. This means:

- Results are **untyped** — svyLab receives formatted text, not structured data.
- Report templates can't bind to specific fields (est, se, lci, uci, deff).
- Cross-wave comparisons can't diff on real numbers.
- QA rules (CV thresholds, singleton warnings) can't operate on parsed values.
- Caching/diffing is meaningless when results are opaque strings.

The fix: `svy` owns a stable serialization contract for its result classes.
`svy-agents` carries the typed payloads instead of parsing stdout. svyLab
renders, compares, and reports from the typed data.

## 2. Design decisions

### 2.1 Central module, not per-class methods

The roadmap specifies: *"a central serialization module (payload structs +
kind-tagged union + dispatch registry), not per-class methods."* The structs
live in `svy.serialize.structs`; the serializer functions live in
`svy.serialize.serializers`. If svy's internal classes change, only the
serializer functions update — the struct contract stays stable.

### 2.2 No existing classes modified

The serialize subpackage is a **pure external consumer**. It reads public
attributes from result objects without adding methods, decorators, or fields to
them. The only existing file touched is `svy/__init__.py` (one-line import).

**Amended 2026-09-25 for the table view (§2.12).** Each result class's
`to_polars()` body moved into a module-level function next to it
(`estimate_frame`, `table_frame`, `ttest_one_group_frame`, …) that reads only
fields the payload shares by name. The live method calls it; so does
`svy.serialize.to_polars`. The result classes gained no fields or methods, and
one builder per kind means the live and payload tables cannot drift.

### 2.3 msgspec.Struct for all structs

Consistent with svy's existing patterns. Gives us `msgspec.json.encode/decode`
for free.

### 2.4 `kind`-tagged discriminated union

Each top-level struct has a plain `kind: Literal[...]` field, registered by
the `_kinded` decorator, so consumers can switch on the result type without
introspection. It is not msgspec's `tag_field`: a tag is not an attribute of
the decoded struct, and `kind` must be. `from_json` and `from_dict` pick the
struct from `kind` themselves. Because of that, a field cannot hold a union of
two top-level structs; a container of one kind of member (a t-test by domain)
gets one kind per member type instead.

### 2.5 `schema_version` on top-level structs

Every top-level struct carries `schema_version: str = SCHEMA_VERSION` where
`SCHEMA_VERSION = "svy-result/0.13"`. Consumers can check the version to know
what fields to expect.

**Versioning policy:** bump the minor version (0.1 → 0.2) when fields are added
(additive, backward-compatible). Bump the major version (0.x → 1.0) when fields
are removed or renamed (breaking). Existing encoded JSON should always decode
into the current version if only additive changes were made; consumers should
ignore unknown fields.

**History**

- `0.2` — `ParamEstData.df` added: the design df backing each row's t-quantile.
  It lives on the row because a domain or by-group is counted on its own active
  PSUs and strata, so grouped results legitimately carry a different df per cell.
  `EstimateData.degrees_freedom` removed: a single scalar could not represent
  that, and for grouped results it reported the smallest group's df. Consumers
  that bound to it should read `estimates[].df`; for the full-design df, use
  `n_psus - n_strata`, which stays at design level even under a `where=` domain.
  Strictly this removal warrants a major bump under the policy above; 0.2 was
  chosen deliberately because no known consumer binds to the removed field.
- `0.3` — `EstimateData.deff_ref` added.
- `0.4` — the JSON may carry `"nonfinite"` and `"temporal"` (§2.11). `EstimateData.as_factor`
  added: it decides whether the table has a level column, so the table view
  needs it (no longer excluded). `TDistData.df` widened to `int | float` so a
  GLM's integer design df keeps its dtype in the table.
- `0.5` — `ParamEstData.n`, `TtestEstData.n` and `CellEstData.n` added: the records behind the
  row (in its domain or group, nonzero weight, variables present). `None` when
  decoded from an older payload.
- `0.6` — `EstimateData.level_orders` added: the categories of each Enum variable
  whose levels the rows carry, in the Enum's order, so the table lists them in
  that order. `None` when no such variable, or decoded from an older payload.
- `0.7` — `EstimateData.ci_method` (how the intervals were built),
  `GLMStatsData.theta` / `theta_se` (negative binomial) and `GLMFitData.offset`
  added. `None` when decoded from an older payload. Describe items carry
  `by` / `by_level` (`describe(by=...)`), and `DescribeResultData.top_k` is
  `None` when every level was listed. New kind `"contrast"`: `ContrastData`
  (`Estimate.contrast(...)`: rows, `method`, `alpha`, `df`, and the source
  estimate's `param` and `y`); the contrasts' joint covariance is not saved.
- `0.8` — `TableData.share_of` added: whether the cells are shares of the table
  total, their row or their column (`tabulate(share_of=)`). `"total"` when decoded
  from an older payload.
- `0.9` — `TableData.units` (`"proportion"`, `"percent"` or `"count"`);
  `ttest_one_group_by` and `ttest_two_groups_by` for `ttest(..., by=...)`;
  `GLMFitData.terms` and `GLMCoefData.label` / `parts`, so a regression table
  knows each coefficient's variable, level and reference without parsing names;
  `GroupLevelsData.labels`. All optional: older payloads decode with `None`.
- `0.10` — `pair` on the four t-test kinds: the two variables of a paired test
  (`ttest(y, y_pair=...)`), y first, since `y` holds only their difference.
  `TTestTwoGroupsData.paired` is now true for a paired test. `None` when
  unpaired, or decoded from an older payload.
- `0.11` — `findings` on the estimate, table, t-test and GLM fit kinds: the
  WARNING-level warnings the call raised (`code`, `level`, `title`, `detail`,
  `hint`, `var`, `got`); None when there were none, or decoded from an older payload.
- `0.12` — `ParamEstData.df` widened to `int | float`: a replicate design's df can be
  fractional (`RepWeights(df=16.9)`); an integral df stays an int.
- `0.13` — `EstimateData.covariance` (rows and columns in `estimates` order) and
  `covariance_filled` (False when each row was estimated alone and the off-diagonals
  are zeros, not a covariance); `labels` on `TableData` (row and column variables)
  and on the two t-test-by kinds (the `by` variables), in the estimate's shape;
  `variance` (`"Taylor"` or the replicate method, as `EstimateData.method`) on
  `TableData`, the one- and two-group t-tests, `GLMFitData` and `GLMPredData`. All
  optional: older payloads decode with `None`.

### 2.6 Sub-structs are untagged

Nested data structs (`ParamEstData`, `GLMCoefData`, etc.) are plain
msgspec.Structs without `kind`/`schema_version`. Only top-level result types
carry the discriminator.

### 2.7 Excluded fields

Internal or large fields not needed for rendering, comparison, or reporting:

| Source class   | Excluded field  | Reason                          |
| -------------- | --------------- | ------------------------------- |
| `Estimate`     | `strata`        | Internal list of strata labels  |
| `Estimate`     | `singletons`    | Internal singleton tracking     |
| `Estimate`     | `domains`       | Internal domain tracking        |
| `Estimate`     | `as_factor`     | Presentation flag               |
| `GLMFit`       | `covariance`    | Large ndarray; internal         |

`GLMFit`'s private term map travels typed, as `GLMFitData.terms`.

### 2.8 GLM fits

`GLM.fit()` returns the `GLMFit`, which serializes like any result. The
`sample.glm` accessor is not a result and has no serializer.

### 2.9 Round-trip is struct → JSON → struct

The struct IS the stable representation. Consumers do not reconstruct svy
objects from structs. svyLab renders from structs; svy-agents carries them.

**Exception: the design (2026-09-25).** A design is an input, not a result:
svyLab stores it between requests and rebuilds a `Sample` from it. So
`serialize(design)` gives a `DesignData` and `to_design(data)` gives the live
`Design` back, with `to_design(from_json(to_json(d))) == d`. Its own schema id,
`svy-design/0.1`, since the two-way contract differs from the results'. The
saved structs mirror the live ones (`PopSizeData`, `WgtAdjustmentData`,
`SingletonSpecData`, a `RepWgtsData` union tagged by `method`), as results do,
and a test holds their fields equal to the live classes'. Each design part
(`svy.core.design_parts`) saves itself into its own field, or into `parts` when
`DesignData` has none for it. What is saved is one design: the history is
not part of it, and a design is valid only with a frame holding
`design.columns()` (`Sample(...)` checks). Designs are not in the result
registry and have no table.

### 2.10 DescribeResult.items stays as list[dict]

The `DescribeItem` union has 7 variants (`DescribeContinuous`,
`DescribeDiscrete`, `DescribeDatetime`, `DescribeNominal`, `DescribeOrdinal`,
`DescribeBoolean`, `DescribeString`). Full typed sub-structs are deferred. Each
dict carries `mtype` (a StrEnum value) as an implicit discriminator.

### 2.11 Non-finite floats: `"nonfinite"`

JSON has no NaN or infinity. `to_json` writes each as `null` and records its
value in a top-level `"nonfinite"` object keyed by JSON Pointer (RFC 6901):
`{"/estimates/3/cv": "inf", "/estimates/0/deff": "nan"}`. `from_json` puts
the values back before decoding, so the round trip is exact for every field,
optional ones included (a NaN `deff` stays distinct from a `deff` never
requested). JSON consumers that ignore the field see `null`. The field is
absent when every float is finite, and it is not part of the structs: it
exists only in the JSON. Strings (`"NaN"`) in numeric fields were rejected
because they make every numeric field number-or-string for JSON consumers.
Payloads written before 0.4 have bare `null`s; `from_json` reads a `null` in
a plain `float` field as NaN.

Temporal values get the same treatment under `"temporal"`. A level of a date,
datetime, time or duration column is written as its ISO 8601 string and its
type recorded by pointer: `{"/estimates/0/by_level/0": "date"}`. `from_json`
converts it back after decoding. The level fields stay typed
`str | int | float | bool`, because msgspec allows no date beside `str` in a
union, so a decoded level may hold a temporal value outside its annotation.

### 2.12 Table view: `to_polars(data)`

`to_polars(data, *, row_index=None, **options)` returns the frame the live
result's `to_polars(**options)` returns, from the payload alone, for every
registered kind (anything else raises `PAYLOAD_NO_TABLE`). Options are those that need nothing beyond the
payload: `tidy`, `use_labels`, `component`, `exponentiate`. An estimate stores
`labels` (each variable's label and the labels of the levels present, as
`(code, label)` pairs since JSON keys are strings), so its `<var>_label`
columns come back without the sample's metadata.

`row_index` names a first `UInt32` column holding each row's position in the
payload's rows (`estimates`, `diff`, `coefs`, or the prediction arrays; an
estimate list counts through its members in order). Estimate tables are
sorted for display, so a consumer that acts on a payload row (a release rule
withholding a cell) and on the table must join on this column, never on
position. The payload keeps its own order: it is the order of contrast keys
and of the covariance matrix.


## 3. Type conversion rules

| Source type                    | Target type           | How                          |
| ------------------------------ | --------------------- | ---------------------------- |
| `StrEnum` (PopParam, etc.)    | `str`                 | `.value`                     |
| `np.ndarray`                   | `list`                | `.tolist()`                  |
| `tuple`                        | `list`                | `list(...)`                  |
| `np.floating` (np.float64)    | `float`               | `float(...)`                 |
| `np.integer` (np.int64)       | `int`                 | `int(...)`                   |
| `Number` (= `int \| float`)   | `float`               | `float(...)` (normalize)     |
| `Category` (= `str\|int\|float\|bool`) | same  | passthrough                  |
| `dt.datetime`                  | `str`                 | `.isoformat()`               |
| `None`                         | `None`                | passthrough                  |

## 4. Public API

```python
from svy.serialize import serialize, to_json, to_dict, from_json, from_dict, to_design, to_polars

# Serialize a svy result object to a stable struct
data = serialize(result)  # -> ResultData

# Serialize to JSON bytes
json_bytes = to_json(result)  # -> bytes

# Serialize to a JSON-safe dict
d = to_dict(result)  # -> dict[str, Any]

# Decode JSON bytes back to a struct
data = from_json(json_bytes)  # -> ResultData

# Decode a dict (to_dict, or to_json read by any JSON parser); input untouched
data = from_dict(d)  # -> ResultData

# The table the live result's to_polars() returns
df = to_polars(data, row_index="row")  # -> pl.DataFrame
```

## 5. Struct reference

### 5.1 Top-level structs (kind-tagged, versioned)

All top-level structs are `msgspec.Struct, kw_only=True, frozen=True` with a
`kind` field (section 2.4) and `schema_version: str = SCHEMA_VERSION`.

#### EstimateData (`kind = "estimate"`)

Source: `svy.estimation.estimate.Estimate` (not msgspec; `__slots__`)

| Field             | Type                    | Source attribute       |
| ----------------- | ----------------------- | ---------------------- |
| `schema_version`  | `str`                   | constant               |
| `param`           | `str`                   | `param` (PopParam)     |
| `method`          | `str`                   | `method` (EstMethod)   |
| `alpha`           | `float`                 | `alpha`                |
| `estimates`       | `list[ParamEstData]`    | `estimates`            |
| `n_strata`        | `int`                   | `n_strata`             |
| `n_psus`          | `int`                   | `n_psus`               |
| `where_clause`    | `str \| None`           | `where_clause`         |
| `quantile_rule` (JSON `q_method` until 1.0) | `str \| None` | `quantile_rule` (QuantileMethod) |
| `deff_ref`        | `str \| None`           | `deff_ref`             |
| `as_factor`       | `bool`                  | `as_factor`            |
| `level_orders`    | `dict[str, list[str]] \| None` | `level_orders` |
| `covariance`      | `list[list[float]] \| None` | `covariance` (None when empty) |
| `covariance_filled` | `bool \| None`        | `_cov_filled`          |

Excluded: `strata`, `singletons`, `domains`.

#### TTestOneGroupData (`kind = "ttest_one_group"`)

Source: `svy.categorical.ttest.TTestOneGroup` (msgspec.Struct)

| Field          | Type                        | Source attribute |
| -------------- | --------------------------- | ---------------- |
| `schema_version` | `str`                     | constant         |
| `y`            | `str`                       | `y`              |
| `pair`         | `list[str] \| None`         | `pair`           |
| `mean_h0`      | `float`                     | `mean_h0`        |
| `alternative`  | `str`                       | `alternative`    |
| `alpha`        | `float`                     | `alpha`          |
| `variance`     | `str \| None` (None from older payloads) | `variance`       |
| `diff`         | `list[DiffEstData]`         | `diff`           |
| `estimates`    | `list[TtestEstData]`        | `estimates`      |
| `stats`        | `TTestStatsData \| None`    | `stats`          |

#### TTestTwoGroupsData (`kind = "ttest_two_groups"`)

Source: `svy.categorical.ttest.TTestTwoGroups` (msgspec.Struct)

| Field          | Type                        | Source attribute |
| -------------- | --------------------------- | ---------------- |
| `schema_version` | `str`                     | constant         |
| `y`            | `str`                       | `y`              |
| `groups`       | `GroupLevelsData`           | `groups`         |
| `paired`       | `bool`                      | `paired`         |
| `pair`         | `list[str] \| None`         | `pair`           |
| `alternative`  | `str`                       | `alternative`    |
| `alpha`        | `float`                     | `alpha`          |
| `variance`     | `str \| None` (None from older payloads) | `variance`       |
| `diff`         | `list[DiffEstData]`         | `diff`           |
| `estimates`    | `list[TtestEstData]`        | `estimates`      |
| `stats`        | `TTestStatsData \| None`    | `stats`          |

#### TTestOneGroupByData / TTestTwoGroupsByData (`kind = "ttest_one_group_by"` / `"ttest_two_groups_by"`)

Source: `svy.categorical.ttest.TTestByResult`, by the type of its members.

| Field          | Type                                   | Source attribute |
| -------------- | -------------------------------------- | ---------------- |
| `schema_version` | `str`                                | constant         |
| `y`            | `str`                                  | `y`              |
| `pair`         | `list[str] \| None`                    | `pair`           |
| `by`           | `str \| list[str]` (several variables) | `by`             |
| `alpha`        | `float`                                | `alpha`          |
| `where_clause` | `str \| None`                          | `where_clause`   |
| `results`      | `list[TTestOneGroupData]` / `list[TTestTwoGroupsData]` | one per `by` level; its rows carry `by_level` |
| `labels`       | `list[VarLabelsData] \| None`          | the `by` variables' value labels (`_labels()`) |

#### ChiSquareData (`kind = "chi_square"`)

Source: `svy.core.containers.ChiSquare` (msgspec.Struct)

| Field          | Type   | Source attribute |
| -------------- | ------ | ---------------- |
| `schema_version` | `str` | constant       |
| `df`           | `float` | `df`            |
| `value`        | `float` | `value`         |
| `p_value`      | `float` | `p_value`       |

#### TableData (`kind = "table"`)

Source: `svy.categorical.table.Table` (not msgspec; `__slots__`)

| Field          | Type                         | Source attribute |
| -------------- | ---------------------------- | ---------------- |
| `schema_version` | `str`                      | constant         |
| `type`         | `str`                        | `type` (TableType) |
| `rowvar`       | `str`                        | `rowvar`         |
| `colvar`       | `str \| None`                | `colvar`         |
| `alpha`        | `float`                      | `alpha`          |
| `variance`     | `str \| None` (None from older payloads) | `variance`       |
| `estimates`    | `list[CellEstData]`          | `estimates`      |
| `stats`        | `TableStatsData \| None`     | `stats`          |
| `rowvals`      | `list[str \| int \| float \| bool] \| None` | `rowvals` |
| `colvals`      | `list[str \| int \| float \| bool] \| None` | `colvals` |
| `share_of`     | `str` (default `"total"`)    | `share_of`       |
| `units`        | `str \| None`                | `units`          |
| `labels`       | `list[VarLabelsData] \| None` | row and column variables' labels (`_labels()`) |

#### GLMFitData (`kind = "glm_fit"`)

Source: `svy.regression.glm.GLMFit` (msgspec.Struct)

| Field           | Type                  | Source attribute   |
| --------------- | --------------------- | ------------------ |
| `schema_version` | `str`                | constant           |
| `y`             | `str`                 | `y`                |
| `family`        | `str` (`fit(family=)` spelling; older payloads hold the printed name) | `family` |
| `link`          | `str`                 | `link`             |
| `stats`         | `GLMStatsData`        | `stats`            |
| `coefs`         | `list[GLMCoefData]`   | `coefs`            |
| `feature_names` | `list[str]`           | `keys()`           |
| `alpha`         | `float` (default 0.05) | `alpha`           |
| `variance`     | `str \| None` (None from older payloads) | `variance`       |
| `where_clause`  | `str \| None`         | `where_clause`     |
| `offset`        | `str \| None`         | `offset`           |
| `terms`         | `list[TermData] \| None` | `_term_info` (private) |

Excluded: `covariance`.

#### GLMPredData (`kind = "glm_pred"`)

Source: `svy.regression.prediction.GLMPred` (msgspec.Struct)

| Field          | Type              | Source attribute |
| -------------- | ----------------- | ---------------- |
| `schema_version` | `str`           | constant         |
| `df`           | `float`           | `df`             |
| `alpha`        | `float`           | `alpha`          |
| `variance`     | `str \| None` (None from older payloads) | `variance`       |
| `y`            | `str \| None` (None from older payloads) | `y`  |
| `yhat`         | `list[float]`     | `est` (ndarray; JSON name until 1.0) |
| `se`           | `list[float]`     | `se` (ndarray)   |
| `lci`          | `list[float]`     | `lci` (ndarray)  |
| `uci`          | `list[float]`     | `uci` (ndarray)  |
| `residuals`    | `list[float] \| None` | `residuals` (ndarray) |

#### DescribeResultData (`kind = "describe"`)

Source: `svy.core.describe.DescribeResult` (msgspec.Struct)

| Field           | Type                | Source attribute     |
| --------------- | ------------------- | -------------------- |
| `schema_version` | `str`              | constant             |
| `weighted`      | `bool`              | `weighted`           |
| `weight_col`    | `str \| None`       | `weight_col`         |
| `drop_nulls`    | `bool`              | `drop_nulls`         |
| `top_k`         | `int \| None`       | `top_k` (None: every level listed) |
| `percentiles`   | `list[float]`       | `percentiles` (tuple)|
| `generated_at`  | `str`               | `generated_at` (datetime → isoformat) |
| `notes`         | `str \| None`       | `notes`              |
| `items`         | `list[dict[str, Any]]` | `items` (tuple of DescribeItem union) |

#### ContrastData (`kind = "contrast"`)

Source: `svy.estimation.contrast.Contrast`. Excludes `covariance` (the
contrasts' joint `L V Lᵀ`): saved contrasts are shown, not combined.

| Field            | Type                    | Source attribute |
| ---------------- | ----------------------- | ---------------- |
| `schema_version` | `str`                   | constant         |
| `method`         | `str`                   | `method`         |
| `alpha`          | `float`                 | `alpha`          |
| `df`             | `float`                 | `df`             |
| `param`          | `str \| None`           | `param`          |
| `y`              | `str \| None`           | `y`              |
| `estimates`      | `list[ContrastEstData]` | `estimates`      |

### 5.2 Sub-structs (untagged, JSON-safe)

All sub-structs are `msgspec.Struct, kw_only=True, frozen=True`.

#### ParamEstData

Source: `svy.estimation.estimate.ParamEst`

| Field      | Type                  |
| ---------- | --------------------- |
| `y`        | `str`                 |
| `est`      | `float`               |
| `se`       | `float`               |
| `cv`       | `float`               |
| `lci`      | `float`               |
| `uci`      | `float`               |
| `by`       | `list[str] \| None`   |
| `by_level` | `list[str \| int \| float \| bool] \| None` |
| `y_level`  | `str \| int \| float \| bool \| None` |
| `x`        | `str \| None`         |
| `x_level`  | `str \| int \| float \| bool \| None` |
| `deff`     | `float \| None`       |
| `df`       | `int \| None`         |

#### DiffEstData

Source: `svy.categorical.ttest.DiffEst`

| Field      | Type                                       |
| ---------- | ------------------------------------------ |
| `y`        | `str`                                      |
| `diff`     | `float`                                    |
| `se`       | `float`                                    |
| `lci`      | `float`                                    |
| `uci`      | `float`                                    |
| `by`       | `str \| list[str] \| None` (a list with several variables) |
| `by_level` | `str \| int \| float \| bool \| list[...] \| None` (a list with several variables) |

#### TtestEstData

Source: `svy.categorical.ttest.TtestEst`

| Field         | Type                                       |
| ------------- | ------------------------------------------ |
| `by`          | `str \| list[str] \| None` (a list with several variables) |
| `by_level`    | `str \| int \| float \| bool \| list[...] \| None` (a list with several variables) |
| `group`       | `str \| None`                              |
| `group_level` | `str \| int \| float \| bool \| None`     |
| `y`           | `str`                                      |
| `y_level`     | `str \| int \| float \| bool \| None`     |
| `est`         | `float`                                    |
| `se`          | `float`                                    |
| `cv`          | `float`                                    |
| `lci`         | `float`                                    |
| `uci`         | `float`                                    |

#### TTestStatsData

Source: `svy.categorical.ttest.TTestStats`

| Field     | Type    |
| --------- | ------- |
| `t`       | `float` |
| `df`      | `float` |
| `p_value` | `float` |

#### GroupLevelsData

Source: `svy.categorical.ttest.GroupLevels`

| Field   | Type                                       |
| ------- | ------------------------------------------ |
| `var`   | `str`                                      |
| `levels` | `list[str \| int \| float \| bool]`      |
| `labels` | `list[str] \| None` (aligned with `levels`) |

#### CellEstData

Source: `svy.categorical.table.CellEst`

| Field    | Type    |
| -------- | ------- |
| `rowvar` | `str`   |
| `colvar` | `str`   |
| `est`    | `float` |
| `se`     | `float` |
| `cv`     | `float` |
| `lci`    | `float` |
| `uci`    | `float` |

#### TableStatsData

Source: `svy.categorical.table.TableStats`

| Field   | Type                    |
| ------- | ----------------------- |
| `chisq` | `ChiSquareData`         |
| `f`     | `FDistData \| None`     |

Note: `ChiSquareData` is both a top-level struct (kind-tagged) and used here as
a sub-struct. When used as a sub-struct, the `kind` and `schema_version` fields
are still present but are ignored by the consumer. Alternatively, a separate
untagged `ChiSquareStatsData` could be used — but the data is identical, so we
reuse the same struct. (See §6 Open questions.)

#### FDistData

Source: `svy.core.containers.FDist`

| Field    | Type    |
| -------- | ------- |
| `df_num` | `float` |
| `df_den` | `float` |
| `value`  | `float` |
| `p_value` | `float` |

#### TDistData

Source: `svy.core.containers.TDist`

| Field     | Type            |
| --------- | --------------- |
| `df`      | `int \| float`  |
| `value`   | `float`         |
| `p_value` | `float`         |

#### ContrastEstData

Source: `svy.estimation.contrast.ContrastEst`

| Field      | Type    |
| ---------- | ------- |
| `contrast` | `str`   |
| `est`      | `float` |
| `se`       | `float` |
| `cv`       | `float` |
| `lci`      | `float` |
| `uci`      | `float` |
| `t`        | `float` |
| `p_value`  | `float` |
| `df`       | `float` |

#### GLMCoefData

Source: `svy.regression.glm.GLMCoef`

| Field      | Type                 |
| ---------- | -------------------- |
| `term`     | `str`                |
| `est`      | `float`              |
| `se`       | `float`              |
| `lci`      | `float`              |
| `uci`      | `float`              |
| `wald`     | `TDistData \| None`  |
| `wald_adj` | `TDistData \| None` (always None; kept until 1.0) |
| `label`    | `str \| None` (printed name from value labels) |
| `parts`    | `list[CoefPartData] \| None` (None for the intercept) |

#### CoefPartData

One factor of a coefficient's term, from the fit's dummy map rather than the
column name (`yrs_school_x` cannot be split safely): `variable: str`,
`level: str | int | float | bool | None` (None for a continuous factor). An
interaction has one part per factor.

#### TermData

A predictor of the fit: `name: str`, `type: "continuous" | "categorical"`,
`levels` (reference first) and `reference` for a categorical, and
`level_labels: list[LevelLabelData] | None` when it has value labels.

#### GLMStatsData

Source: `svy.regression.glm.GLMStats`

| Field           | Type                |
| --------------- | ------------------- |
| `n`             | `int`               |
| `wald`          | `FDistData`         |
| `wald_adj`      | `FDistData`         |
| `scale`         | `float`             |
| `deviance`      | `float`             |
| `aic`           | `float \| None`     |
| `bic`           | `float \| None`     |
| `r_squared`     | `float \| None`     |
| `r_squared_adj` | `float \| None`     |
| `iterations`    | `int \| None`       |

### 5.3 Discriminated union

```python
ResultData = (
    EstimateData
    | TTestOneGroupData
    | TTestTwoGroupsData
    | ChiSquareData
    | TableData
    | GLMFitData
    | GLMPredData
    | DescribeResultData
)
```

## 6. Open questions

- **ChiSquareData dual use.** `ChiSquareData` is both a top-level result
  (kind-tagged, standalone) and a sub-struct inside `TableStatsData`. The
  `kind`/`schema_version` fields are redundant when nested. This is acceptable
  (small overhead, simpler code) but could be split into separate tagged and
  untagged structs if it causes confusion.

## 7. Deferred

| Item                                | Reason                                    |
| ----------------------------------- | ----------------------------------------- |
| `TTestByResult`                     | Wraps multiple TTest results by group     |
| `RankTestTwoSample` / `RankTestKSample` / `RankTestByResult` | Not in roadmap's explicit list |
| Covariance / matrix serialization   | Excluded — not needed for rendering       |
| `DescribeItem` typed sub-structs    | 7-variant union; deferred until needed    |
| svy-agents integration (step 3a)    | Separate step after this lands            |
| svyLab `SavedAnalysis.results_json` | Separate step after svy-agents            |
