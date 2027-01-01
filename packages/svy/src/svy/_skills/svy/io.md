# Reading and combining data

If you have not read [SKILL.md](SKILL.md), read it first: it maps the namespaces
to files, shows how to get numbers out of results and states the rules.

Each svy reader returns a `Sample`, with the file's labels in `sample.meta`;
pass `design=` to set the design in the same call. The frame is `sample.data`.

| Reader | Files |
| ------ | ----- |
| `svy.io.read_csv(path)` | CSV |
| `svy.io.read_parquet(path)` | Parquet |
| `svy.io.read_stata(path)` | Stata `.dta`, with variable and value labels |
| `svy.io.read_spss(path)` | SPSS `.sav`, `.zsav`, `.por`, with labels |
| `svy.io.read_sas(path)` | SAS `.sas7bdat` or `.xpt`; `catalog=` for value labels |

`svy.io.write_csv`, `write_parquet`, `write_stata`, `write_spss` and
`write_sas` (SAS Transport, `.xpt`) write a `Sample`. `write_parquet` also keeps
the design and labels, which `read_parquet` restores; `design=` replaces the saved
one. A supporting file you want as a plain frame: `.data` of the reader, or polars
for CSV and Parquet.
Missing answers are read as nulls. `read_stata` and `read_spss` take `user_missing=True`
to keep the codes that say why an answer is missing, with their labels. Estimates count
those codes as numbers: set them to null before a mean or a model. In a weight, stratum, PSU
or other design column they raise `MISSING_VALUES`: remove those rows before estimating.
`sample.meta.user_missing` lists, by variable, the single codes and the range to set to null.
For dates read from SPSS, the codes are in seconds from 1582-10-14.
A frame and metadata from `svy_io.read_*` (`data, meta`): `sample = svy.Sample(data)`,
then `sample.meta.import_labels(meta)`.

## One file

```python
import polars as pl
import svy

sample = svy.io.read_csv(
    "survey.csv", design=svy.Design(stratum="stratum", psu="cluster", wgt="weight")
)
```

## From pandas

`svy.Sample` needs polars. Convert, do not round-trip:

```python
import pandas as pd

pdf = pd.read_csv("survey.csv")
data = pl.from_pandas(pdf)
```

## Several files

Household surveys often ship a household file (with the design columns) and a
person file. Join the design columns onto the level you analyse, before
building the sample. The household id is often unique only within a cluster,
so join on both.

```python
households = pl.read_csv("households.csv")  # cluster, hh_id, region, stratum, weight
persons = pl.read_csv("persons.csv")  # cluster, hh_id, person_id, sex, age, ...

people = persons.join(households, on=["cluster", "hh_id"], how="left", validate="m:1")
assert people.height == persons.height

person_sample = svy.Sample(people, svy.Design(stratum="stratum", psu="cluster", wgt="weight"))
```

`validate="m:1"` makes polars raise if a key repeats in the household file.
To add columns to an existing sample, use `sample.wrangling.join` (see
[wrangling.md](wrangling.md)). Use the weight that belongs to the unit
analysed: a person weight for person estimates where the survey provides one.

## Example data

`svy.datasets.load(name, source="bundled")` loads a bundled example dataset
as a `Sample` with its design and labels; the data holds codes, so filter on
codes (`svy.col("urbrur") == 2`), and `svy.datasets.info(name).variables`
lists each code's label. `svy.datasets.info()` lists the datasets.
