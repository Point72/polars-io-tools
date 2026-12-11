# Query optimization

These recipes cover the operations `polars-io-tools` adds for building lazy queries that
keep predicate pushdown alive — joins, multi-source composition, time-series windows,
and caching. They work the same on in-memory frames and on remote `scan_*` sources; the
in-memory examples below run as-is.

```python
import polars as pl
import polars_io_tools  # registers the .piot namespace
```

## Pre-filter the right side of a join

A plain inner join reads the entire right frame and only then discards non-matching
rows. `filtered_join` materializes the left frame, extracts its join keys, and pushes
them to the right frame as an `is_in(...)` filter before the join.

```python
left = pl.LazyFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
right = pl.LazyFrame({"x": [-1, -2, 3], "z": [7, 8, 9]})

left.piot.filtered_join(right, on="x").collect()
# shape: (1, 3)
# ┌─────┬─────┬─────┐
# │ x   ┆ y   ┆ z   │
# ╞═════╪═════╪═════╡
# │ 3   ┆ 6   ┆ 9   │
# └─────┴─────┴─────┘
```

Supports `how="inner"` (default) and `how="left"`, single- or multi-column `on` (or
`left_on`/`right_on`). The optimization pays off most when the right frame is a large or
remote source and the left frame is comparatively small.

If you already know the key values, pass them as `keys` and nothing is materialized:
`filtered_join` returns a plain join with the right frame filtered by those keys, and
`explain()` shows both plans. The keys must include every left key value that should
match; extra ones only read more of the right frame.

```python
left.piot.filtered_join(right, on="x", keys=[1, 2, 3])
```

From Polars 2.1, `explain()` shows the join, with the left frame collected once into a
`cache_memory` buffer. Pass `buffer_left=False` to keep the left frame's plan in the join
instead; its key columns are then computed a second time to filter the right frame.

## Join time-series frames with temporal pushdown

`filtered_join_asof` is the asof (ordered/temporal) counterpart of `filtered_join`: it
applies the same right-side filter pushdown, expanding the pushed range to respect the
asof tolerance so the nearest match is still found. On Polars 2.1 and later, plain
`join_asof` does the same pushdown, and `filtered_join_asof` returns it.

```python
quotes = pl.LazyFrame({"t": [1, 2, 3], "bid": [10, 11, 12]})
trades = pl.LazyFrame({"t": [2, 3], "px": [10.5, 11.5]})

trades.piot.filtered_join_asof(quotes, on="t").collect()
```

## Join a point to the interval that contains it

`join_between` matches each left-side value to the right-side row whose
`[start, end]` interval contains it — useful for resolving a date to the record that was
effective on it. It implements a range join with a single backward asof plus a validation
step, returning at most one match per left row.

```python
from polars_io_tools import join_between
from datetime import date

observations = pl.LazyFrame({
    "symbol": ["ESH4", "ESH4"],
    "obs_date": [date(2024, 1, 15), date(2024, 3, 10)],
})
contracts = pl.LazyFrame({
    "symbol": ["ESH4", "ESH4"],
    "start": [date(2024, 1, 1), date(2024, 3, 1)],
    "end": [date(2024, 1, 31), date(2024, 3, 31)],
})

join_between(
    observations, contracts,
    left_on="obs_date", right_on_start="start", right_on_end="end",
    by="symbol",
).collect()
```

For overlapping intervals where each match should produce a row, use Polars'
`LazyFrame.join_where` instead.

## Combine sources with coordinated filter pushdown

`pushdown_combine` builds a single `LazyFrame` from several named sources plus a `combine`
function. When the result is filtered, each source receives a *transformed* version of
the filter described by its `FilterSpec` — a renamed column, an expanded date range, or
a remapped value — and the original filter is re-applied after `combine` runs.

```python
from datetime import timedelta
from polars_io_tools import pushdown_combine, FilterSpec

lf = pushdown_combine(
    sources={
        "prices": (prices_lf, {"date": FilterSpec(), "id": FilterSpec()}),
        "signals": (signals_lf, {
            "date": FilterSpec(lookback=timedelta(days=5)),   # fetch 5 extra days
            "id": FilterSpec(source_col="identifier"),         # different column name
        }),
    },
    combine=lambda s: s["prices"].join(s["signals"], on=["date", "id"]),
)

result = lf.filter(pl.col("date") > pl.date(2024, 1, 1)).collect()
```

Here the `signals` source is asked for five extra days of history (so rolling
calculations in `combine` are correct) and filtered on its `identifier` column, while the
final output is trimmed back to exactly the requested dates. `FilterSpec` also accepts a
`lookahead` and a `value_mapping` (a dict or callable) for translating filter values.

## Concatenate frames and prune by identifier

`concat_named` vertically concatenates a dictionary of frames, adding identifier columns
derived from the keys. Unlike `pl.concat`, a filter on an identifier column only
materializes the frames that match — a workaround for
[pola-rs/polars#24782](https://github.com/pola-rs/polars/issues/24782).

```python
from polars_io_tools import concat_named

lf1 = pl.LazyFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
lf2 = pl.LazyFrame({"a": [7, 8, 9], "b": [10, 11, 12]})

# Only lf1 is materialized; lf2 is pruned by the filter.
concat_named({("foo",): lf1, ("bar",): lf2}, ["source"]).filter(
    pl.col("source") == "foo"
).collect()
```

## Reshape without losing pushdown

Polars' lazy `pivot` and `unpivot` block optimizations that are logically sound: a
downstream selection of a few pivoted columns, or a filter on the `unpivot` `variable`
column, cannot be turned back into an upstream row filter or column projection.
`pushdown_pivot` and `pushdown_unpivot` re-expose the reshape output as registered IO
sources so the optimizer pushes those projections and predicates into the source.

```python
from polars_io_tools import pushdown_unpivot

wide = pl.LazyFrame({"id": [1, 2, 3], "A": [10, 20, 30], "B": [100, 200, 300]})

# filter(variable == "A") becomes an upstream projection of just [id, A].
pushdown_unpivot(wide, index="id").filter(pl.col("variable") == "A").collect()
```

```python
from polars_io_tools import pushdown_pivot

long = pl.LazyFrame({
    "name": ["A", "A", "B", "B"],
    "subject": ["m", "p", "m", "p"],
    "score": [1, 2, 3, 4],
})

# Selecting [name, m] pushes the row filter `subject == "m"` into the source.
pushdown_pivot(
    long, "subject", on_columns=["m", "p"], index="name", values="score",
).select(["name", "m"]).collect()
```

`on_columns` pins the output schema. By default `pushdown_pivot` stays correct on sparse
data by recovering index values the synthesized filter would drop; pass `dense_on=True` to
skip that recovery scan when every index value is known to be present for every `on` value.

## Apply rolling windows without losing pushdown

`ts_with_columns` lets window, cumulative, and forward-fill expressions keep filter
pushdown by widening time-column filters with a `lookback`/`lookahead`, computing the
expressions, then re-applying the original filter. See
[Getting Started](Getting-Started#step-3--keep-pushdown-through-a-rolling-window) for a
worked example.

## Cache results across iterations

`cache` keeps an in-memory, per-column (optionally per-partition) cache so repeated
collects reuse already-computed columns:

```python
df = (
    pl.LazyFrame({"x": [1, 2, 3]})
    .with_columns((pl.col("x") * 2).alias("slow"))
    .piot.cache(order_by="x")
)

df.select(pl.col("slow").max()).collect()   # computes and caches "slow"
df.select(pl.col("slow").min()).collect()   # reuses the cached column
```

Pass a custom mapping (for example `diskcache.Cache(...)`) to persist across sessions,
and `partition_cols=` so that filters on partition columns restrict which partitions are
cached. `order_by` must uniquely identify each row (within each partition when partitioning)
so that columns cached in separate collects stay aligned.

## Cache to partitioned Parquet on disk or S3

`cache_parquet` materializes a `LazyFrame` to date-partitioned Parquet files. Subsequent
queries read only the partitions their predicate needs, and missing partitions are
fetched from upstream and written back.

```python
lf = prices_lf.piot.cache_parquet(
    "s3://bucket/cache/prices",
    date_column="date",
    time_unit="monthly",
)

# Reads only the matching monthly partitions, fetching any that are missing.
lf.filter(pl.col("date").is_between(pl.date(2024, 1, 1), pl.date(2024, 3, 31))).collect()
```

Use `cache_mode=CacheMode.REBUILD` to refresh partitions in the query scope while leaving
others intact, and `aws_profile=` to select S3 credentials.

## Layer a monthly cache over a daily cache

A daily cache is easy to keep current, since each day is written once it arrives, but years
of history become thousands of small files that are slow to list and read, especially on
S3. A monthly cache holds the same history in a few large files. Because the output of
`cache_parquet` is a `LazyFrame`, it can be the upstream of another `cache_parquet`, so the
monthly cache can be built from the daily one without querying the original source again,
and readers can use monthly files where they exist and daily files for the rest.

Before cache-only compaction, verify that the daily cache contains complete, current data
for each whole month selected. `CACHE_ONLY` skips missing daily files; neither file
presence nor `final_after` proves completeness. If coverage is uncertain, populate or
rebuild the daily cache from the source first, or skip that month.

```python
from datetime import timedelta

from polars_io_tools import CacheMode

def daily(cache_mode=CacheMode.CACHE):
    return prices_lf.piot.cache_parquet(
        "s3://bucket/cache/prices_daily", date_column="date", time_unit="daily",
        cache_mode=cache_mode,
    )

def monthly(upstream, cache_mode=CacheMode.CACHE):
    return upstream.piot.cache_parquet(
        "s3://bucket/cache/prices_monthly", date_column="date", time_unit="monthly",
        cache_mode=cache_mode, ttl=timedelta(hours=24), final_after=timedelta(days=1),
    )

history = pl.col("date").is_between(pl.date(2020, 1, 1), pl.date(2024, 12, 31))

# Compact months with verified complete, current daily coverage.
monthly(daily(CacheMode.CACHE_ONLY)).filter(history).collect()

# Read: use monthly files where they exist, otherwise the daily cache, which fetches
# any missing days. Nothing is written to the monthly cache.
monthly(daily(), CacheMode.READ_ONLY).filter(pl.col("date") >= pl.date(2024, 1, 1)).collect()
```

With both layers in `CacheMode.CACHE`, one query does both: it reads monthly files, falls
back to daily files, fetches what neither has, and writes monthly files for the months it
touched.

The `ttl` and `final_after` settings keep the current month up to date. A month compacted
before it ends is rebuilt from the daily cache once a day until a rewrite at least a day
after the month ends, and is kept from then on. Without these settings, compact only months
that have ended. When both layers use `CacheMode.CACHE`, give the daily layer the same
settings, because the monthly layer requests whole months and days that have no data yet
are cached empty.

Keep daily files while the monthly partition can still refresh. Delete them only after
verifying that the monthly file contains the complete month and was rewritten at least
`final_after` after the month ended (one day here), so it is finalized under the unchanged
policy. Waiting until that date without rewriting does not finalize an earlier file.
Nothing else may need the daily files, including direct readers. Keep or restore complete
upstream data before a later `REBUILD` or expiry-policy change.

## Cache in memory across a multi-branch evaluation

Polars' common-subplan elimination does not deduplicate independent references to an
IO-backed source, so a source read from several branches of one evaluation is re-executed
once per reference. `cache_memory` collects it once into an in-memory buffer and replays
that buffer on every reference, collapsing them to a single upstream execution — with no
serialization (unlike `cache`) and no Parquet round-trip (unlike `cache_parquet`).

```python
# `source` is a scan_* frame or a register_io_source plugin, possibly non-serializable.
cached = source.piot.cache_memory(schema=source.collect_schema())

# Every branch reads the shared buffer; the source is executed once, not three times.
a = cached.filter(pl.col("region") == "US")
b = cached.filter(pl.col("region") == "EU")
c = cached.group_by("sector").agg(pl.col("value").mean())
pl.collect_all([a, b, c])
```

Pass a zero-argument builder to the top-level `cache_memory(build, schema=...)` to defer an
expensive build until first collect, and a callable `schema` so `collect_schema()` resolves
without running it. The buffer is reclaimed when `cached` is dropped.

## Control pushdown explicitly

Two helpers give you manual control when the optimizer's defaults are not what you want:

- `filter_no_pushdown` applies a filter that the optimizer will **not** push down —
  useful when a predicate cannot be translated to an external source, or when pushdown
  would interfere with common sub-plan elimination (for example in a self-join against a
  filtered copy of the frame).
- `with_columns_topo` adds columns in dependency order, batching independent expressions
  into the same `with_columns` call so they can run in parallel even when later columns
  reference earlier ones.

```python
# Keep this predicate from being pushed into a source.
lf.piot.filter_no_pushdown(pl.col("score") > 0.9)

# Add columns where later ones depend on earlier ones.
lf.piot.with_columns_topo([
    (pl.col("x") + 1).alias("b"),
    (pl.col("b") * 2).alias("c"),   # depends on b
])
```

## Keep a known sort order through a custom source

From Polars 1.40.0, a frame Polars knows is sorted (e.g. after `set_sorted`) skips a later
`sort` on the same key. A custom IO source hides that order from Polars, even if the source
keeps it. `known_sorted` checks the input's plan so you can carry the hint over:

```python
from polars_io_tools import known_sorted

out = my_order_preserving_source(lf)
if known_sorted(lf, "t"):
    out = out.set_sorted("t")
```

A wrong `set_sorted` hint silently gives wrong results, so only add it when the source
really keeps the order. To find which direction Polars knows, use `known_sortedness`:

```python
from polars_io_tools import known_sortedness

known = known_sortedness(lf, "t")  # e.g. Sortedness(descending=[True], nulls_last=[False])
if known is not None:
    out = out.set_sorted("t", **known._asdict())
```

## See also

- [Distributed Execution](Distributed-Execution) — scale these queries across Ray.
- [API Reference](API-Reference) — full signatures.
- [Concepts](Concepts) — why these operations preserve pushdown.
