"""Internal Polars feature flags.

This module centralizes version-based feature toggles for Polars.
It is intentionally internal (underscore-prefixed) and not re-exported.
"""

import polars as pl
from packaging import version

POLARS_GE_2 = version.parse(pl.__version__).major >= 2

# Polars 1.38.0 unified the partition interface
POLARS_HAS_PARTITION_BY = version.parse(pl.__version__) >= version.parse("1.38.0")

# Polars 1.42.0 started percent-decoding the paths of file:// URIs when it scans them.
# Earlier versions look for the literal path, so a percent-encoded cache file path is not found.
POLARS_DECODES_FILE_URIS = version.parse(pl.__version__) >= version.parse("1.42.0")

# Nested streaming IO-source collection is enabled only on verified runtimes.
# Earlier streaming engines can deadlock when nested caches share a small worker pool.
POLARS_STREAMING_SUPPORTS_NESTED_IO_PLUGIN = version.parse(pl.__version__) >= version.parse("1.43.2")

# Polars 1.40.0 started dropping a sort from the plan when it already knows the frame is sorted, e.g. after set_sorted.
# known_sorted and known_sortedness need this version.
POLARS_ELIDES_SORTED_SORTS = version.parse(pl.__version__) >= version.parse("1.40.0")

# Polars 1.40.0 skips the files of a Delta table that a filter cannot match by their partition values and their file
# statistics together (polars#27102), and reads deletion vectors. Before it, scan_delta lists the files of the matching
# partitions itself, with the code in _legacy/delta_pruning_pre_1_40.py.
POLARS_PRUNES_DELTA_FILES = version.parse(pl.__version__) >= version.parse("1.40.0")

# Polars 2.0.0 added LazyFrameResolver, which returns a LazyFrame that polars inlines and optimizes in place of a Python
# IO source, so the plan behind pushdown_combine, ts_with_columns, pushdown_pivot, pushdown_unpivot, concat_named, cache
# and cache_memory shows in explain(). Polars 2.0.x panics before calling a resolver when a filter compares a
# Categorical or Enum column with a Series literal, so these features use resolvers from 2.1.0.
POLARS_HAS_LAZYFRAME_RESOLVER = version.parse(pl.__version__) >= version.parse("2.1.0")

# Polars 2.2.0 added pl.scan_database (unstable, installed with the polars[database] extra), which pushes filters,
# columns and row limits into the SQL it sends. scan_db reads with it when called with use_polars_scan_database=True.
# It cannot read in partitions yet (polars#30957), so it does not replace scan_db.
POLARS_HAS_SCAN_DATABASE = version.parse(pl.__version__) >= version.parse("2.2.0")

# Polars 2.1.0 pushes a filter on the on column of a join_asof to the right frame, widened by the tolerance and strategy,
# which is what filtered_join_asof does. It also widens string and integer tolerances, and pushes a one-sided bound when
# there is no tolerance.
POLARS_PUSHES_ASOF_FILTERS = version.parse(pl.__version__) >= version.parse("2.1.0")

# NOTE, polars 1.42.x: 1.42.0 and 1.42.1 panic ("scalar ordering for mixed dtypes Datetime and Date") on a filter that
# compares one column with dates and, in an is_between, with datetimes, or the reverse. pushdown_combine can build such
# a filter by adding its own bounds to the query's, so on these versions it pushes nothing for such a column. Earlier
# versions and 1.43.2 are not affected. 1.43.0 and 1.43.1 were yanked from PyPI and are untested, so they count as
# affected. Delete this flag and its uses in pushdown_combine.py once 1.42.x is no longer supported.
POLARS_PANICS_ON_MIXED_TEMPORAL_BETWEEN = version.parse("1.42.0") <= version.parse(pl.__version__) < version.parse("1.43.2")

# Before polars 1.43.2, a sink run by the in-memory engine (the default for partitioned sinks) drops the predicate of
# a nested loop join and writes every row pair (polars#27922). Such joins include a join_where on a != b, and a cross
# join filtered by an | of conditions on both sides. Check for "NESTED LOOP JOIN" in the optimized plan.
# NOTE, polars 1.42.x: 1.42.0 does not fix this fully. 1.42.0 and 1.42.1 still drop the predicate when the query reuses
# the join or the cross join under it, e.g. in a self-join or a concat of two filters of one cross join, so they need
# the workaround too.
POLARS_SINK_DROPS_JOIN_PREDICATES = version.parse(pl.__version__) < version.parse("1.43.2")

__all__ = ()
