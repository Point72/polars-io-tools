"""Polars behavior that changed between Polars versions, listed in one table.

A test that depends on such a behavior calls ``polars_has("name")`` instead of comparing version strings, so each
change is written down once, with the first Polars version that has it.
"""

import polars as pl
import pytest
from packaging.version import Version

POLARS_VERSION = Version(pl.__version__)

# behavior name -> (first Polars version with the behavior, what the behavior is)
POLARS_BEHAVIORS: dict[str, tuple[str, str]] = {
    "time_partition_subsecond": ("1.38.0", "a Time partition key keeps sub-second precision in its path"),
    "full_projection_not_pushed": ("1.39.0", "selecting every column of a source pushes no projection to it"),
    "pushes_ns_equality_as_is_between": ("1.39.0", "a microsecond literal equal to a nanosecond column reaches the source as is_between"),
    "handles_long_chains": ("1.41.0", "an expression chain of thousands of terms no longer overflows the stack"),
    "join_asof_null_by_unmatched": ("1.44.0", "join_asof no longer matches a null by key"),
    "cross_joins_filtered_sources": ("1.44.0", "a cross join of two IO sources filtered on a null key returns the right rows"),
    "is_in_coerces_temporal_units": ("2.0.0", "is_in compares a temporal list in the column's unit, as equality does (polars#22824)"),
    "ns_literal_min_overflows": ("2.1.0", "re-reading a nanosecond literal near the Int64 minimum overflows"),
    "pushes_widening_cast": ("2.1.0", "a filter above a widening cast reaches the source (polars#23369)"),
    "pushes_forward_asof_filter": ("2.1.0", "a filter after a forward join_asof reaches the right source"),
    "simplifies_eq_true": ("2.1.0", "a filter col == True reaches the source as col"),
    "reads_empty_delta_partitions_as_null": ("2.2.0", "scan_delta reads an empty string partition value as null, from the Delta log, not as ''"),
}


def polars_has(name: str) -> bool:
    """Whether the installed Polars has the behavior ``name``."""
    return POLARS_VERSION >= Version(POLARS_BEHAVIORS[name][0])


def xfail_unless_polars_has(name: str, reason: str = "") -> pytest.MarkDecorator:
    """A pytest mark: the test must fail on Polars versions without the behavior ``name`` and pass on the others."""
    since, what = POLARS_BEHAVIORS[name]
    return pytest.mark.xfail(not polars_has(name), reason=reason or f"needs Polars >= {since}: {what}", strict=True)


def xfail_if_polars_has(name: str, reason: str = "") -> pytest.MarkDecorator:
    """A pytest mark: the test must fail on Polars versions with the behavior ``name`` and pass on the others."""
    since, what = POLARS_BEHAVIORS[name]
    return pytest.mark.xfail(polars_has(name), reason=reason or f"fails from Polars {since}: {what}", strict=True)
