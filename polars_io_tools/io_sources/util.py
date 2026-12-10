from __future__ import annotations

import functools
import inspect
import logging
import math
import operator
import os
import socket
import uuid
from collections.abc import Callable, Hashable, Iterator, Sequence
from datetime import date, datetime, timedelta
from enum import Enum
from graphlib import TopologicalSorter
from typing import Any, NamedTuple
from urllib.parse import parse_qs, urlparse

import polars as pl
import portion
from packaging import version

from .._compat import POLARS_GE_2, POLARS_HAS_COLLECT_BATCHES, POLARS_HAS_LAZYFRAME_RESOLVER, POLARS_STREAMING_SUPPORTS_NESTED_IO_PLUGIN

log = logging.getLogger(__name__)

__all__ = (
    "PartitionKey",
    "collect_lf_in_io_source",
    "extract_description_block",
    "filter_no_pushdown",
    "inject_description_block",
    "partition_exclusion_predicate",
    "partition_key",
    "register_io_source_with_is_pure",
    "with_columns_topo",
    "wrap_io_source_with_error_catching",
)

# A partition identified by its (column, value) pairs, sorted so the key is order-independent.
PartitionKey = tuple[tuple[str, Any], ...]


class _NaNKey(float):
    """The NaN of every partition key; NaN is unequal to itself and hashes by identity, so keys share one object."""

    def __reduce__(self):
        return _nan_key, ()


def _nan_key() -> float:
    """The shared NaN key, also on unpickling."""
    return _NAN


_NAN = _NaNKey("nan")


def partition_key(partition_values: dict[str, Hashable]) -> PartitionKey:
    """Build a :data:`PartitionKey` from a mapping of partition column to value.

    The pairs are sorted by column name so keys built from the same values are equal
    regardless of insertion order, making the result usable as a dict key or set member.
    """
    return tuple(sorted((col, _NAN if isinstance(value, float) and math.isnan(value) else value) for col, value in partition_values.items()))


def _lossy_python_key(dtype: pl.DataType) -> bool:
    """Whether distinct ``dtype`` values can be equal as Python objects (truncated to microseconds, or ignoring DST ``fold``)."""
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        return True
    return dtype == pl.Time or (isinstance(dtype, (pl.Datetime, pl.Duration)) and dtype.time_unit == "ns")


def _is_in_collection(values: list, dtype: pl.DataType) -> list | pl.Expr:
    """Collection for ``pl.col(...).is_in`` holding non-null ``values`` of a column of ``dtype``."""
    # A plain list of Decimals is inferred as Decimal(38, s), which is_in rejects
    if isinstance(dtype, pl.Decimal):
        return pl.lit(values, dtype=pl.List(dtype))
    # Python temporal values are inferred at microsecond precision, which is_in rejects or misreads on other units
    return pl.lit(pl.Series(values, dtype=dtype).implode()) if dtype.is_temporal() else values


def _membership_supported(values: list, dtype: pl.DataType) -> bool:
    """Whether ``is_in`` with these Python ``values`` means, on a column of ``dtype``, what the original predicate meant.

    Python datetimes and timedeltas are microsecond values. Against a column of another time unit Polars either rejects
    the membership or compares the values with semantics that depend on the original literal's dtype, which the Python
    values no longer carry; such memberships are not pushed.
    """
    if isinstance(dtype, (pl.Datetime, pl.Duration)) and dtype.time_unit != "us":
        return False
    if not dtype.is_temporal():
        return True
    try:
        pl.DataFrame(schema={"c": dtype}).filter(pl.col("c").is_in(_is_in_collection(values, dtype)))
    except Exception:  # noqa: BLE001 -- any rejection means no membership can be pushed
        return False
    return True


def _not_in(col: str, values: list, dtype: pl.DataType) -> pl.Expr:
    """Expression true for rows whose ``col`` value is *not* in ``values`` (null-aware).

    Reproduces ``eq_missing`` semantics — a null column value is kept unless null is itself one
    of ``values`` — while staying analyzable by the DNF contradiction detector.
    """
    # Built from is_in/is_null only: a fill_null wrapper would preserve the semantics but be
    # opaque to the DNF analyzer (defeating the skip-the-query optimization), and is_in's
    # nulls_equal argument is not available on the minimum supported Polars.
    non_null = [v for v in values if v is not None]
    not_in_non_null = pl.col(col).is_in(_is_in_collection(non_null, dtype)).not_() if non_null else pl.lit(True)
    if None in values:
        # A null column value matches the known null partition, so exclude it.
        return not_in_non_null & pl.col(col).is_not_null()
    # A null column value is not a known partition, so keep it.
    return not_in_non_null | pl.col(col).is_null()


def _exclude_row_predicate(row: dict, schema: pl.Schema) -> pl.Expr:
    """Predicate that is true for rows *not* matching a single known partition ``row``.

    Built as ``OR(col != value)`` (the negation of ``AND(col == value)``). Comparisons use
    ``ne_missing`` (and ``_not_in`` for list-valued, grouped columns) so a null partition value
    matches exactly its own rows while the expression stays analyzable for contradiction
    detection.
    """
    col_exprs = []
    for col, value in row.items():
        if schema[col] == pl.List:
            if len(value) == 0:
                continue
            elif len(value) == 1:
                col_exprs.append(pl.col(col).ne_missing(value[0]))
            else:
                col_exprs.append(_not_in(col, value, schema[col].inner))
        else:
            col_exprs.append(pl.col(col).ne_missing(value))
    if len(col_exprs) == 1:
        return col_exprs[0]
    return pl.Expr.or_(*col_exprs)


def _repeated_grouping(df: pl.DataFrame) -> pl.DataFrame:
    """Shrink a frame of partition values by repeatedly grouping on all-but-one column.

    ``is_in`` is much cheaper than a large disjunction of equalities, so we collapse repeated
    values into per-column lists to keep the resulting predicate small. Grouping stops as soon
    as a pass no longer reduces the row count.
    """
    if df.is_empty():
        return df

    columns = df.columns
    last_df = None
    for idx, col in enumerate(columns):
        if df.schema[col] == pl.List:
            agg_func = pl.col(col).explode().unique().sort()
        else:
            agg_func = pl.col(col).unique().sort()
        new_df = df.group_by(
            columns[:idx] + columns[idx + 1 :],
        ).agg(agg_func)
        if last_df is not None and new_df.height == last_df.height:
            return df
        last_df = df
        df = new_df
    return df


def _exclusion_from_frame(df: pl.DataFrame) -> pl.Expr | None:
    """Build ``~OR(AND(col == value))`` from a frame whose rows are known partitions.

    Rows matching any known partition are excluded. Columns may be scalar or list-valued
    (the latter collapsing to ``is_in``). Returns ``None`` for an empty frame.
    """
    if df.is_empty():
        return None
    schema = df.schema
    if len(schema) == 1:
        col_name, dtyp = next(iter(schema.items()))
        vals = df.select(col_name).to_series().to_list()
        if len(vals) == 1:
            inner_vals = vals[0]
            if isinstance(inner_vals, list):
                if len(inner_vals) == 0:
                    return None
                elif len(inner_vals) == 1:
                    return pl.col(col_name).ne_missing(inner_vals[0])
                else:
                    return _not_in(col_name, inner_vals, dtyp.inner)

    row_exprs = []
    for row in df.iter_rows(named=True):
        row_exprs.append(_exclude_row_predicate(row, schema))

    if len(row_exprs) == 1:
        return row_exprs[0]

    return pl.Expr.and_(*row_exprs)


def partition_exclusion_predicate(known: pl.DataFrame, cols: Sequence[str]) -> pl.Expr | None:
    """Predicate that keeps only rows *not* in any of the given partition combinations.

    ``known`` holds already-known partition values and ``cols`` names the partition columns.
    The result excludes every row whose partition matches one already present — equivalent to
    ``~OR(AND(col == value))`` over the distinct combinations — or ``None`` when there is
    nothing to exclude. Comparisons are null-safe (``ne_missing``/``is_null``), so a null
    partition value excludes exactly its own rows, while staying analyzable for contradiction
    detection. A single column collapses to ``~col.is_in(values)``; with many combinations the
    expression is shrunk by repeated grouping before it is built.

    This is the single builder shared by the column, in-memory, and Parquet caches so the
    "restrict a query to only the not-yet-cached partitions" logic lives in one place with one
    consistent (null-safe, analyzable) behavior.
    """
    cols = list(cols)
    if not cols or known.is_empty():
        return None
    known = known.select(cols)
    if known.is_empty():
        return None
    if len(cols) > 1:
        grouped = _repeated_grouping(known)
    else:
        grouped = known.select(pl.implode(cols[0]))
    return _exclusion_from_frame(grouped)


def optional_deps_error(feature: str) -> ModuleNotFoundError:
    """Build the error raised when an optional feature's dependencies are not installed."""
    return ModuleNotFoundError(
        f"polars-io-tools {feature} requires optional dependencies that are not installed; install them with: pip install polars-io-tools[full]"
    )


def collect_lf_in_io_source(
    lf: pl.LazyFrame,
    batch_size: int | None,
) -> Iterator[pl.DataFrame]:
    """Collect a LazyFrame from inside a ``register_io_source`` callback.

    Yields a single DataFrame when ``batch_size`` is ``None`` and one or more DataFrames of approximately ``batch_size`` rows otherwise.

    This helper centralizes the streaming-vs-non-streaming choice for io_source callbacks. On older polars runtimes it avoids
    ``LazyFrame.collect_batches`` whenever the polars thread pool only has a single worker, because calling ``collect_batches`` from inside an io_source
    callback under ``POLARS_MAX_THREADS=1`` deadlocked polars' Rayon scheduler when the outer plan involved a join with a pushed-down predicate. That
    deadlock is fixed on verified runtimes (``POLARS_STREAMING_SUPPORTS_NESTED_IO_PLUGIN``, polars >= 1.43.2), where ``collect_batches`` is used
    regardless of thread count. See ``test_iosource_collect_batches_does_not_deadlock_at_threads_one`` in ``polars_io_tools/tests/io_sources/test_util.py`` for the regression test.

    When the fallback path is taken, ``LazyFrame.collect`` materializes the whole frame and ``DataFrame.iter_slices`` yields zero-copy views. Callers
    that need each yielded DataFrame to be a single contiguous chunk should apply ``.rechunk()`` themselves on the yielded values.

    The fallback is *not* memory-equivalent to ``collect_batches``: it materializes the inner LazyFrame in full before yielding the first batch,
    whereas ``collect_batches`` only holds one batch live at a time. The fallback's peak extra memory is therefore the size of the fully materialized
    inner frame; ``collect_batches``' peak is roughly ``batch_size`` rows. The regression is only meaningful when the inner frame is much larger than
    ``batch_size``; for typical io_sources whose upstream already streams in row-bounded chunks the
    inner frame is comparable to ``batch_size`` and the difference is negligible.

    On an unfixed runtime, the ``thread_pool_size() > 1`` gate is necessary but not provably sufficient: with multiple concurrent io_source callbacks the
    pool can still be saturated. It does, however, eliminate the only deadlock we have actually observed in production.
    """
    if batch_size is None:
        yield lf.collect()
        return
    use_collect_batches = POLARS_HAS_COLLECT_BATCHES and (POLARS_STREAMING_SUPPORTS_NESTED_IO_PLUGIN or pl.thread_pool_size() > 1)
    if use_collect_batches:
        yield from lf.collect_batches(chunk_size=batch_size, maintain_order=True)
    else:
        yield from lf.collect().iter_slices(n_rows=batch_size)


class StorageOptions(NamedTuple):
    """Structured storage options for clarity between backends."""

    pyarrow: dict
    polars: dict
    credential_provider: pl.CredentialProviderAWS | None


@functools.lru_cache(maxsize=16)
def _resolve_endpoint_hostname(endpoint: str) -> str:
    """Resolve the hostname in an endpoint URL to an IP address.

    This is used for on-prem object stores to avoid overloading DNS servers
    when many workers connect simultaneously at scale. Results are cached
    to avoid repeated DNS lookups.

    Args:
        endpoint (str): The endpoint URL, e.g. "http://grid:9020"

    Returns:
        str: The endpoint URL with the hostname replaced by its IP address,
            e.g. "http://10.1.2.3:9020"
    """
    parsed = urlparse(endpoint)
    hostname = parsed.hostname
    if hostname is None:
        return endpoint

    try:
        ip_address = socket.gethostbyname(hostname)
        # Reconstruct the URL with the IP address instead of the hostname
        # parsed.netloc includes host:port, so we need to replace just the host part
        if parsed.port:
            new_netloc = f"{ip_address}:{parsed.port}"
        else:
            new_netloc = ip_address

        # Rebuild the URL with the new netloc
        return f"{parsed.scheme}://{new_netloc}{parsed.path}"
    except socket.gaierror:
        log.warning("Failed to resolve hostname %s to IP address, using original endpoint", hostname)
        return endpoint


def _storage_options_for(cache_uri: str, aws_profile: str | None = None) -> StorageOptions:
    """Build storage options and credential provider for S3 access.

    Args:
        cache_uri (str): The URI of the cache, e.g. "s3://my-bucket/path/to/cache"
        aws_profile (str, optional): AWS profile name to use for credentials. If None, uses AWS_PROFILE env var or default.

    Returns:
        StorageOptions: A named tuple containing:
            - pyarrow: dict of options for PyArrow S3FileSystem (uses access_key, secret_key, endpoint_override)
            - polars: dict of options for Polars/Deltalake (uses aws_access_key_id, aws_secret_access_key, endpoint_url)
            - credential_provider: CredentialProviderAWS instance or None for local filesystems
    """
    parsed = urlparse(cache_uri)
    if parsed.scheme not in {"s3", "s3a"}:
        return StorageOptions({}, {}, None)  # local filesystem

    try:
        import boto3
    except ImportError as exc:
        raise optional_deps_error("S3 support") from exc

    session = boto3.Session(profile_name=aws_profile)
    creds = session.get_credentials()

    # Check for endpoint in query string first, then environment variables
    endpoint = parse_qs(parsed.query).get("endpoint_override", [None])[0]
    if endpoint is None:
        endpoint = os.getenv("AWS_ENDPOINT_URL") or os.getenv("AWS_S3_ENDPOINT")

    pyarrow_opts, polars_opts = {}, {}

    if creds is not None:
        pyarrow_opts.update(
            {
                "access_key": creds.access_key,
                "secret_key": str(creds.secret_key),
                **({"session_token": str(creds.token)} if creds.token else {}),
            }
        )
        polars_opts.update(
            {
                "aws_access_key_id": creds.access_key,
                "aws_secret_access_key": str(creds.secret_key),
                **({"aws_session_token": str(creds.token)} if creds.token else {}),
            }
        )
    if session.region_name:
        # Only add this for pyarrow, as polars/deltalake does not use this key
        pyarrow_opts["region"] = session.region_name

    # Create credential provider - it may have additional endpoint info
    credential_provider = pl.CredentialProviderAWS(
        profile_name=(aws_profile or os.getenv("AWS_PROFILE")),
        **({} if POLARS_GE_2 else {"_storage_options_has_endpoint_url": endpoint is not None}),
    )

    # If endpoint not already set, try to get it from the credential provider
    if endpoint is None and hasattr(credential_provider, "_storage_update_options"):
        cred_opts = credential_provider._storage_update_options()
        endpoint = cred_opts.get("endpoint_url")

    if endpoint:
        endpoint = _resolve_endpoint_hostname(endpoint)

    # Set endpoint in both option dicts with appropriate keys
    if endpoint:
        pyarrow_opts["endpoint_override"] = endpoint
        polars_opts["endpoint_url"] = endpoint
        # delta-rs/object_store requires allow_http for non-HTTPS endpoints
        if endpoint.startswith("http://"):
            polars_opts["allow_http"] = "true"

    return StorageOptions(pyarrow_opts, polars_opts, credential_provider)


def extract_description_block(description: str | None, name: str) -> str | None:
    """Extract a named block from a Delta metadata description.

    Looks for a section delimited by `[name:begin]` and `[name:end]`, and
    returns the first non-empty line inside the block (trimmed). Returns None
    if the block is not found.
    """
    if not description:
        return None
    begin_tag = f"[{name}:begin]"
    end_tag = f"[{name}:end]"
    if begin_tag not in description or end_tag not in description:
        return None
    block = description.split(begin_tag, 1)[1].split(end_tag, 1)[0]
    payload = block.strip().splitlines()[0] if block.strip() else ""
    return payload or None


def inject_description_block(description: str | None, name: str, payload: str) -> str:
    """Append a named block to a Delta metadata description.

    Produces a block in the form:

    [name:begin]\n
    payload\n
    [name:end]

    and appends it to the existing description (or starts a new string).
    """
    desc = description or ""
    block = f"\n[{name}:begin]\n{payload}\n[{name}:end]"
    return desc + block


def filter_no_pushdown(
    self: pl.LazyFrame, expressions: list[pl.Expr] | pl.Expr | tuple[pl.Expr] | set[pl.Expr], _disable_optimizations: bool = False
) -> pl.LazyFrame:
    """
    Pipe to apply one or more filters without allowing predicate pushdown.

    This materializes each provided filter expression as a temporary boolean
    column, applies a combined filter on those booleans, then drops the
    temporary columns. Because the filter is expressed over derived columns,
    the optimizer will not push it below the projection that creates them,
    avoiding interference with CSE (common sub-plan elimination) and other pushdown-sensitive operations. CSE is sensitive to pushdown because as of
    polars 1.33.0, predicate pushdown is preferred by the optimizer, so pushed down
    predicates could prevent CSE (such as in a self-join with a filtered version of our LazyFrame)

    NOTE: In most cases, predicate pushdown is good and unless there's a specific reason to disable it, it should be left enabled. Thus, generally the native Polars `.filter` function on LazyFrames is preferred over this function.

    Args:
        frame: A `pl.DataFrame` or `pl.LazyFrame`.
        *filters: One or more `pl.Expr` filter expressions, or a single list/tuple of
            such expressions.

    Returns:
        Same type as `frame` (eager or lazy), with the filters applied but not
        pushed down.
    """
    if _disable_optimizations:
        return self.filter(expressions)

    if not isinstance(expressions, (list, tuple, set)):
        expressions = [expressions]
    elif isinstance(expressions, set):
        expressions = list(expressions)

    if not expressions:
        return self

    # Combine all expressions with AND into a single temporary column
    if len(expressions) == 1:
        combined_expr = expressions[0]
    else:
        combined_expr = pl.all_horizontal(expressions)

    tmp_col = "__cpl_np_combined__"
    out = self.with_columns(combined_expr.alias(tmp_col))
    out = out.filter(pl.col(tmp_col).eq(pl.lit(True)))
    out = out.drop(tmp_col)
    return out


def _format_arg_for_error(arg):
    """Format an argument for error messages, converting pl.Expr to full string representation."""
    if isinstance(arg, pl.Expr):
        return str(arg)
    return arg


def _format_args_for_error(args: tuple) -> tuple:
    """Format args tuple for error messages, converting pl.Expr instances to strings."""
    return tuple(_format_arg_for_error(arg) for arg in args)


def _format_kwargs_for_error(kwargs: dict) -> dict:
    """Format kwargs dict for error messages, converting pl.Expr instances to strings."""
    return {key: _format_arg_for_error(value) for key, value in kwargs.items()}


def wrap_io_source_with_error_catching(io_source, identifier: str = "", *, error_type: type[Exception] = RuntimeError):
    """
    Wrap an IO source function with comprehensive error catching and reporting.

    This wrapper catches any exceptions thrown by the io_source function and
    provides detailed error information including stack traces, arguments, and
    context. Useful when working with `register_io_source` where optimizer
    rewrites can obscure the provenance of failures.

    Args:
        io_source (callable): The IO source function to wrap

    Returns:
        callable: A wrapped version of the IO source function with error catching
    """
    import functools
    import traceback

    @functools.wraps(io_source)
    def error_catching_io_source(*args, **source_kwargs):
        """Wrapper that catches and reports detailed errors from the io_source."""
        try:
            yield from io_source(*args, **source_kwargs)
        except Exception as e:
            try:
                error_message = str(e)
            except Exception:  # noqa: BLE001
                error_message = "<exception str() failed>"
            # Build comprehensive error information
            io_source_name = getattr(io_source, "__name__", str(io_source))
            # Convert all pl.Expr instances to their full string representation
            # so error messages show complete expressions instead of truncated repr
            args_str = _format_args_for_error(args)
            kwargs_str_dict = _format_kwargs_for_error(source_kwargs)

            error_msg = f"""
=== IO SOURCE ERROR ===
Function: {io_source_name}
Identifier: {identifier}
Error Type: {type(e).__name__}
Error Message: {error_message}

Call Arguments:
  args: {args_str}
  kwargs: {kwargs_str_dict}

Full Stack Trace:
{traceback.format_exc()}
========================
"""

            # Re-raise with enhanced context (no logging to avoid unsuppressible error logs)
            raise error_type(f"IO Source '{io_source_name}' failed: {error_message} with detailed error information:\n{error_msg}") from e

    return error_catching_io_source


@functools.cache
def _register_io_source_supports_explain_labels() -> bool:
    """Whether ``register_io_source`` accepts ``explain_name`` / ``explain_detail``."""
    from polars.io.plugins import register_io_source

    return {"explain_name", "explain_detail"} <= inspect.signature(register_io_source).parameters.keys()


def _format_fact(value: Any) -> str:
    if isinstance(value, timedelta):
        if value < timedelta(0):
            return f"-{_format_fact(-value)}"
        seconds, microseconds = divmod(value // timedelta(microseconds=1), 1_000_000)
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        days, hours = divmod(hours, 24)
        parts = zip((days, hours, minutes, seconds, microseconds), ("d", "h", "m", "s", "us"))
        return "".join(f"{amount}{unit}" for amount, unit in parts if amount) or "0s"
    if isinstance(value, list | tuple):
        return ", ".join(_format_fact(item) for item in value)
    if isinstance(value, Enum):
        return value.value if isinstance(value.value, str) else value.name.lower()
    return str(value)


def _location_fact(location: Any) -> str | None:
    """A path or URI as an ``explain_detail`` fact, without a user, password or query string, which can hold credentials
    (e.g. an Azure SAS token). None for anything else, such as an open table object."""
    if not isinstance(location, str | os.PathLike):
        return None
    parsed = urlparse(os.fspath(location))
    if not parsed.scheme or not parsed.netloc:
        return os.fspath(location)
    return parsed._replace(netloc=parsed.netloc.rpartition("@")[2], query="", fragment="").geturl()


def _explain_detail_or_facts(description: str | None, **facts: Any) -> str | None:
    """``description`` if given, else the static facts about a source, e.g. ``on=id, date; how=inner``.

    It is the ``explain_detail`` of a source that combines other frames, so that ``explain()`` and the OpenTelemetry span
    tell its instances apart. Facts that are None or empty are left out.
    """
    if description is not None:
        return description
    shown = [f"{key}={_format_fact(value)}" for key, value in facts.items() if value is not None and value != [] and value != ()]
    return "; ".join(shown) or None


if POLARS_HAS_LAZYFRAME_RESOLVER:
    from polars.lazyframe.resolver import LazyFrameResolver, ResolvedLazyFrameProps

    class _PlanResolver(LazyFrameResolver):
        def __init__(
            self,
            build: Callable[[pl.Expr | None, list[str] | None], pl.LazyFrame],
            schema: Callable[[], Any],
            always_resolve: bool = False,
            cse_token: object = None,
        ) -> None:
            self._build = build
            self._schema = schema
            self._always_resolve = always_resolve
            self._cse_token = cse_token

        def schema(self) -> Any:
            try:
                return self._schema()
            except Exception as e:
                raise pl.exceptions.ComputeError(f"{type(self).__name__} failed: {e.__class__.__name__}: {e}") from e

        def cse_eq(self, other: object) -> bool:
            return self._cse_token is not None and isinstance(other, _PlanResolver) and other._cse_token is self._cse_token

        def resolve_lazyframe(
            self,
            *,
            projection: list[str] | None,
            limit: int | None,
            filters: list[Any],
            filter_columns: list[str],
            filter_drop_columns_idx: int | None,
            existing_resolved_version_key: str | None,
        ) -> tuple[pl.LazyFrame, ResolvedLazyFrameProps]:
            predicate = functools.reduce(operator.and_, (f.expr for f in filters)) if filters else None
            columns = None if projection is None else list(dict.fromkeys([*projection, *filter_columns]))
            try:
                lf = self._build(predicate, columns)
            except Exception as e:
                raise pl.exceptions.ComputeError(f"{type(self).__name__} failed: {e.__class__.__name__}: {e}") from e
            if predicate is not None:
                lf = lf.filter(predicate)
            if columns is not None:
                lf = lf.select(columns) if columns else lf.drop("*")
            if limit is not None:
                lf = lf.head(limit)
            version_key = uuid.uuid4().hex if self._always_resolve else None
            return lf, ResolvedLazyFrameProps(version_key=version_key, applied_filters=range(len(filters)))

    class _PushdownCombineResolver(_PlanResolver):
        pass

    class _TsWithColumnsResolver(_PlanResolver):
        pass

    class _PushdownPivotResolver(_PlanResolver):
        pass

    class _PushdownUnpivotResolver(_PlanResolver):
        pass

    class _ConcatNamedResolver(_PlanResolver):
        pass

    class _CacheResolver(_PlanResolver):
        pass

    class _CacheMemoryResolver(_PlanResolver):
        pass

    class _FilteredJoinResolver(_PlanResolver):
        pass

    _PushdownCombineResolver.__name__ = "pushdown_combine"
    _TsWithColumnsResolver.__name__ = "ts_with_columns"
    _PushdownPivotResolver.__name__ = "pushdown_pivot"
    _PushdownUnpivotResolver.__name__ = "pushdown_unpivot"
    _ConcatNamedResolver.__name__ = "concat_named"
    _CacheResolver.__name__ = "cache"
    _CacheMemoryResolver.__name__ = "cache_memory"
    _FilteredJoinResolver.__name__ = "filtered_join"
    _PLAN_RESOLVERS = {
        cls.__name__: cls
        for cls in (
            _PushdownCombineResolver,
            _TsWithColumnsResolver,
            _PushdownPivotResolver,
            _PushdownUnpivotResolver,
            _ConcatNamedResolver,
            _CacheResolver,
            _CacheMemoryResolver,
            _FilteredJoinResolver,
        )
    }


def _register_plan(
    build: Callable[[pl.Expr | None, list[str] | None], pl.LazyFrame],
    schema: Callable[[], Any],
    explain_name: str,
    *,
    always_resolve: bool = False,
    cse_token: object = None,
) -> pl.LazyFrame:
    """A LazyFrame whose plan is ``build(predicate, columns)`` for each query, shown in ``explain()`` as ``explain_name``.

    Polars reuses the plan for repeated identical queries unless ``always_resolve``, which builds it again on every
    ``collect()`` and ``explain()`` for features whose plan depends on state that changes. References whose resolvers
    share a ``cse_token`` are resolved and run once per query.
    """
    return _PLAN_RESOLVERS[explain_name](build, schema, always_resolve, cse_token).lazy()


def _limit_before_filter(io_source):
    """Read ``n_rows`` source rows before applying ``predicate`` when Polars passes both.

    Polars passes both for ``head(n).filter(p)`` and does not re-apply either, so ``n_rows`` counts rows before the
    filter. Readers apply their row limit after the predicate, so this wrapper never passes them both. It reads the
    requested columns and the predicate's, so that the projection still reaches the reader.
    """

    @functools.wraps(io_source)
    def source(with_columns, predicate, n_rows, batch_size):
        if predicate is None or n_rows is None:
            return io_source(with_columns, predicate, n_rows, batch_size)
        read_columns = None if with_columns is None else list(dict.fromkeys([*with_columns, *predicate.meta.root_names()]))
        frames = (df.filter(predicate) for df in io_source(read_columns, None, n_rows, batch_size))
        return frames if with_columns is None else (df.select(with_columns) for df in frames)

    return source


def register_io_source_with_is_pure(
    io_source,
    schema,
    wrap_with_error_catching: bool = True,
    explain_name: str | None = None,
    explain_detail: str | None = None,
    **kwargs,
):
    """
    Register an io source with is_pure=True if Polars version >= 1.33.1.

    Wraps `polars.io.plugins.register_io_source`, adding `is_pure=True` for
    Polars versions that support it (1.33.1+). Optionally wraps the source
    with `wrap_io_source_with_error_catching` for better diagnostics.

    The collection engine decides whether pure scans are reused; ``is_pure``
    does not guarantee a single physical execution. With error catching enabled,
    exceptions raised during source execution surface as
    ``polars.exceptions.ComputeError`` with diagnostic context, including
    exceptions raised by nested adapter code.

    Each source execution is instrumented with OpenTelemetry: one
    ``io_source.execute[<explain_name>]`` span recording its pull latency. This
    is a no-op unless the application has configured an OpenTelemetry SDK, so it
    is always installed and costs nothing when telemetry is not in use. It can
    be disabled with ``OTEL_PYTHON_INSTRUMENTATION_POLARS_IO_TOOLS_ENABLED=false``
    (the wrapper is then not installed, so there is zero overhead).
    ``explain_name`` names the span -- low cardinality, defaulting to the source
    function's name; ``explain_detail`` is a free-form per-instance description.
    On Polars builds that accept them, both are forwarded to the scan so its
    registered identity and description match the span's.

    Args:
        io_source (callable): The IO source function
        schema (dict, pl.Schema, or callable returning either): The schema for the IO source. May be passed as an eagerly-resolved
            ``dict`` / ``pl.Schema``, or as a zero-argument callable returning
            one of those. Passing a callable defers schema resolution until
            Polars actually needs it (typically at collect time), which avoids
            forcing ``collect_schema()`` on input LazyFrames at construction.
            Callable schemas require Polars >= 1.22.0.
        explain_name: Low-cardinality label (the source kind, e.g. ``scan_db``) naming the scan and the span; defaults to the source function's name.
        explain_detail: Optional free-form per-instance description shown as the scan's ``explain_detail`` and attached to the span (e.g. the table / collection / query).
        **kwargs: Additional keyword arguments to pass to register_io_source

    Returns:
        pl.LazyFrame: A LazyFrame with the registered IO source
    """
    from polars.io.plugins import register_io_source

    from .profiling import _instrumentation_enabled, source_identity, wrap_io_source_with_profiling

    original_io_source = io_source

    # Check if Polars version supports is_pure parameter (1.33.1+)
    if version.parse(pl.__version__) >= version.parse("1.33.1"):
        kwargs.setdefault("is_pure", True)

    # Resolve the identity from the *original* callable -- error-catching wraps it
    # in a generic closure that would otherwise mask distinct sources -- and use
    # it consistently for the scan's ``explain_name`` and the profiling span.
    name = source_identity(original_io_source, explain_name)
    if _register_io_source_supports_explain_labels():
        kwargs.setdefault("explain_name", name)
        if explain_detail is not None:
            kwargs.setdefault("explain_detail", explain_detail)

    # Profile the original source directly (innermost) so timing excludes eager
    # pre-iterator work and ``close()`` reaches the real iterator; error-catching
    # then decorates the profiled source. Skipping the wrapper entirely when
    # instrumentation is disabled keeps the disabled path zero-overhead.
    if _instrumentation_enabled():
        io_source = wrap_io_source_with_profiling(
            io_source,
            schema=schema,
            explain_name=name,
            explain_detail=explain_detail,
        )
    if wrap_with_error_catching:
        io_source = wrap_io_source_with_error_catching(io_source, error_type=pl.exceptions.ComputeError if POLARS_GE_2 else RuntimeError)
    return register_io_source(_limit_before_filter(io_source), schema=schema, **kwargs)


def with_columns_topo(lf: pl.LazyFrame, exprs: list[pl.Expr]) -> pl.LazyFrame:
    """
    Apply expressions to a LazyFrame in topological order, batching
    independent expressions into the same `with_columns` call to encourage
    parallel execution.

    NOTE: `with_columns_topo` currently only supports expressions with 1 output per expression (but optionally many input columns). Particularly, this means implicit or explicit selector usage is not supported.
    Implicit selector example (unsupported):
        - `pl.col("a", "b") + 1`
    Explicit selector example (unsupported):
        - `polars.selectors.numeric() + 1`

    Example:
        Simple dependency using alias:

        >>> lf = pl.LazyFrame({"b": [1, 2]})
        >>> out = with_columns_topo(
        ...     lf,
        ...     [
        ...         (pl.col("b2") + 1).alias("a2"),   # depends on b2
        ...         (pl.col("b") + 1).alias("b2"),    # base expression
        ...     ],
        ... )
        >>> out.select(["b2", "a2"]).collect()
        shape: (2, 2)
        ┌─────┬─────┐
        │ b2  ┆ a2  │
        │ --- ┆ --- │
        │ i64 ┆ i64 │
        ╞═════╪═════╡
        │ 2   ┆ 3   │
        │ 3   ┆ 4   │
        └─────┴─────┘

        Multiple-input, single-output dependency:

        >>> lf = pl.LazyFrame({"x": [1, 2, 3]})
        >>> exprs = [
        ...     (pl.col("x") + 1).alias("b"),
        ...     (pl.col("x") * 2).alias("c"),
        ...     pl.sum_horizontal(pl.col("b"), pl.col("c")).alias("d_sum"),
        ... ]
        >>> out = with_columns_topo(lf, exprs)
        >>> out.select(["b", "c", "d_sum"]).collect()
        shape: (3, 3)
        ┌─────┬─────┬───────┐
        │ b   ┆ c   ┆ d_sum │
        │ --- ┆ --- ┆ ---   │
        │ i64 ┆ i64 ┆ i64   │
        ╞═════╪═════╪═══════╡
        │ 2   ┆ 2   ┆ 4     │
        │ 3   ┆ 4   ┆ 7     │
        │ 4   ┆ 6   ┆ 10    │
        └─────┴─────┴───────┘

    Args:
        lf (pl.LazyFrame): The input LazyFrame.
        exprs (list[pl.Expr]): Expressions to add; later expressions may depend on aliases defined by earlier ones.

    Returns:
        pl.LazyFrame: The LazyFrame with expressions applied in a dependency-safe order.
    """
    # Map output name -> expression
    name_to_expr: dict[str, pl.Expr] = {}
    feature_names: set[str] = set()

    for expr in exprs:
        if expr.meta.has_multiple_outputs():
            raise ValueError(f"with_columns_topo does not support multi-output expressions, received: {expr!s}")
        name = expr.meta.output_name()
        name_to_expr[name] = expr
        feature_names.add(name)

    # Build graph as: feature -> set(dependencies that are also features)
    # Only include intra-expression dependencies so we don't schedule base columns.
    dep_graph: dict[str, set[str]] = {}
    for name, expr in name_to_expr.items():
        upstreams = set(expr.meta.root_names())
        internal_upstreams = upstreams.intersection(feature_names)
        dep_graph[name] = internal_upstreams

    ts = TopologicalSorter(dep_graph)
    ts.prepare()

    while ts:
        ready = ts.get_ready()
        lf = lf.with_columns([name_to_expr[name] for name in ready])
        ts.done(*ready)
    return lf


def _convert_interval_to_slices(
    interval: portion.Interval, max_duration: timedelta | None = None
) -> list[date | datetime | tuple[datetime, datetime]]:
    """Convert a portion interval to a list of slices each spanning at most a day

    Args:
        interval (portion.Interval): The interval to convert.
        max_duration (Optional[timedelta]):
            The maximum duration of each slice. We will break continuous intervals into chunks of at most this duration.
            If None, then continuous intervals will not be modified.
    """
    true_dates = []
    # The intervals should already be non-overlapping
    for atomic_interval in interval:
        # # Handle singleton intervals
        upper, lower = atomic_interval.upper, atomic_interval.lower
        if lower == upper:
            true_dates.append(lower)
            continue
        if max_duration is None:
            # If no max duration, we just return the interval as is
            true_dates.append((lower, upper))
            continue

        current = lower
        # We do not have to extend again, since we already handled that earlier.
        # Now break the interval into chunks
        while current < upper:
            next_day = current + max_duration
            end = min(next_day, upper)
            true_dates.append((current, end))
            current = end

    # Sort the results
    true_dates.sort(key=lambda x: x[0] if isinstance(x, tuple) else x)
    return true_dates


def _extend_interval(interval: portion.Interval, column_type: pl.DataType) -> portion.Interval:
    """Extend closed intervals based on the polars DataType. Since slice bounds are exclusive, if we want to be inclusive of the end, we must over-subscribe the smallest interval we are able to."""

    def _internal_apply(atomic_interval: portion.Interval) -> portion.Interval:
        if atomic_interval.right != portion.CLOSED or atomic_interval.upper == portion.inf:
            return atomic_interval  # return as unchanged
        upper_bound = atomic_interval.upper
        if column_type == pl.Date:
            upper_bound += timedelta(days=1)
        else:
            time_unit = getattr(column_type, "time_unit", None)
            if time_unit is None or time_unit == "ms":
                # If None, we use the largest unit pl.Datetime supports
                upper_bound += timedelta(milliseconds=1)
            elif time_unit in ["us", "ns"]:
                # Python datetimes can't handle ns directly
                upper_bound += timedelta(microseconds=1)
        return atomic_interval.replace(upper=upper_bound)

    return interval.apply(_internal_apply)
