"""File pruning for ``scan_delta`` on Polars before 1.40.

Used only when ``POLARS_PRUNES_DELTA_FILES`` in ``polars_io_tools._compat`` is False. From Polars 1.40, ``pl.scan_delta``
skips files by their partition values and their statistics together, and ``scan_delta`` reads with it.

Once the minimum supported Polars is 1.40, delete this module, its tests (``test_delta_pruning_pre_1_40.py``), the flag,
the call to this module in ``polars_io_tools.io_sources.delta_io.scan_delta``, and the ``pushdown_predicate_deltalake``
argument of ``scan_delta``.
"""

import logging
from datetime import UTC, datetime
from typing import Any

import polars as pl
from deltalake import DeltaTable

from ..io_sources.base import get_parsed_expr
from ..io_sources.delta_io import _compute_exposed_schema_from_dt
from ..io_sources.dnf_visitor import convert_expr_to_dnf

__all__ = ("scan_delta_pruned_pre_1_40",)

# The name this code logged under before it moved here.
log = logging.getLogger("polars_io_tools.io_sources.delta_io")


def scan_delta_pruned_pre_1_40(
    source_uri: str,
    predicate: pl.Expr | None,
    mapping: dict[str, pl.DataType] | None,
    *,
    version: int | None,
    storage_options: dict[str, Any],
    credential_provider: str | Any | None,
    rechunk: bool | None,
) -> pl.LazyFrame:
    """Scan the Parquet files of the partitions of a Delta table that ``predicate`` can match."""
    # The DeltaTable is made here, when the source runs, because it cannot be pickled.
    dt = DeltaTable(source_uri, storage_options=storage_options, version=version)
    # Build partition filters and prune URIs with fallback union if needed
    uris = _get_partition_uris(dt, predicate, mapping)
    return _scan_parquet_with_delta_uris(
        dt,
        uris,
        storage_options=storage_options,
        credential_provider=credential_provider,
        rechunk=rechunk,
    )


def _scan_parquet_with_delta_uris(
    dt: DeltaTable,
    file_uris: list[str],
    *,
    storage_options: dict[str, Any],
    credential_provider: str | Any | None,
    rechunk: bool | None,
) -> pl.LazyFrame:
    """Build a partition-aware Parquet scan using Delta table metadata and provided URIs.

    Mirrors Polars' Delta scan path when reading Parquet files directly:
    - Split schema into main vs hive (partition) columns; we rely on
      `hive_partitioning=True` to project partition columns.
    - Return `pl.scan_parquet(...)` configured with provided options.
    """
    # Gather schema and partition columns to mirror Polars' split
    delta_schema = dt.schema()
    polars_schema = pl.Schema(delta_schema)
    meta = dt.metadata()
    partition_columns = list(getattr(meta, "partition_columns", []) or [])

    # Split schema names into main vs hive (partition) columns
    # Split into main schema (non-partition columns) and hive schema (partition columns)
    main_schema: dict[str, pl.DataType] = {}
    hive_schema: dict[str, pl.DataType] = {}
    if partition_columns:
        for name, dtype in polars_schema.items():
            if name in partition_columns:
                hive_schema[name] = dtype
            else:
                main_schema[name] = dtype
    else:
        # No partition columns; all columns belong to main schema
        for name, dtype in polars_schema.items():
            main_schema[name] = dtype

    return pl.scan_parquet(
        file_uris,
        schema=main_schema or None,
        hive_schema=(hive_schema or None) if partition_columns else None,
        missing_columns="insert",
        extra_columns="ignore",
        hive_partitioning=bool(partition_columns),
        storage_options=storage_options,
        credential_provider=credential_provider,
        cast_options=pl.ScanCastOptions._default_iceberg(),
        rechunk=rechunk or False,
    )


def _convert_literal_for_partition(value: Any, dtype: pl.DataType | None) -> Any:
    """Convert a Python literal to the underlying partition value representation.

    - None → None (Delta `file_uris` expects None to match null partitions)
    - Datetime → integer epoch counts in declared unit
    - Duration → integer counts in declared unit
    - Time → integer nanoseconds since midnight
    - Otherwise passthrough
    """
    if value is None:
        return None
    if dtype is None:
        return value
    try:
        if isinstance(dtype, pl.Datetime):
            # Use Polars to compute epoch counts in the target time unit
            unit = getattr(dtype, "time_unit", None) or "ns"
            if unit == "us":
                return value.astimezone(UTC) if isinstance(value, datetime) and value.tzinfo is not None else value
            s = pl.Series([value]).cast(pl.Datetime(unit), strict=False)
            return s.dt.timestamp(unit).cast(pl.Int64).to_list()[0]
        if isinstance(dtype, pl.Duration):
            unit = getattr(dtype, "time_unit", None) or "ms"
            s = pl.Series([value], dtype=pl.Duration(unit))
            return s.cast(pl.Int64).to_list()[0]
        if (dtype == pl.Time) or isinstance(dtype, pl.Time):
            s = pl.Series([value], dtype=pl.Time)
            return s.cast(pl.Int64).to_list()[0]
    except Exception:  # noqa: BLE001 -- intentional broad catch (defensive fallback)
        # Fallback: return original if conversion fails
        return value
    return value


def _is_zero(value: Any) -> bool:
    """Whether ``value`` is a float zero of either sign."""
    return isinstance(value, float) and value == 0.0


def _restrict_and_normalize_partition_filters(
    dt: Any,
    predicate: pl.Expr | None,
    mapping: dict[str, pl.DataType] | None,
) -> list[list[tuple[str, str, Any]]] | None:
    """Restrict DNF to Delta partition columns and normalize operators/values.

    - Normalize operators: '=='→'=', '!in'→'not in', 'is None'→ '=' ''
    - Convert literal values for mapped temporal types to underlying ints

    Delta partition filter rules (delta-rs Table.file_uris):
    - Predicates are expressed in DNF: inner lists are AND, outer list is OR.
    - Supported ops: '=', '!=', 'in', 'not in'. Range ops are not supported.
    - Values must be strings; use empty string '' to represent NULL partition values.
    See: https://github.com/delta-io/delta-rs/blob/python-v1.2.1/python/deltalake/table.py#L341

    Note that while these docs state DNF is accepted, we can actually only pass in conjunctions, so we manually call file_uri's multiple times if we have a disjunction.
    """
    if predicate is None:
        return None
    exposed_schema = _compute_exposed_schema_from_dt(dt, mapping)
    dnf = convert_expr_to_dnf(get_parsed_expr(predicate), exposed_schema)
    if not dnf:
        return None
    # Polars matches 0.0 with -0.0, which delta-rs stores and prunes as separate partitions.
    float_cols = {c for c, d in exposed_schema.items() if d.is_float()}
    # We do not restrict to partition columns; Delta may ignore non-partition filters.
    normalized: list[list[tuple[str, str, Any]]] = []
    unsafe_prune = False  # if any clause becomes empty (all unsupported), we must not prune at all
    # Represent null partitions as empty string for both `file_uris` and
    # hive-style paths. The deltalake `encode_partition_value` does not accept
    # None, so we must use "" here.
    null_tokens = [""]
    supported_ops = {"=", "!=", "in", "not in"}
    for clause in dnf:
        out_clause: list[tuple[str, str, Any]] = []
        for col, op, val in clause:
            # Map unsupported/negated ops to supported ones
            op2 = op
            if op2 == "==":
                op2 = "="
            elif op2 == "!in":
                op2 = "not in"
            # Normalize null comparisons
            if (op2 in {"is", "="}) and val is None:
                # Represent null partitions; include both None and empty-string tokens
                for tok in null_tokens:
                    normalized.append([(col, "=", tok)])
                continue
            elif (op2 in {"is not", "!="}) and val is None:
                for tok in null_tokens:
                    out_clause.append((col, "!=", tok))
                val2 = None
            else:
                val2 = val
            # Convert values for temporal mapped types
            dtype = mapping.get(col) if mapping is not None else None
            if op2 in {"in", "not in"}:
                seq = list(val2) if isinstance(val2, (list, tuple, set)) else [val2]
                out_vals = [_convert_literal_for_partition(v, dtype) for v in seq]
                if op2 == "not in":
                    # delta-rs prunes every file for a "not in" containing the null token, so drop it (keeps extra files)
                    out_vals = [v for v in out_vals if v is not None and v not in null_tokens]
                    # We make sure we include null tokens
                    normalized.extend([(col, "=", tok)] for tok in null_tokens)
                    if not out_vals:
                        continue
                elif col in float_cols and any(_is_zero(v) for v in out_vals):
                    out_vals = [*out_vals, 0.0, -0.0]
                out_clause.append((col, op2, out_vals))
            else:
                out_val = _convert_literal_for_partition(val2, dtype)
                # Ensure we only keep supported ops to avoid over-pruning
                if op2 == "=" and col in float_cols and _is_zero(out_val):
                    out_clause.append((col, "in", [0.0, -0.0]))
                elif op2 in supported_ops:
                    out_clause.append((col, op2, out_val))
                if op2 == "!=" and val2 is not None and val2 not in null_tokens:
                    # delta-rs prunes the null partition for "!=", and reads an empty string partition as null
                    normalized.extend([(col, "=", tok)] for tok in null_tokens)
                # else: skip this tuple
        if len(out_clause) > 0:
            normalized.append(out_clause)
        else:
            # Entire clause had no supported tuples; with OR semantics, we cannot safely prune
            unsafe_prune = True
    if unsafe_prune:
        return None
    return normalized or None


def _get_partition_uris(dt: Any, predicate: pl.Expr | None, mapping: dict[str, pl.DataType] | None) -> list[str]:
    """Retrieve data file URIs from Delta by translating a predicate into DNF,
    restricting to partition columns and converting literal types as needed.

    Always perform a per-clause union because `DeltaTable.file_uris` expects a
    single clause (list of tuples). This yields exact pruning without widening
    filters and avoids version-dependent errors from nested DNF.
    """
    pf = _restrict_and_normalize_partition_filters(dt, predicate, mapping)
    log.debug("Restricted Delta partition_filters: %s", pf)
    # If no filters, return all URIs directly
    if not pf:
        return dt.file_uris()

    # Union results across DNF clauses
    seen: set[str] = set()
    fallback_all = False
    for idx, clause in enumerate(pf):
        # Convert None literal tokens to empty string for deltalake
        clause_adj = []
        for c, o, v in clause:
            if isinstance(v, list):
                v2 = ["" if vv is None else vv for vv in v]
            else:
                v2 = "" if v is None else v
            # Detect explicit null token usage which deltalake may not prune reliably
            if (o in {"=", "in"}) and ((v2 == "") or (isinstance(v2, list) and "" in v2)):
                # Cannot reliably prune null partitions via file_uris;
                log.debug("Clause %d contains explicit null; skipping file_uris prune", idx)
                continue
            clause_adj.append((c, o, v2))

        log.debug("Querying file_uris for clause %d: %s", idx, clause_adj)
        res = []
        try:
            res = dt.file_uris(partition_filters=clause_adj)
        except Exception as e_clause:
            log.debug("Falling back to getting all files, collecting file_uris failed for clause %d: %r", idx, e_clause, exc_info=True)
            fallback_all = True
        if fallback_all:
            # No need to continue, we will fallback to all anyways
            break
        for u in res:
            seen.add(u)

    if fallback_all:
        # Union with all URIs to ensure null partitions are included when needed
        seen = dt.file_uris()
    res = sorted(seen)
    log.debug(f"Returning file_uris: {res}")
    return res
