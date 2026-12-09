import functools
import inspect
import itertools
import logging
import re
import uuid
from collections.abc import Sequence
from typing import NamedTuple

import polars as pl

from .._compat import POLARS_ELIDES_SORTED_SORTS

log = logging.getLogger(__name__)

__all__ = (
    "Sortedness",
    "known_sorted",
    "known_sortedness",
)


class Sortedness(NamedTuple):
    """Sort order of a frame."""

    descending: list[bool]
    nulls_last: list[bool]


# Whether show_graph can return the streaming physical plan as DOT text.
_HAS_PHYSICAL_PLAN = {"plan_stage", "engine", "raw_output"} <= set(inspect.signature(pl.LazyFrame.show_graph).parameters)

# A node of the DOT plan, e.g. ``3 [label="merge-join\n..."];``.
_NODE_RE = re.compile(r'^\s*\d+\s*\[label="(?P<label>(?:[^"\\]|\\.)*)"', re.MULTILINE)

# (descending, nulls_last) per column, starting with the default of sort and set_sorted.
_DIRECTIONS = tuple(itertools.product((False, True), repeat=2))


def _merge_join_selected(
    lf: pl.LazyFrame, columns: Sequence[str], dtypes: Sequence[pl.DataType], descending: Sequence[bool], nulls_last: Sequence[bool]
) -> bool:
    """Whether the streaming planner merge-joins ``lf`` on ``columns`` with a frame sorted in the given order."""
    tag = uuid.uuid4().hex
    ref_keys = [f"__known_sortedness_{tag}_{i}" for i in range(len(columns))]
    ref = pl.LazyFrame(schema=dict(zip(ref_keys, dtypes, strict=True)))
    ref = ref.set_sorted(ref_keys, descending=list(descending), nulls_last=list(nulls_last))
    probe = lf.join(ref, left_on=list(columns), right_on=ref_keys, how="inner", maintain_order="left_right")
    dot = probe.show_graph(engine="streaming", plan_stage="physical", show=False, raw_output=True)
    return any(node["label"].startswith("merge-join") and ref_keys[0] in node["label"] for node in _NODE_RE.finditer(dot))


def _key_dtypes(lf: pl.LazyFrame, columns: Sequence[str]) -> list[pl.DataType]:
    schema = lf.collect_schema()
    missing = [column for column in columns if column not in schema]
    if missing:
        raise pl.exceptions.ColumnNotFoundError(f"cannot read the known sortedness of columns that are not in the frame: {missing}")
    return [schema[column] for column in columns]


def _known_prefix(lf: pl.LazyFrame, columns: Sequence[str]) -> Sortedness:
    """Order of the longest prefix of ``columns`` that Polars knows ``lf`` is sorted by."""
    dtypes = _key_dtypes(lf, columns)
    known = Sortedness([], [])
    for end in range(1, len(columns) + 1):
        for descending, nulls_last in _DIRECTIONS:
            if _merge_join_selected(lf, columns[:end], dtypes[:end], [*known.descending, descending], [*known.nulls_last, nulls_last]):
                known.descending.append(descending)
                known.nulls_last.append(nulls_last)
                break
        else:
            break
    return known


@functools.cache
def _probe_error() -> str | None:
    """Why known sortedness cannot be read on the installed Polars, or None if it can."""
    if not POLARS_ELIDES_SORTED_SORTS:
        return "it needs Polars 1.40.0 or later"
    if not _HAS_PHYSICAL_PLAN:
        error = "LazyFrame.show_graph does not return the physical plan of the streaming engine"
    else:
        hint = Sortedness([False, True], [False, True])
        try:
            unhinted = _known_prefix(pl.LazyFrame({"k": [2, 1]}), ["k"])
            hinted = _known_prefix(pl.LazyFrame({"k": [1], "j": [1]}).set_sorted(["k", "j"], **hint._asdict()), ["k", "j"])
        except Exception as exc:  # noqa: BLE001 -- any failure means the plan cannot be read
            error = f"planning the join of a test frame failed with {type(exc).__name__}: {exc}"
        else:
            if unhinted != Sortedness([], []):
                error = "a frame without a sortedness hint read as sorted"
            elif hinted != hint:
                error = "a set_sorted hint could not be read back"
            else:
                return None
    log.warning(
        "polars-io-tools cannot tell which frames Polars %s knows are sorted (%s), so known_sorted returns False for every frame.",
        pl.__version__,
        error,
    )
    return error


def _column_names(by: str | Sequence[str], more_by: Sequence[str]) -> list[str]:
    return [*([by] if isinstance(by, str) else by), *more_by]


def _per_column(flag: bool | Sequence[bool], columns: Sequence[str], name: str) -> list[bool]:
    if isinstance(flag, bool):
        return [flag] * len(columns)
    flags = list(flag)
    if len(flags) != len(columns):
        raise ValueError(f"{name} has {len(flags)} entries for {len(columns)} columns.")
    return flags


def known_sortedness(lf: pl.LazyFrame, by: str | Sequence[str], *more_by: str) -> Sortedness | None:
    """Return the sort order Polars already knows ``lf`` has on the given columns, or None if it does not know.

    The order is read from the plan; the query is not run. Columns are taken together as in ``LazyFrame.sort``, so a
    frame sorted by ``["t", "id"]`` is known to be sorted by ``"t"`` but not by ``"id"``. The result can be passed to
    ``set_sorted``: ``out.set_sorted(by, **known._asdict())``.

    Unlike :func:`known_sorted`, which returns False, this raises when it cannot answer, so it suits tests better than
    library code.

    Args:
        lf: The LazyFrame to check.
        by: Column name or names, in sort-key order.
        *more_by: Additional column names.

    Returns:
        Sortedness | None: The direction and null placement of each column, or None if Polars does not know ``lf`` is
            sorted by them.

    Raises:
        ValueError: If no columns are given.
        polars.exceptions.ColumnNotFoundError: If a column is not in ``lf``.
        RuntimeError: If Polars is older than 1.40.0 or its plan cannot be read.

    Example:
        >>> lf = pl.LazyFrame({"t": [3, 2, 1], "id": [0, 1, 0]})
        >>> known_sortedness(lf.set_sorted("t", descending=True), "t")  # doctest: +SKIP
        Sortedness(descending=[True], nulls_last=[False])
        >>> known_sortedness(lf.sort("id", "t"), "id", "t")  # doctest: +SKIP
        Sortedness(descending=[False, False], nulls_last=[False, False])
        >>> known_sortedness(lf, "t") is None  # doctest: +SKIP
        True
    """
    columns = _column_names(by, more_by)
    if not columns:
        raise ValueError("known_sortedness needs at least one column.")
    error = _probe_error()
    if error is not None:
        raise RuntimeError(f"known_sortedness cannot read the sortedness that Polars {pl.__version__} knows: {error}.")
    known = _known_prefix(lf, columns)
    return known if len(known.descending) == len(columns) else None


def known_sorted(
    lf: pl.LazyFrame,
    by: str | Sequence[str],
    *more_by: str,
    descending: bool | Sequence[bool] = False,
    nulls_last: bool | Sequence[bool] = False,
) -> bool:
    """Return True if Polars already knows ``lf`` is sorted by the given columns.

    The order is read from the plan; the query is not run, though its sources may be asked for their schemas. Polars
    knows a frame is sorted after ``set_sorted``, after a ``sort`` whose order later steps keep, or when a DataFrame
    column has a sorted flag. A frame sorted by ``["t", "id"]`` is also known to be sorted by ``"t"``.

    True is reliable, e.g. to decide whether to call ``set_sorted`` on the output of an order-preserving IO source.
    False only means Polars does not know. It is always False:

    - before Polars 1.40.0;
    - behind an IO source, or a step that may reorder rows;
    - for a direction or null placement other than the one Polars knows (see :func:`known_sortedness`);
    - if the plan cannot be built, e.g. for a missing column;
    - if the installed Polars plans the check in a way this function does not recognize (a warning is logged once).

    Args:
        lf: The LazyFrame to check.
        by: Column name or names, in sort-key order.
        *more_by: Additional column names.
        descending: Sort direction per column, as in ``LazyFrame.sort``.
        nulls_last: Null placement per column, as in ``LazyFrame.sort``.

    Returns:
        bool: Whether Polars knows ``lf`` is sorted by the columns with that direction and null placement.

    Raises:
        ValueError: If ``descending`` or ``nulls_last`` does not have one entry per column.

    Example:
        The True results below are from Polars 1.40.0 and later.

        >>> lf = pl.LazyFrame({"t": [1, 2, 3], "id": [0, 1, 0]})
        >>> known_sorted(lf.set_sorted("t"), "t")  # doctest: +SKIP
        True
        >>> known_sorted(lf.sort("t", "id"), "t")  # doctest: +SKIP
        True
        >>> known_sorted(lf.sort("t", descending=True), "t", descending=True)  # doctest: +SKIP
        True
        >>> known_sorted(lf.sort("id", "t"), "t")
        False
        >>> known_sorted(lf, "t")
        False
    """
    columns = _column_names(by, more_by)
    descending = _per_column(descending, columns, "descending")
    nulls_last = _per_column(nulls_last, columns, "nulls_last")
    if not columns or _probe_error() is not None:
        return False
    try:
        return _merge_join_selected(lf, columns, _key_dtypes(lf, columns), descending, nulls_last)
    except pl.exceptions.PolarsError:
        return False


def _known_sort_order(lf: pl.LazyFrame) -> tuple[list[str], Sortedness]:
    """Columns and order that Polars knows ``lf`` is sorted by, or no columns if none.

    Candidate columns come from the ``hint.sorted`` and ``SORT BY`` lines of the plan, so a sort column that was
    renamed, or a DataFrame's sorted flag, is missed.
    """
    if _probe_error() is None:
        try:
            names = lf.collect_schema().names()
            for line in lf.explain().splitlines():
                if "hint.sorted(" not in line and "SORT BY" not in line:
                    continue
                found = sorted((line.find(marker), name) for name in names for marker in (f"'{name}':", f'col("{name}")') if marker in line)
                columns = list(dict.fromkeys(name for _, name in found))
                known = _known_prefix(lf, columns)
                if known.descending:
                    return columns[: len(known.descending)], known
        except pl.exceptions.PolarsError:
            pass
    return [], Sortedness([], [])
