# Adapted from Prior Labs TabPFN e1a3550 for TabKit.
#  Copyright (c) Prior Labs GmbH 2026.

"""Feature Preprocessing Transformer Step."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn import get_config
from sklearn.base import (
    OneToOneFeatureMixin,
    TransformerMixin,
)
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import FunctionTransformer
from typing_extensions import Self, override

from ..pipeline_interface import (
    ROW_SCAN_BLOCK_BYTES,
    SharedColumnsTable,
    permute_columns_in_place,
)

if TYPE_CHECKING:
    from typing import Literal

    XType = Any
    YType = Any

_FLOAT64 = np.dtype(np.float64)
_PLACEABLE_FLOATS = (np.dtype(np.float64), np.dtype(np.float32))


def is_identity_transformer(transformer: str | TransformerMixin) -> bool:
    """Only skip a plain passthrough. Validation or a subclass may change the input."""
    if isinstance(transformer, str):
        return transformer == "passthrough"
    return (
        type(transformer) is FunctionTransformer
        and transformer.func is None
        and not transformer.validate
    )


def _input_columns(X: XType) -> pd.Index | range:
    """The input's column keys, in input order."""
    return X.columns if isinstance(X, pd.DataFrame) else range(X.shape[-1])


def _head(X: XType, rows: int) -> XType:
    """The input's leading rows, as the same kind of container."""
    return X.iloc[:rows] if isinstance(X, pd.DataFrame) else X[:rows]


def _column_subset(X: XType, columns: list[Any]) -> XType:
    """The given columns, as the same kind of container."""
    return X[columns] if isinstance(X, pd.DataFrame) else X[:, columns]


def _columns_at(X: XType, positions: list[int]) -> XType:
    """The columns at the given positions, as the same kind of container."""
    return X.iloc[:, positions] if isinstance(X, pd.DataFrame) else X[:, positions]


def _column_values(X: XType, position: int) -> np.ndarray:
    """One column, by position, as an array -- a view wherever that is possible."""
    if isinstance(X, pd.DataFrame):
        return X.iloc[:, position].to_numpy(copy=False)
    return X[:, position]


def to_numpy_may_alias(X: pd.DataFrame) -> bool:
    """Whether `X.to_numpy()` can hand back a view of the frame's own buffer.

    `True` when the frame's layout cannot be read, so that an unknown one is copied.
    """
    # a single-block frame is handed out as that block -- writeable and pointing at
    # whatever the frame was built from before pandas 3, which for a numeric array
    # input is the caller's own. Anything wider is built fresh, so it is private.
    blocks = getattr(getattr(X, "_mgr", None), "blocks", None)
    return blocks is None or len(blocks) <= 1


def _columns_to_encode(X: SharedColumnsTable, selected: list[Any]) -> np.ndarray:
    """`X`'s `selected` columns as an array of their own, which the encoding may
    write over: never `X`'s base, even when they are all of it.
    """
    columns = X[:, selected]
    return np.array(columns) if columns.is_base() else np.asarray(columns)


class EfficientColumnTransformer(ColumnTransformer):
    """Write transformed columns and passthrough columns into a single output array.

    This path handles one one-to-one transformer with a passthrough remainder.
    Other configurations use scikit-learn's standard fit and transform.
    """

    @override
    def fit(self, X: XType, y: YType = None, **params: Any) -> Self:
        """Fit without building the transformed array `ColumnTransformer.fit` builds.

        Decided on the same conditions as the assembly, so the state left here is either
        sklearn's own or one those conditions vouch for.
        """
        if not self._may_assemble_a_fit(X, y, params):
            return super().fit(X, y, **params)
        # widths and output positions do not depend on the row count here, so one row
        # settles all of the bookkeeping
        probe = self._fit_column_bookkeeping(X)
        name, selected = self._named_selection()
        if not self._can_assemble(X, probe, selected):
            return super().fit(X, y, **params)
        if selected:
            # the values are all that is left to learn, in one pass, nothing stacked
            self.named_transformers_[name].fit(_column_subset(X, selected))
        return self

    @override
    def fit_transform(self, X: XType, y: YType = None, **params: Any) -> XType:
        """Fit and transform, writing each column straight to its final place."""
        if not self._may_assemble_a_fit(X, y, params):
            return super().fit_transform(X, y, **params)

        probe = self._fit_column_bookkeeping(X)
        name, selected = self._named_selection()
        if not self._can_assemble(X, probe, selected):
            # Bail before the named transformer has learned anything from the values:
            # the fallback learns them again anyway, so a pass over the data here would
            # be wasted. Only the one-row fit is lost, which costs no pass at all.
            return super().fit_transform(X, y, **params)

        return self._assemble(X, name, selected)

    def fit_transform_into(self, X: XType, out: np.ndarray) -> np.ndarray | None:
        """`fit_transform(X)`'s values, written into `out` rather than a new array.

        `out` holds `X`'s values, column for column, and may be `X` itself; its
        columns are moved to their output places and the transformed ones written
        over theirs. None, with `out` untouched, when the output cannot be assembled
        column by column or a transformed value would change in `out`'s dtype; the
        transformer is then to be fitted again.
        """
        if not self._may_assemble_a_fit(X, None, {}):
            return None
        probe = self._fit_column_bookkeeping(X)
        name, selected = self._named_selection()
        if selected is None or not self._can_assemble(X, probe, selected):
            return None
        return self._assemble(X, name, selected, out=out)

    def fit_transform_shared(
        self, X: SharedColumnsTable
    ) -> SharedColumnsTable | np.ndarray:
        """`fit_transform(X)`'s values, as a table that shares `X`'s base columns.

        An array, from `fit_transform`, when the output cannot be laid out column by
        column or a code would change in `X`'s dtype.
        """
        head = X[:1]
        if self._may_assemble_a_fit(head, None, {}):
            probe = self._fit_column_bookkeeping(head)
            name, selected = self._named_selection()
            if selected and self._can_assemble(X, probe, selected):
                codes = _columns_to_encode(X, selected)
                self.named_transformers_[name].fit(codes)
                shared = self._shared_output(X, name, selected, codes)
                if shared is not None:
                    return shared
        return self.fit_transform(np.asarray(X))

    def transform_shared(
        self, X: SharedColumnsTable
    ) -> SharedColumnsTable | np.ndarray:
        """`transform(X)`'s values, as a table that shares `X`'s base columns.

        An array, from `transform` and its checks, when the output cannot be laid out
        column by column or a code would change in `X`'s dtype.
        """
        name, selected = self._named_selection()
        if self._may_transform_by_column(X, selected):
            shared = self._shared_output(
                X, name, selected, _columns_to_encode(X, selected)
            )
            if shared is not None:
                return shared
        return self.transform(np.asarray(X))

    def transform_into(self, X: np.ndarray) -> np.ndarray | None:
        """`transform(X)`'s values, written into `X`, an array the caller owns.

        None, with `X` untouched, when the output cannot be laid out column by column
        or a code would change in `X`'s dtype; `transform` is then to be used.
        """
        name, selected = self._named_selection()
        if not self._may_transform_by_column(X, selected):
            return None
        # Fancy indexing copies, so `X` stays untouched until every code is known.
        codes = X[:, selected]
        if not self._encode_in_place(name, codes):
            return None
        destination, passthrough = self._output_positions(X, name, selected)
        return _assemble_into(X, codes, X, selected, destination, passthrough)

    def _may_transform_by_column(
        self, X: np.ndarray | SharedColumnsTable, selected: list[Any] | None
    ) -> bool:
        """Whether `transform(X)` can be laid out column by column, which skips the
        checks `ColumnTransformer.transform` makes against the input seen at fit.
        """
        return (
            bool(selected)
            and self._is_one_to_one
            and self.n_features_in_ == X.shape[1]
            and not self.sparse_output_
            and self._may_assemble(X[:1], {})
        )

    def _shared_output(
        self,
        X: SharedColumnsTable,
        name: str | None,
        selected: list[Any],
        codes: np.ndarray,
    ) -> SharedColumnsTable | None:
        """The output laid out as `_assemble` lays it, sharing `X`'s base columns.

        `codes` are `X`'s selected columns in `X`'s dtype. None when a code would
        change in `X`'s dtype.
        """
        if not self._encode_in_place(name, codes):
            return None
        destination, passthrough = self._output_positions(X, name, selected)
        return X.with_columns(codes, destination, passthrough)

    def _encode_in_place(self, name: str | None, codes: np.ndarray) -> bool:
        """Encode `codes`, the selected columns, in their own dtype.

        False, with `codes` partly written, when a code would change in that dtype.
        """
        encoder = self.named_transformers_[name]
        # A block of rows at a time, so the encoder's wider intermediates span one
        # block. Sized by the encoder's float64 output.
        rows = max(1, ROW_SCAN_BLOCK_BYTES // max(1, codes.shape[1] * 8))
        for start in range(0, len(codes), rows):
            block = np.asarray(encoder.transform(codes[start : start + rows]))
            if not _holds_exactly(block, codes.dtype):
                return False
            codes[start : start + rows] = block
        return True

    @override
    def transform(self, X: XType, **params: Any) -> XType:
        """Left to `ColumnTransformer`, unless it provably cannot change a value.

        Its checks against the input seen at fit -- width, names, order -- are why it is
        left there at all: the assembly makes none of them.
        """
        if self._changes_no_value(X, params):
            return self._assemble(X, None, [])
        return super().transform(X, **params)

    def selected_columns(self) -> list[Any]:
        """The columns the named transformer holds, in the order it holds them.

        Empty when it holds none, when only a remainder is configured, or when the
        selection is not a list of column keys at all.
        """
        _, selected = self._named_selection()
        return selected or []

    def _may_assemble_a_fit(self, X: XType, y: YType, params: dict[str, Any]) -> bool:
        """Whether a fit over this input can be assembled instead of stacked."""
        return (
            y is None
            and self._is_one_to_one
            and self._selects_the_same_from_one_row
            and self._may_assemble(X, params)
        )

    @property
    def _selects_the_same_from_one_row(self) -> bool:
        """Whether every column selection can be made based on a single row."""
        return all(
            not callable(columns) or isinstance(columns, make_column_selector)
            for name, _, columns in self.transformers
            if name != "remainder"
        )

    def _may_assemble(self, X: XType, params: dict[str, Any]) -> bool:
        """Whether an output of this shape could be written into one array at all."""
        if (
            # extra fit/predict params would be ignored:
            params
            # no transformer weight support:
            or self.transformer_weights
            # input can't be metadata:
            or not isinstance(X, (np.ndarray, pd.DataFrame))
        ):
            return False
        output_config = getattr(self, "_sklearn_output_config", {}).get(
            "transform", get_config()["transform_output"]
        )
        # a `set_output` asking for a frame gets none from here
        return is_identity_transformer(self.remainder) and output_config == "default"

    @property
    def _is_one_to_one(self) -> bool:
        """Whether at most one transformer is configured, and it is one-to-one."""
        # Being one-to-one does not make the probing one-row `transformer.fit` correct,
        # but the fast path refits on every row, so nothing the probe learned survives
        # into the output.
        named = [t for name, t, _ in self.transformers if name != "remainder"]
        return len(named) <= 1 and all(
            isinstance(transformer, OneToOneFeatureMixin) for transformer in named
        )

    def _changes_no_value(self, X: XType, params: dict[str, Any]) -> bool:
        """Whether transforming `X` provably leaves every value where it was."""
        if not hasattr(self, "transformers_"):
            # Unfitted. `transform` is the one that should say so.
            return False
        # An empty list, not merely a falsy one: a selection this cannot read is one
        # whose columns might well be transformed.
        if self._named_selection()[1] != []:
            return False
        if (
            not self._may_assemble(X, params)
            or self.sparse_output_
            or self.n_features_in_ != X.shape[1]
            or not self._can_place_columns(X, [])
        ):
            return False
        # The names too, in order: sklearn lines a reordered frame back up with the
        # fit-time order where the assembly would keep the input's own, and skipping
        # `transform` skips the check that would reject a frame not lining up at all.
        names = getattr(self, "feature_names_in_", None)
        return (
            names is None
            or not isinstance(X, pd.DataFrame)
            # Compared as plain lists to be dtype-insensitive.
            or list(X.columns) == list(names)
        )

    def _fit_column_bookkeeping(self, X: XType) -> XType:
        """Fit everything but the values, and return the one-row result that took."""
        # Up the chain, not through `self.fit`: `ColumnTransformer.fit` is implemented
        # as `fit_transform`, so fitting on the whole input would run the very transform
        # this class replaces, and `self.fit` would land back in the override above.
        return super().fit_transform(_head(X, 1), None)

    def _named_selection(self) -> tuple[str | None, list[Any] | None]:
        """The named transformer's name and the columns it holds, in its own order.

        `None` for the columns when the selection is not a list of keys -- a `slice`
        or a bare label -- which cannot be placed one column at a time. Both entries
        are empty when only a remainder is configured.
        """
        for name, _, columns in self.transformers_:
            if name == "remainder":
                continue
            if isinstance(columns, (list, np.ndarray, pd.Index)):
                return name, list(columns)
            return name, None
        # fast path: nothing gets transformed
        return None, []

    def _can_assemble(self, X: XType, probe: XType, selected: list[Any] | None) -> bool:
        """Whether the layout just fitted can be written out column by column."""
        return (
            selected is not None
            and not self.sparse_output_
            # the one-row `probe` is the fit's own answer on the output's width: every
            # input column has to reach exactly one output column, or the array
            # allocated below is the wrong shape and the bookkeeping around it wrong too
            and probe.shape[1] == X.shape[1]
            and self._can_place_columns(X, selected)
        )

    def _can_place_columns(self, X: XType, selected: list[Any]) -> bool:
        """Whether `X`'s columns can be written verbatim into the output."""
        if not isinstance(X, pd.DataFrame):
            # arrays are always ok
            return True
        if X.columns.has_duplicates:
            # can't assign columns by key if multiple share the same key
            return False
        taken = set(selected)
        # columns the transformer does *not* take need to be float64 or float32,
        # whose assignment into the float64 output is the exact widening
        # ColumnTransformer's stack does; any other conversion could differ from it
        return all(
            dtype in _PLACEABLE_FLOATS
            for column, dtype in zip(X.columns, X.dtypes, strict=True)
            if column not in taken
        )

    def _transformed_block(
        self, X: XType, name: str | None, selected: list[Any]
    ) -> np.ndarray | None:
        """The named transformer's own output over the columns it selected.

        `None` when there is nothing selected, without touching the transformer -- which
        is the only case `transform` reaches this through, so nothing is fitted there.
        """
        if not selected:
            return None
        # fit_transform rather than a fit and then a transform: one pass over one slice
        # of the selected columns, where a second pass would hold that slice throughout
        transformed = self.named_transformers_[name].fit_transform(
            _column_subset(X, selected)
        )
        # What `_hstack` does with a sparse block whose density beat `sparse_threshold`,
        # and what a `set_output` on the transformer itself would otherwise leave here.
        return np.asarray(
            transformed.toarray() if sparse.issparse(transformed) else transformed
        )

    @overload
    def _assemble(
        self, X: XType, name: str | None, selected: list[Any]
    ) -> np.ndarray: ...

    @overload
    def _assemble(
        self, X: XType, name: str | None, selected: list[Any], *, out: np.ndarray
    ) -> np.ndarray | None: ...

    def _assemble(
        self,
        X: XType,
        name: str | None,
        selected: list[Any],
        *,
        out: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Write the transformed columns and all the others to their final place.

        The array returned is one nothing else has ever referenced, which is what lets a
        caller write into what it gets back. With `out`, which holds `X`'s values column
        for column, the columns are moved within `out` instead; see
        `fit_transform_into`.
        """
        destination, passthrough = self._output_positions(X, name, selected)
        # computed here rather than handed in, so it can be dropped once written
        transformed = self._transformed_block(X, name, selected)
        if out is not None:
            return _assemble_into(
                out, transformed, X, selected, destination, passthrough
            )
        dtype = self._assembled_dtype(X, transformed, passthrough)
        order = self._assembled_order(X, transformed, passthrough)

        if transformed is None and (
            not isinstance(X, pd.DataFrame) or to_numpy_may_alias(X)
        ):
            # Nothing was transformed, so the output is the whole input converted, in
            # input order -- which both layouts agree on when the selection is empty.
            # Copied because `to_numpy` can hand back a view of a block the frame
            # itself still holds.
            values = (
                X.to_numpy(dtype=dtype, copy=False)
                if isinstance(X, pd.DataFrame)
                else X
            )
            return np.array(values, dtype=dtype, order=order, copy=True)

        out = np.empty(X.shape, dtype=dtype, order=order)
        if transformed is not None:
            out[:, destination] = transformed
            # `np.empty` takes memory only as it is written to, so dropping this here
            # keeps the peak at one full-size array rather than one plus a block
            del transformed
        # Per column, so the passthrough half never needs a full-width temporary of its
        # own, and the frame's own blocks are left alone -- `to_numpy` would rearrange
        # them in place before pandas 3, and hand back a view of what it just built.
        for position, source in passthrough:
            out[:, position] = _column_values(X, source)
        return out

    def _output_positions(
        self, X: XType, name: str | None, selected: list[Any]
    ) -> tuple[slice, list[tuple[int, int]]]:
        """Where the transformed columns, and all the others, land in the output.

        Returns:
            destination: Output slice for the transformed columns, in selection order.
            passthrough: One `(output position, input position)` pair for every column
                the transformer did not take, in input order.
        """
        taken = set(selected)
        remainder = [
            index for index, column in enumerate(_input_columns(X)) if column not in taken
        ]
        # `ColumnTransformer`'s layout, read off the fit's own `output_indices_`: the
        # transformed columns take their slice, and the rest follow in input order
        destination = slice(0, 0) if name is None else self.output_indices_[name]
        start = self.output_indices_["remainder"].start
        return destination, list(enumerate(remainder, start=start))

    def _assembled_dtype(
        self,
        X: XType,
        transformed: np.ndarray | None,
        passthrough: list[tuple[int, int]],
    ) -> np.dtype:
        """The dtype `ColumnTransformer` would have stacked its way to."""
        # a frame weighs in as float64: `_can_assemble` has established every one of its
        # passthrough columns is float64 or float32, which widens to it exactly
        input_dtype = _FLOAT64 if isinstance(X, pd.DataFrame) else X.dtype
        if transformed is None:
            return input_dtype
        if not passthrough:
            # every column was transformed, so nothing else weighs in
            return transformed.dtype
        # `np.concatenate` promotes across the blocks it stacks
        return np.result_type(transformed.dtype, input_dtype)

    def _assembled_order(
        self,
        X: XType,
        transformed: np.ndarray | None,
        passthrough: list[tuple[int, int]],
    ) -> Literal["C", "F"]:
        """The memory layout `ColumnTransformer` would have arrived at.

        Not cosmetic: the sklearn SVD that can run downstream of these steps settles on
        a different answer per layout, so a drift here would quietly rotate features.
        """
        blocks = [] if transformed is None else [transformed]
        # A frame's passthrough block is column-major
        if passthrough and not isinstance(X, pd.DataFrame):
            sources = [source for _, source in passthrough]
            # read off two rows rather than the full-size block this exists not to
            # build; selecting columns gives the same layout at either height
            blocks.append(np.asarray(_columns_at(_head(X, 2), sources)))
        # `np.concatenate`'s answer: column-major only when every block it stacks is
        return "F" if all(block.flags.f_contiguous for block in blocks) else "C"


def _assemble_into(
    out: np.ndarray,
    transformed: np.ndarray | None,
    X: XType,
    selected: list[Any],
    destination: slice,
    passthrough: list[tuple[int, int]],
) -> np.ndarray | None:
    """`out`, holding `X`'s values column for column, rearranged into the output.

    None, with `out` untouched, when a transformed value would change in its dtype.
    """
    if transformed is not None and not _holds_exactly(transformed, out.dtype):
        return None
    n_columns = out.shape[1]
    positions = {column: index for index, column in enumerate(_input_columns(X))}
    targets = range(n_columns)[destination]
    order = list(range(n_columns))
    for position, source in passthrough:
        order[position] = source
    for position, column in zip(targets, selected, strict=True):
        order[position] = positions[column]
    if order != list(range(n_columns)):
        out = permute_columns_in_place(out, order)
    if transformed is not None:
        out[:, destination] = transformed
    return out


def _holds_exactly(values: np.ndarray, dtype: np.dtype) -> bool:
    """Whether every value of `values` is unchanged when cast to `dtype`."""
    if np.can_cast(values.dtype, dtype, casting="safe"):
        return True
    if dtype.kind != "f" or values.dtype.kind not in "fiu":
        return False
    finite = values[np.isfinite(values)] if values.dtype.kind == "f" else values
    return bool(np.array_equal(finite, finite.astype(dtype)))
