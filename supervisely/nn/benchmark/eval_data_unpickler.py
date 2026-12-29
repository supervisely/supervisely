# coding: utf-8
"""Loading of the benchmark ``eval_data.pkl`` file with an explicit class allowlist."""

import functools
import pickle
from pathlib import Path
from typing import Any, Callable, Dict, Set, Union

import numpy as np
import pandas as pd
from pandas.core.internals.managers import BlockManager, SingleBlockManager


class _NDArrayMarker:
    """What ``numpy.ndarray`` in the file is read as.

    NumPy writes the class only as an argument of ``_reconstruct``. As a class, a file
    could also call it, and get an array over any bytes with any dtype.
    """

    __slots__ = ()


_NDARRAY = _NDArrayMarker()


class _EvalDataUnpickler(pickle._Unpickler):  # pylint: disable=protected-access
    """Unpickler limited to what the benchmark metric functions put into ``eval_data``.

    Entries are exact on purpose: a module prefix would let a file call any function
    of the package.

    It is the Python implementation of the unpickler, so that every NumPy dtype can be
    checked before anything uses it.
    """

    _ALLOWED: Dict[str, Set[str]] = {
        "builtins": {"list", "slice"},
        "collections": {"defaultdict"},
        # pandas 1.3 writes a DataFrame block as partial(new_block, ndim=...)
        "functools": {"partial"},
        # NumPy arrays, scalars and dtypes: "numpy.core" is NumPy 1.x, "numpy._core" is 2.x
        "numpy": {"dtype", "ndarray"},
        "numpy.core.multiarray": {"_reconstruct", "scalar"},
        "numpy._core.multiarray": {"_reconstruct", "scalar"},
        "numpy.core.numeric": {"_frombuffer"},
        "numpy._core.numeric": {"_frombuffer"},
        # pandas objects and their block managers
        "pandas.core.frame": {"DataFrame"},
        "pandas.core.series": {"Series"},
        "pandas.core.internals.managers": {"BlockManager", "SingleBlockManager"},
        "pandas.core.internals.blocks": {"new_block"},  # pandas 1.3 - 1.5
        "pandas._libs.internals": {"_unpickle_block"},  # pandas 2.x
        # pandas axes
        "pandas.core.indexes.base": {"Index", "_new_Index"},
        "pandas.core.indexes.range": {"RangeIndex"},
        # numeric indexes of pandas 1.x
        "pandas.core.indexes.numeric": {"Int64Index", "UInt64Index", "Float64Index"},
    }

    # What NumPy and pandas give a state to, besides dtypes and arrays. Anything else, such as
    # a class from the allowlist, would keep what the file sets on it after the loading.
    _WITH_STATE = (
        pd.DataFrame,
        pd.Series,
        BlockManager,
        SingleBlockManager,
        functools.partial,
    )

    def find_class(self, module: str, name: str):
        if name in self._ALLOWED.get(module, ()):
            if name == "ndarray":
                return _NDARRAY
            if name == "_reconstruct":
                return _reconstruct
            found = super().find_class(module, name)
            return _only_from_bytes(found) if name == "_frombuffer" else found
        raise pickle.UnpicklingError(
            f"Blocked unsafe class during deserialization: {module}.{name}"
        )

    def load_build(self):
        inst, state = self.stack[-2:]
        if isinstance(inst, np.dtype):
            # A new dtype takes the place of the one in the file: an array may already
            # use that one, and must not see it change.
            dtype = _build_dtype(inst, state)
            self.stack[-2:] = [dtype]
            # The pickler memoizes an object right before its state, so search from the end
            key = next((k for k in reversed(self.memo) if self.memo[k] is inst), None)
            if key is not None:
                self.memo[key] = dtype
            return
        if isinstance(inst, np.ndarray):
            # The state replaces the memory of the array, so it is set only once
            allowed = inst.shape == (0,) and inst.dtype == np.int8
        else:
            allowed = isinstance(inst, self._WITH_STATE)
        if not allowed:
            raise pickle.UnpicklingError(f"Unexpected state in eval_data: {type(inst)}")
        super().load_build()

    dispatch = dict(pickle._Unpickler.dispatch)  # pylint: disable=protected-access
    dispatch[pickle.BUILD[0]] = load_build


def _reconstruct(subtype: Any, shape: tuple, dtype: Any) -> np.ndarray:
    """``_reconstruct`` of NumPy for plain arrays only."""
    if subtype is not _NDARRAY:
        raise pickle.UnpicklingError(f"Unexpected array type in eval_data: {subtype}")
    return np.ndarray(shape, dtype)


def _only_from_bytes(frombuffer: Callable) -> Callable:
    """Refuse another array as the buffer: its memory would be read as another dtype."""

    def _frombuffer(buf, *args):
        if not isinstance(buf, (bytes, bytearray)):
            raise pickle.UnpicklingError(f"Unexpected buffer in eval_data: {type(buf)}")
        return frombuffer(buf, *args)

    return _frombuffer


def _build_dtype(dtype: np.dtype, state: tuple) -> np.dtype:
    """Return the dtype that the state describes, made by NumPy from that description.

    NumPy takes the size and the flags from the state as they are, so a state that does
    not match its own description is refused.
    """
    stated = np.dtype(dtype.str, False, True)  # a new one: given a dtype, NumPy returns it as is
    stated.__setstate__(state)
    if stated.subdtype is not None:
        allowed, description = not stated.base.hasobject, stated.subdtype
    elif stated.names is not None:
        allowed, description = not stated.hasobject, stated.descr
    else:
        allowed, description = True, stated.str
    if allowed:
        described = np.dtype(description)
        same_layout = (described.flags, described.itemsize) == (stated.flags, stated.itemsize)
        if same_layout and described == stated:
            return described
    raise pickle.UnpicklingError(f"Unexpected dtype in eval_data: {stated}")


def load_eval_data_pickle(path: Union[str, Path]) -> Any:
    """Load ``eval_data.pkl``.

    :raises pickle.UnpicklingError: if the file refers to anything outside the allowlist,
        uses it in a way that NumPy and pandas do not, or holds a dtype that does not match
        its own description.
    """
    with open(path, "rb") as f:
        try:
            return _EvalDataUnpickler(f).load()
        except TypeError as e:  # e.g. the file calls something that is not callable
            raise pickle.UnpicklingError(f"Unexpected content in eval_data: {e}") from e
