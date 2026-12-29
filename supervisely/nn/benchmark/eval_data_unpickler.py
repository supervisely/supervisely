# coding: utf-8
"""Loading of the benchmark ``eval_data.pkl`` file with an explicit class allowlist."""

import functools
import math
import pickle
from pathlib import Path
from typing import Any, Callable, Dict, List, Set, Union

import numpy as np
import pandas as pd
from pandas.core.internals.managers import BlockManager


class _NDArrayMarker:
    """What ``numpy.ndarray`` in the file is read as.

    NumPy writes the class only as an argument of ``_reconstruct``. As a class, a file
    could also call it, and get an array over any bytes with any dtype.
    """

    __slots__ = ()


_NDARRAY = _NDArrayMarker()


class _FrameFactory:
    """What ``pandas.DataFrame`` in the file is read as.

    pandas writes a frame only as ``DataFrame.__new__(DataFrame)`` and its state. This does
    just that, and remembers the frames, so that they are checked after the whole file is read.
    """

    def __init__(self):
        self.frames: List[pd.DataFrame] = []
        self.__new__ = self._new_frame

    def _new_frame(self, _) -> pd.DataFrame:
        frame = pd.DataFrame.__new__(pd.DataFrame)
        self.frames.append(frame)
        return frame


class _EvalDataUnpickler(pickle._Unpickler):  # pylint: disable=protected-access
    """Unpickler limited to what the benchmark metric functions put into ``eval_data``.

    Entries are exact on purpose: a module prefix would let a file call any function
    of the package. The NumPy ones are read only in the way NumPy writes them, because
    with other arguments they give arrays that do not match their own memory.

    It is the Python implementation of the unpickler, so that every NumPy dtype and array
    can be checked before anything uses it.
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
        # DataFrame and its block manager
        "pandas.core.frame": {"DataFrame"},
        "pandas.core.internals.managers": {"BlockManager"},
        "pandas.core.internals.blocks": {"new_block"},  # pandas 1.3 - 1.5
        "pandas._libs.internals": {"_unpickle_block"},  # pandas 2.x
        # pandas axes
        "pandas.core.indexes.base": {"Index", "_new_Index"},
        "pandas.core.indexes.range": {"RangeIndex"},
        # numeric indexes of pandas 1.x
        "pandas.core.indexes.numeric": {"Int64Index", "UInt64Index", "Float64Index"},
    }

    def __init__(self, file):
        super().__init__(file)
        self._frame_factory = _FrameFactory()

    def load(self) -> Any:
        data = super().load()
        for frame in self._frame_factory.frames:
            # pandas reads the blocks by the axes, so their sizes have to be the same
            frame._mgr._verify_integrity()  # pylint: disable=protected-access
        return data

    def find_class(self, module: str, name: str):
        if name not in self._ALLOWED.get(module, ()):
            raise pickle.UnpicklingError(
                f"Blocked unsafe class during deserialization: {module}.{name}"
            )
        if name == "DataFrame":
            return self._frame_factory
        if name == "ndarray":
            return _NDARRAY
        if name == "dtype":
            return _dtype
        if name == "_reconstruct":
            return _reconstruct
        found = super().find_class(module, name)
        if name in ("scalar", "_frombuffer"):
            return _only_from_bytes(found, data_index=1 if name == "scalar" else 0)
        return found

    def get_extension(self, code: int):
        raise pickle.UnpicklingError(f"Unexpected extension code in eval_data: {code}")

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
            _check_array_state(inst, state)
        elif not isinstance(inst, (pd.DataFrame, BlockManager, functools.partial)):
            # A class or a function would keep what the file sets on it after the loading
            raise pickle.UnpicklingError(f"Unexpected state in eval_data: {type(inst)}")
        super().load_build()

    dispatch = dict(pickle._Unpickler.dispatch)  # pylint: disable=protected-access
    dispatch[pickle.BUILD[0]] = load_build


def _dtype(name: str, align: bool = False, copy: bool = False) -> np.dtype:
    """``numpy.dtype`` by name only: fields and subarrays come in the state."""
    dtype = np.dtype(name, align, copy) if isinstance(name, str) else None
    if dtype is None or dtype.names is not None or dtype.subdtype is not None:
        raise pickle.UnpicklingError(f"Unexpected dtype in eval_data: {name}")
    return dtype


def _build_dtype(dtype: np.dtype, state: tuple) -> np.dtype:
    """Return the dtype that the state describes, made by NumPy from that description.

    NumPy takes the size and the flags from the state as they are, so a state that does
    not match its own description is refused. So are Python objects inside a dtype.
    """
    stated = np.dtype(dtype.str, False, True)  # a new one: given a dtype, NumPy returns it as is
    stated.__setstate__(state)
    is_nested = stated.subdtype is not None or stated.names is not None
    described = np.dtype(stated.subdtype or (stated.descr if is_nested else stated.str))
    if (
        (is_nested and described.hasobject)
        or described != stated
        or (described.flags, described.itemsize) != (stated.flags, stated.itemsize)
    ):
        raise pickle.UnpicklingError(f"Unexpected dtype in eval_data: {stated}")
    return described


def _reconstruct(subtype: Any, shape: tuple, dtype: bytes) -> np.ndarray:
    """``_reconstruct`` of NumPy: an empty array, which gets its data in the state."""
    if subtype is not _NDARRAY or shape != (0,) or dtype != b"b":
        raise pickle.UnpicklingError(f"Unexpected array in eval_data: {subtype}, {shape}, {dtype}")
    return np.ndarray(shape, dtype)


def _check_array_state(array: np.ndarray, state: tuple) -> None:
    """Refuse a state that NumPy would set without checking it against the memory."""
    # The state replaces the memory of the array, so it is set only once
    is_new = array.shape == (0,) and array.dtype == np.int8
    _, shape, _, _, data = state
    # NumPy checks the size of bytes, but not the length of a list of Python objects
    if not is_new or (isinstance(data, list) and len(data) != math.prod(shape)):
        raise pickle.UnpicklingError(f"Unexpected array state in eval_data: {shape}")


def _only_from_bytes(create: Callable, data_index: int) -> Callable:
    """Let a NumPy function read bytes only, and not as Python objects."""

    def _create(*args):
        if not isinstance(args[data_index], (bytes, bytearray)):
            raise pickle.UnpicklingError("Unexpected data of an array or a scalar in eval_data")
        if args[1 - data_index].hasobject:
            raise pickle.UnpicklingError("Unexpected Python objects in eval_data")
        return create(*args)

    return _create


def load_eval_data_pickle(path: Union[str, Path]) -> Any:
    """Load ``eval_data.pkl``.

    :raises pickle.UnpicklingError: if the file can not be read, or holds anything that the
        benchmark metric functions do not write.
    """
    with open(path, "rb") as f:
        try:
            return _EvalDataUnpickler(f).load()
        except pickle.UnpicklingError:
            raise
        except Exception as e:
            raise pickle.UnpicklingError(f"Unexpected content in eval_data: {e!r}") from e
