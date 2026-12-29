# coding: utf-8
"""Loading of the benchmark ``eval_data.pkl`` file with an explicit class allowlist."""

import functools
import math
import pickle
from pathlib import Path
from typing import Any, Callable, Dict, Set, Union

import numpy as np
import pandas as pd
from pandas.core.internals.blocks import Block
from pandas.core.internals.managers import BlockManager


# What the file gets instead of the classes below. NumPy and pandas do not check that the state
# of these objects matches their memory, so the real object is made only from a complete state
# that was checked, and the file can not use or change it before that.


class _Array:
    """Stands for ``numpy.ndarray`` until its state is read."""

    __slots__ = ()


class _Frame:
    """Stands for ``pandas.DataFrame`` until its state is read."""

    __slots__ = ()


class _Manager:
    """Stands for the pandas ``BlockManager`` until the frame that uses it is read."""

    __slots__ = ("blocks", "axes")

    def __init__(self, blocks, axes):
        self.blocks = blocks
        self.axes = axes


class _EvalDataUnpickler(pickle._Unpickler):  # pylint: disable=protected-access
    """Unpickler limited to what the benchmark metric functions put into ``eval_data``.

    Entries are exact on purpose: a module prefix would let a file call any function
    of the package. The NumPy ones are read only in the way NumPy writes them, because
    with other arguments they give arrays that do not match their own memory.

    It is the Python implementation of the unpickler, so that the state of every object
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
        "pandas.core.internals.blocks": {"new_block"},  # since pandas 1.3
        "pandas._libs.internals": {"_unpickle_block"},  # newer versions of pandas
        # pandas axes
        "pandas.core.indexes.base": {"Index", "_new_Index"},
        "pandas.core.indexes.range": {"RangeIndex"},
        # numeric indexes of pandas 1.x
        "pandas.core.indexes.numeric": {"Int64Index", "UInt64Index", "Float64Index"},
    }

    def find_class(self, module: str, name: str):
        if name not in self._ALLOWED.get(module, ()):
            raise pickle.UnpicklingError(
                f"Blocked unsafe class during deserialization: {module}.{name}"
            )
        own = {
            "ndarray": _Array,
            "DataFrame": _Frame,
            "BlockManager": _Manager,
            "dtype": _dtype,
            "_reconstruct": _reconstruct,
        }
        if name in own:
            return own[name]
        found = super().find_class(module, name)
        if name in ("scalar", "_frombuffer"):
            return _only_from_bytes(found, data_index=1 if name == "scalar" else 0)
        return found

    def get_extension(self, code: int):
        raise pickle.UnpicklingError(f"Unexpected extension code in eval_data: {code}")

    def load_build(self):
        inst, state = self.stack[-2:]
        if isinstance(inst, functools.partial):
            super().load_build()
            return
        if isinstance(inst, np.dtype):
            built = _build_dtype(inst, state)
        elif isinstance(inst, _Array):
            built = _build_array(state)
        elif isinstance(inst, _Manager):
            built = _build_manager(state)
        elif isinstance(inst, _Frame):
            built = _build_frame(state)
        else:
            # A class or a function would keep what the file sets on it after the loading
            raise pickle.UnpicklingError(f"Unexpected state in eval_data: {type(inst)}")
        # The new object takes the place of the one without the state
        self.stack[-2:] = [built]
        # The pickler memoizes an object before its state, so search from the end
        key = next((k for k in reversed(self.memo) if self.memo[k] is inst), None)
        if key is not None:
            self.memo[key] = built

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


def _reconstruct(subtype: Any, shape: tuple, dtype: bytes) -> _Array:
    """``_reconstruct`` of NumPy: an empty array, which gets its data in the state."""
    if subtype is not _Array or shape != (0,) or dtype != b"b":
        raise pickle.UnpicklingError(f"Unexpected array in eval_data: {subtype}, {shape}, {dtype}")
    return _Array()


def _build_array(state: tuple) -> np.ndarray:
    _, shape, _, _, data = state
    # NumPy checks the size of bytes, but not the length of a list of Python objects
    if any(type(n) is not int or n < 0 for n in shape) or (
        isinstance(data, list) and len(data) != math.prod(shape)
    ):
        raise pickle.UnpicklingError(f"Unexpected array state in eval_data: {shape}")
    array = np.ndarray((0,), "b")
    array.__setstate__(state)  # pylint: disable=no-member
    return array


def _build_manager(state: tuple) -> _Manager:
    """The form in which pandas before 1.3 writes a block manager."""
    manager = BlockManager.__new__(BlockManager)
    manager.__setstate__(state)
    return _Manager(manager.blocks, manager.axes)


def _build_frame(state: dict) -> pd.DataFrame:
    manager = state["_mgr"]
    if type(manager) is not _Manager:
        raise pickle.UnpicklingError(f"Unexpected frame in eval_data: {type(manager)}")
    # Copies of the lists, because the file can still change its own ones
    blocks, axes = tuple(manager.blocks), list(manager.axes)
    # pandas reads the memory of the blocks by the axes and the placement of the blocks.
    # The constructor compares the blocks with the axes, but not with their placement.
    if (
        len(axes) != 2
        or not all(isinstance(axis, pd.Index) for axis in axes)
        or not all(isinstance(block, Block) for block in blocks)
        or any(len(block.mgr_locs) != block.shape[0] for block in blocks)
        or sorted(i for block in blocks for i in block.mgr_locs) != list(range(len(axes[0])))
    ):
        raise pickle.UnpicklingError("Unexpected blocks of a frame in eval_data")
    # A shallow copy has its own blocks: another frame of the file can not change them
    checked = {"_mgr": BlockManager(blocks, axes).copy(deep=False)}
    # Only what pandas writes: other keys would replace attributes and methods of the frame
    for key in ("_typ", "_metadata", "attrs", "_flags"):
        if key in state:
            checked[key] = state[key]
    frame = pd.DataFrame.__new__(pd.DataFrame)
    frame.__setstate__(checked)
    return frame


def _only_from_bytes(create: Callable, data_index: int) -> Callable:
    """Let a NumPy function read bytes only, and not as Python objects."""

    def _create(*args):
        if not isinstance(args[data_index], (bytes, bytearray)):
            raise pickle.UnpicklingError("Unexpected data of an array or a scalar in eval_data")
        if args[1 - data_index].hasobject:
            raise pickle.UnpicklingError("Unexpected Python objects in eval_data")
        return create(*args)

    return _create


def load_eval_data_pickle(path: Union[str, Path]) -> Dict:
    """Load ``eval_data.pkl``.

    :raises pickle.UnpicklingError: if the content of the file is damaged, or is not what the
        benchmark metric functions write.
    """
    with open(path, "rb") as f:
        try:
            eval_data = _EvalDataUnpickler(f).load()
        except pickle.UnpicklingError:
            raise
        except Exception as e:
            raise pickle.UnpicklingError(f"Unexpected content in eval_data: {e!r}") from e
    if not isinstance(eval_data, dict):
        raise pickle.UnpicklingError(f"eval_data is not a dict: {type(eval_data)}")
    return eval_data
