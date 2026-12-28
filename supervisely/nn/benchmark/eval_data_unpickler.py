# coding: utf-8
"""Loading of the benchmark ``eval_data.pkl`` file with an explicit class allowlist."""

import pickle
from pathlib import Path
from typing import Any, Dict, Set, Union

import numpy as np


class _EvalDataUnpickler(pickle._Unpickler):  # pylint: disable=protected-access
    """Unpickler limited to what the benchmark metric functions put into ``eval_data``.

    Entries are exact on purpose: a module prefix would let a file call any function
    of the package.

    It is the Python implementation of the unpickler, so that every NumPy dtype can be
    checked as soon as its state is set, before anything reads the arrays that use it.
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

    def find_class(self, module: str, name: str):
        if name in self._ALLOWED.get(module, ()):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Blocked unsafe class during deserialization: {module}.{name}"
        )

    def load_build(self):
        inst = self.stack[-2]
        super().load_build()
        if isinstance(inst, np.dtype):
            _check_dtype(inst)

    dispatch = dict(pickle._Unpickler.dispatch)  # pylint: disable=protected-access
    dispatch[pickle.BUILD[0]] = load_build


def _check_dtype(dtype: np.dtype) -> None:
    """Refuse a dtype whose state does not match its own description."""
    if dtype.names is not None and dtype.hasobject:
        raise pickle.UnpicklingError(f"Unexpected dtype in eval_data: {dtype}")
    described = np.dtype(dtype.descr) if dtype.names is not None else np.dtype(dtype.str)
    if described.flags != dtype.flags:
        raise pickle.UnpicklingError(f"Unexpected dtype in eval_data: {dtype}")


def load_eval_data_pickle(path: Union[str, Path]) -> Any:
    """Load ``eval_data.pkl``.

    :raises pickle.UnpicklingError: if the file refers to anything outside the allowlist,
        or holds a dtype that does not match its own description.
    """
    with open(path, "rb") as f:
        return _EvalDataUnpickler(f).load()
