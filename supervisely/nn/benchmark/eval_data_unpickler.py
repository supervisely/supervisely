# coding: utf-8
"""Loading of the benchmark ``eval_data.pkl`` file with an explicit class allowlist."""

from pathlib import Path
from typing import Any, Dict, Set, Union

from supervisely.io.fs import BaseRestrictedUnpickler


class _EvalDataUnpickler(BaseRestrictedUnpickler):
    """Unpickler limited to what the benchmark metric functions put into ``eval_data``.

    Entries are exact on purpose: a module prefix would let a file call any function
    of the package.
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


def load_eval_data_pickle(path: Union[str, Path]) -> Any:
    """Load ``eval_data.pkl``.

    :raises pickle.UnpicklingError: if the file refers to anything outside the allowlist.
    """
    with open(path, "rb") as f:
        return _EvalDataUnpickler(f).load()
