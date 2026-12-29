"""Loading of the Model Benchmark ``eval_data`` files.

``eval_data`` is produced here by the real metric functions, so a type that they
start to put into it and that the loader does not allow fails these tests.
"""

import copyreg
import io
import json
import pickle

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pycocotools")
cv2 = pytest.importorskip("cv2")

from supervisely.nn.benchmark.base_evaluator import BaseEvaluator
from supervisely.nn.benchmark.eval_data_unpickler import (
    _build_dtype,
    _build_frame,
    _Manager,
    load_eval_data_pickle,
)
from supervisely.nn.benchmark.object_detection.evaluator import ObjectDetectionEvalResult
from supervisely.nn.benchmark.semantic_segmentation.evaluator import (
    SemanticSegmentationEvalResult,
)
from supervisely.nn.benchmark.utils import (
    calculate_metrics,
    calculate_semsegm_metrics,
    read_coco_datasets,
)
from supervisely.nn.benchmark.visualization.evaluation_result import EvalResult


def _coco_dicts():
    """Two classes with a match, a wrong class, a false positive and a miss."""

    def ann(ann_id, image_id, category_id, x, y, score=None):
        res = {
            "id": ann_id,
            "image_id": image_id,
            "category_id": category_id,
            "bbox": [x, y, 20, 20],
            "area": 400,
            "iscrowd": 0,
            "segmentation": [[x, y, x + 20, y, x + 20, y + 20, x, y + 20]],
            "sly_id": ann_id + 1000,
        }
        if score is not None:
            res["score"] = score
        return res

    base = {
        "images": [
            {
                "id": i,
                "width": 100,
                "height": 100,
                "file_name": f"{i}.png",
                "dataset": "ds",
                "sly_id": i + 100,
            }
            for i in (1, 2)
        ],
        "categories": [{"id": 1, "name": "1"}, {"id": 2, "name": "cat"}],
    }
    gt = dict(base, annotations=[ann(1, 1, 1, 0, 0), ann(2, 1, 2, 50, 50), ann(3, 2, 1, 0, 0)])
    dt = dict(
        base,
        annotations=[
            ann(1, 1, 1, 0, 0, 0.9),
            ann(2, 1, 1, 50, 50, 0.8),
            ann(3, 2, 2, 60, 0, 0.3),
        ],
    )
    return gt, dt


def _detection_eval_data(iou_type, evaluation_params=None):
    gt, dt = read_coco_datasets(*_coco_dicts())
    return calculate_metrics(gt, dt, iouType=iou_type, evaluation_params=evaluation_params)


def _semantic_eval_data(tmp_path):
    pytest.importorskip("torch")
    gt_dir, pred_dir = tmp_path / "gt", tmp_path / "pred"
    for directory, shift in ((gt_dir, 0), (pred_dir, 3)):
        directory.mkdir()
        for i in range(2):
            mask = np.ones((64, 64), dtype=np.uint8)
            mask[10 + shift : 40 + shift, 10 + shift : 40 + shift] = 2
            cv2.imwrite(str(directory / f"{i}.png"), mask)
    eval_data = calculate_semsegm_metrics(
        gt_dir=str(gt_dir),
        pred_dir=str(pred_dir),
        boundary_width=0.01,
        boundary_iou_d=0.02,
        num_workers=0,
        class_names=["background", "cat"],
        result_dir=str(tmp_path),
    )
    eval_data["bg_cls_name"] = "background"
    return eval_data


def _assert_same(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key in expected:
            _assert_same(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            _assert_same(actual_item, expected_item)
    elif isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    elif isinstance(expected, (np.ndarray, np.generic)):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual == expected or (actual != actual and expected != expected)


def _check_loads_like_pickle(eval_data, tmp_path):
    path = tmp_path / "eval_data.pkl"
    BaseEvaluator._dump_pickle(None, eval_data, path)
    with open(path, "rb") as f:
        expected = pickle.load(f)
    _assert_same(load_eval_data_pickle(path), expected)


@pytest.mark.parametrize(
    "iou_type, evaluation_params",
    [
        ("bbox", None),
        ("bbox", {"iou_threshold_per_class": {"1": 0.6, "cat": 0.5}}),
        ("segm", {"iou_threshold": 0.75}),
    ],
)
def test_detection_and_instance_eval_data_loads(tmp_path, iou_type, evaluation_params):
    _check_loads_like_pickle(_detection_eval_data(iou_type, evaluation_params), tmp_path)


def test_semantic_eval_data_loads(tmp_path):
    _check_loads_like_pickle(_semantic_eval_data(tmp_path), tmp_path)


def _call(module, name, *args):
    """A pickle that calls module.name(*args) when loaded."""
    packed_args = pickle.dumps(args, protocol=0)[:-1]  # without the STOP opcode
    return f"c{module}\n{name}\n".encode() + packed_args + b"R."


def _payload(kind, tmp_path):
    marker = tmp_path / "marker"
    code = f"open({str(marker)!r}, 'w').close()"
    if kind == "os.system":
        return _call("os", "system", f"touch '{marker}'"), marker
    if kind in ("exec", "eval"):
        return _call("builtins", kind, code), marker
    if kind == "getattr":
        return _call("builtins", "getattr", "text", "upper"), None
    if kind == "numpy":
        return _call("numpy", "savetxt", str(marker), [1]), marker
    inner = tmp_path / "inner.pkl"
    inner.write_bytes(_call("builtins", "exec", code))
    return _call("pandas", "read_pickle", str(inner)), marker


@pytest.mark.parametrize(
    "kind", ["os.system", "exec", "eval", "getattr", "numpy", "pandas.read_pickle"]
)
def test_call_outside_allowlist_is_refused_without_effect(tmp_path, kind):
    data, marker = _payload(kind, tmp_path)
    if marker is not None:  # the payload does work when nothing restricts it
        pickle.loads(data)
        assert marker.exists()
        marker.unlink()

    _check_refused(data, tmp_path)
    assert marker is None or not marker.exists()


@pytest.mark.parametrize(
    "value",
    [
        np.array(["cat", None, 3], dtype=object),
        np.zeros(3, dtype=[("a", "<f4"), ("b", "<i8")]),
        np.zeros(2, dtype=[("a", "<f8", (3,)), ("b", "<U3", (2,))]),
        np.array(["2026-01-01"], dtype="datetime64[D]"),
        np.array(["ab", "c"]),
        pd.DataFrame({"cls": ["x", None], "score": [0.5, 1.0]}, index=["a", "b"]),
    ],
    ids=["object", "structured", "subarray", "datetime", "unicode", "frame"],
)
def test_plain_numpy_dtypes_load(tmp_path, value):
    path = tmp_path / "eval_data.pkl"
    for protocol in (3, 4, 5):
        # the copy uses the same dtype object, so the file refers to it twice
        path.write_bytes(pickle.dumps({"values": [value, value.copy()]}, protocol=protocol))
        for loaded in load_eval_data_pickle(path)["values"]:
            if isinstance(value, pd.DataFrame):
                pd.testing.assert_frame_equal(loaded, value)
            else:
                assert loaded.dtype == value.dtype
                assert repr(loaded.tolist()) == repr(value.tolist())


def _dtype_state_not_matching(dtype):
    """A pickle of an array whose dtype state says it holds no Python objects."""
    reduce_args = dtype.__reduce__()
    state = list(reduce_args[2])
    state[-1] = 0  # flags

    class Pickler(pickle.Pickler):
        def reducer_override(self, obj):
            if isinstance(obj, np.dtype) and obj == dtype:
                return np.dtype, reduce_args[1], tuple(state)
            if isinstance(obj, np.ndarray):
                return (
                    np.ndarray.__reduce__(obj)[0],
                    (np.ndarray, (0,), b"b"),
                    (1, obj.shape, obj.dtype, False, b"\x00" * obj.nbytes),
                )
            return NotImplemented

    buf = io.BytesIO()
    Pickler(buf, protocol=4).dump(np.zeros(1, dtype=dtype))
    return buf.getvalue()


@pytest.mark.parametrize(
    "dtype",
    [np.dtype(object), np.dtype([("x", object)]), np.dtype((object, (1,)))],
    ids=["object", "structured", "subarray"],
)
def test_dtype_state_not_matching_its_description_is_refused(tmp_path, dtype):
    path = tmp_path / "eval_data.pkl"
    path.write_bytes(_dtype_state_not_matching(dtype))
    with pytest.raises(pickle.UnpicklingError):
        load_eval_data_pickle(path)


class _Reduced:
    """An object that is pickled as the given ``__reduce__`` value."""

    def __init__(self, *value):
        self.value = value

    def __reduce__(self):
        return self.value


_ZEROS = b"\x00" * 8


def _array(dtype, data=_ZEROS):
    """A one-item array of the dtype over the data, as NumPy pickles it."""
    reconstruct = np.zeros(1).__reduce__()[0]
    return _Reduced(reconstruct, (np.ndarray, (0,), b"b"), (1, (1,), dtype, False, data))


def _joined(*parts):
    """One pickle of raw opcodes (bytes) and pickled values (anything else)."""
    ops = (p if isinstance(p, bytes) else pickle.dumps(p, protocol=3)[2:-1] for p in parts)
    return b"\x80\x03" + b"".join(ops) + b"."


def _joined_dict(key, *parts):
    """One pickle of {key: value}, where the parts make the value."""
    return _joined(pickle.EMPTY_DICT, key, *parts, pickle.SETITEM)


def _check_refused(data, tmp_path):
    path = tmp_path / "eval_data.pkl"
    path.write_bytes(data)
    with pytest.raises(pickle.UnpicklingError) as error:
        load_eval_data_pickle(path)
    # refused while it was read, and not because the loaded value is not a dict
    assert "is not a dict" not in str(error.value)


@pytest.mark.parametrize("value", [[], [{}], None, 1, np.arange(3)], ids=repr)
def test_file_without_a_dict_is_refused(tmp_path, value):
    path = tmp_path / "eval_data.pkl"
    path.write_bytes(pickle.dumps(value))
    with pytest.raises(pickle.UnpicklingError, match="is not a dict"):
        load_eval_data_pickle(path)


@pytest.mark.parametrize(
    "dtype", [np.dtype([("x", object)]), np.dtype((object, (1,)))], ids=["structured", "subarray"]
)
def test_python_objects_inside_a_dtype_are_refused(tmp_path, dtype):
    _check_refused(pickle.dumps(dtype), tmp_path)


@pytest.mark.parametrize("route", ["call", "new", "new_index"])
def test_ndarray_constructor_is_refused(tmp_path, route):
    args = {"shape": (1,), "dtype": np.dtype(object), "buffer": _ZEROS}
    if route == "new_index":
        data = _joined(_Reduced(pd.Index([1]).__reduce__()[0], (np.ndarray, args)))
    else:
        opcode = {"call": pickle.REDUCE, "new": pickle.NEWOBJ}[route]
        data = _joined(b"cnumpy\nndarray\n", tuple(args.values()), opcode)
    assert pickle.loads(data).dtype == object  # nothing else in the file is wrong

    _check_refused(data, tmp_path)


@pytest.mark.parametrize(
    "state",
    [
        (3, "|", (np.dtype("<f8"), (4,)), None, None, 8, 1, 0),  # 32 bytes, not 8
        (3, "|", None, ("x",), {"x": (np.dtype("<f4"), 4)}, 8, 1, 16),  # 4 bytes of padding
    ],
    ids=["item-size", "padding"],
)
def test_dtype_different_from_its_description_is_refused(tmp_path, state):
    data = pickle.dumps(_array(_Reduced(np.dtype, ("V8", False, True), state)))
    assert pickle.loads(data).dtype.itemsize == 8

    _check_refused(data, tmp_path)


@pytest.mark.parametrize("name", ["i8,O", "(2,)f8", [("x", "O")], np.dtype("f8")], ids=str)
def test_dtype_not_made_by_a_plain_name_is_refused(tmp_path, name):
    data = _joined(_Reduced(np.dtype, (name,)))
    assert isinstance(pickle.loads(data), np.dtype)

    _check_refused(data, tmp_path)


def test_dtype_state_does_not_change_an_array_that_uses_it(tmp_path):
    dtype = _Reduced()
    array = _array(dtype)
    # The array is in the state of its own dtype, so it is loaded before the state is set
    fields = {"x": (np.dtype("<f8"), 0)}
    state = (4, "|", None, ("x",), fields, 8, 1, 16, {"array": array})
    dtype.value = (np.dtype, ("V8", False, True), state)
    data = pickle.dumps({"dtype": dtype, "array": array})
    assert pickle.loads(data)["array"].dtype.names == ("x",)

    path = tmp_path / "eval_data.pkl"
    path.write_bytes(data)
    loaded = load_eval_data_pickle(path)
    assert loaded["dtype"] == np.dtype([("x", "<f8")])
    assert loaded["array"].dtype == np.dtype("V8")


def test_dtype_does_not_keep_the_fields_of_the_file():
    fields = {"x": (np.dtype("<i8"), 0)}
    dtype = _build_dtype(np.dtype("V8"), (3, "|", None, ("x",), fields, 8, 1, 16))
    fields["x"] = (np.dtype(object), 0)
    assert dtype == np.dtype([("x", "<i8")])


def test_array_over_another_array_is_refused(tmp_path):
    frombuffer = np.zeros(1).__reduce_ex__(5)[0]
    objects = _array(np.dtype(object), [None])
    data = pickle.dumps(_Reduced(frombuffer, (objects, np.dtype("<i8"), (1,), "C")))
    assert pickle.loads(data).dtype == np.int64

    _check_refused(data, tmp_path)


@pytest.mark.parametrize("args", [(np.dtype(object), _ZEROS), (np.dtype(object),)], ids=len)
def test_scalar_of_python_objects_is_refused(tmp_path, args):
    # Not loaded with pickle here: some NumPy versions crash on it
    _check_refused(pickle.dumps(_Reduced(np.float64(1).__reduce__()[0], args)), tmp_path)


@pytest.mark.parametrize(
    "shape", [(64,), (np.int8(64), np.int8(4)), (-1, -1)], ids=["short", "overflow", "negative"]
)
def test_list_of_another_length_than_its_array_is_refused(tmp_path, shape):
    # Not loaded with pickle here: NumPy reads past the end of the list
    data = [] if isinstance(shape[0], np.int8) else [None]
    array = _array(np.dtype(object), data)
    array.value = (*array.value[:2], (1, shape, np.dtype(object), False, data))
    _check_refused(pickle.dumps(array), tmp_path)


@pytest.mark.parametrize("shape, dtype", [((4,), b"b"), ((0,), "<i8")])
def test_array_without_its_data_is_refused(tmp_path, shape, dtype):
    reconstruct = np.zeros(1).__reduce__()[0]
    data = pickle.dumps(_Reduced(reconstruct, (np.ndarray, shape, dtype)))
    assert pickle.loads(data).shape == shape

    _check_refused(data, tmp_path)


def _old_frame(index_length=3, columns="a", placement=None):
    """A frame with one block of 1x3 values, in the form of pandas before 1.3."""
    axes = [pd.Index(list(columns)), pd.RangeIndex(index_length)]
    values = np.arange(3.0).reshape(1, 3)
    blocks = [{"values": values, "mgr_locs": placement or slice(0, len(columns), 1)}]
    state = (axes, [values], [axes[0]], {"0.14.1": {"axes": axes, "blocks": blocks}})
    manager = b"cpandas.core.internals.managers\nBlockManager\n)" + pickle.NEWOBJ
    return (
        b"cpandas.core.frame\nDataFrame\n)" + pickle.NEWOBJ + b"}",
        *("_mgr", manager, state, pickle.BUILD + pickle.SETITEM),
        *("_typ", "dataframe", pickle.SETITEM + pickle.BUILD),
    )


def test_frame_of_old_pandas_loads(tmp_path):
    path = tmp_path / "eval_data.pkl"
    path.write_bytes(_joined_dict("frame", *_old_frame()))
    expected = pd.DataFrame({"a": np.arange(3.0)})
    pd.testing.assert_frame_equal(load_eval_data_pickle(path)["frame"], expected)


@pytest.mark.parametrize(
    "kwargs",
    [{"index_length": 6}, {"columns": "abcdef"}, {"placement": slice(5, 6, 1)}],
    ids=["index", "columns", "placement"],
)
def test_frame_different_from_its_values_is_refused(tmp_path, kwargs):
    _check_refused(_joined(*_old_frame(**kwargs)), tmp_path)


def test_frame_is_checked_before_the_file_uses_it(tmp_path):
    # defaultdict(list, frame) reads the columns; then the frame gets a valid state
    frame = _old_frame(index_length=6)
    data = _joined(
        b"ccollections\ndefaultdict\n(cbuiltins\nlist\n",
        *frame,
        b"q\xfat" + pickle.REDUCE + b"h\xfa",
        *_old_frame()[1:],
        pickle.TUPLE2,
    )
    _check_refused(data, tmp_path)


def test_frame_does_not_keep_the_axes_of_the_file():
    frame = pd.DataFrame({"a": np.arange(3.0)})
    axes = list(frame._mgr.axes)
    manager = _Manager(list(frame._mgr.blocks), axes)
    built = _build_frame({"_mgr": manager, "_typ": "dataframe"})
    axes[1] = pd.RangeIndex(6)
    pd.testing.assert_frame_equal(built, frame)


def test_frames_do_not_share_blocks():
    manager = pd.DataFrame({"a": np.arange(3.0)})._mgr
    parts = _Manager(manager.blocks, manager.axes)
    frames = [_build_frame({"_mgr": parts, "_typ": "dataframe"}) for _ in range(2)]
    assert frames[0]._mgr.blocks[0] is not frames[1]._mgr.blocks[0]


def test_frame_keeps_only_the_state_that_pandas_writes():
    manager = pd.DataFrame({"a": np.arange(3.0)})._mgr
    state = {"_typ": "dataframe", "attrs": {"unit": "px"}, "copy": list}
    frame = _build_frame({**state, "_mgr": _Manager(manager.blocks, manager.axes)})
    assert frame.attrs == {"unit": "px"}
    assert "copy" not in vars(frame)


def test_frame_over_another_frame_is_refused(tmp_path):
    frame = pd.DataFrame({"a": np.arange(3.0)})
    state = {"_mgr": frame, "_typ": "dataframe"}
    data = _joined(b"cpandas.core.frame\nDataFrame\n)" + pickle.NEWOBJ, state, pickle.BUILD)
    _check_refused(data, tmp_path)


def test_extension_code_is_refused(tmp_path):
    copyreg.add_extension("builtins", "len", 240)
    try:
        data = pickle.dumps(len, protocol=2)
        assert pickle.EXT1 in data and pickle.loads(data) is len
        _check_refused(data, tmp_path)
    finally:
        copyreg.remove_extension("builtins", "len", 240)


@pytest.mark.parametrize("data", [b"", b"\x80\x04", b"\x80\x04K\x01"], ids=len)
def test_incomplete_file_is_refused(tmp_path, data):
    _check_refused(data, tmp_path)


def test_second_state_of_an_array_is_refused(tmp_path):
    state = (1, (1,), np.dtype("<f8"), False, _ZEROS)
    data = _joined(np.ones(4), state, pickle.BUILD)
    assert pickle.loads(data).shape == (1,)

    _check_refused(data, tmp_path)


@pytest.mark.parametrize("name", ["Index", "_new_Index"])
def test_state_of_a_class_or_function_is_refused(tmp_path, name):
    target = getattr(pd.core.indexes.base, name)
    code = f"cpandas.core.indexes.base\n{name}\n".encode()
    data = _joined(code, (None, {"set_by_file": 1}), pickle.BUILD)
    assert pickle.loads(data).set_by_file == 1
    del target.set_by_file

    _check_refused(data, tmp_path)
    assert not hasattr(target, "set_by_file")


# np.arange(3, dtype="<i8") pickled by NumPy 1.26 with protocol 5
_NUMPY_1_PROTOCOL_5 = (
    b"\x80\x05\x95\x8b\x00\x00\x00\x00\x00\x00\x00\x8c\x12numpy.core.numeric\x94\x8c\x0b"
    b"_frombuffer\x94\x93\x94(\x96\x18\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    b"\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x94\x8c"
    b"\x05numpy\x94\x8c\x05dtype\x94\x93\x94\x8c\x02i8\x94\x89\x88\x87\x94R\x94(K\x03\x8c"
    b"\x01<\x94NNNJ\xff\xff\xff\xffJ\xff\xff\xff\xffK\x00t\x94bK\x03\x85\x94\x8c\x01C\x94t"
    b"\x94R\x94."
)


def test_files_written_by_numpy_1_load(tmp_path):
    path = tmp_path / "eval_data.pkl"
    value = {"array": np.arange(3, dtype="<i8"), "scalar": np.float64(0.5)}
    data = pickle.dumps(value, protocol=3).replace(b"cnumpy._core.", b"cnumpy.core.")
    assert b"cnumpy.core.multiarray\n_reconstruct" in data
    assert b"cnumpy.core.multiarray\nscalar" in data
    path.write_bytes(data)
    _assert_same(load_eval_data_pickle(path), value)

    path.write_bytes(_joined_dict("array", _NUMPY_1_PROTOCOL_5[2:-1]))
    _assert_same(load_eval_data_pickle(path), {"array": value["array"]})


def _read_detection(path):
    result = ObjectDetectionEvalResult()
    result._read_files(str(path))
    return result.eval_data


def _read_semantic(path):
    result = SemanticSegmentationEvalResult()
    result._read_files(str(path))
    return result.eval_data


def _read_visualization(path):
    result = EvalResult.__new__(EvalResult)  # __init__ downloads from Team Files
    result.local_dir = str(path.parent)
    result.eval_data = None
    result._read_eval_data()
    return result.eval_data


@pytest.fixture(params=["detection", "semantic", "visualization"])
def evaluation(request, tmp_path):
    """An evaluation folder with a refused eval_data.pkl, its reader and its real data."""
    path = tmp_path / "evaluation"
    path.mkdir()
    if request.param == "semantic":
        read, eval_data = _read_semantic, _semantic_eval_data(tmp_path)
    else:
        read = _read_detection
        if request.param == "visualization":
            pytest.importorskip("sklearn")  # EvalResult calculates the metrics on load
            read = _read_visualization
        eval_data = _detection_eval_data("bbox")
        for name, coco in zip(("cocoGt.json", "cocoDt.json"), _coco_dicts()):
            (path / name).write_text(json.dumps(coco))
        (path / "inference_info.json").write_text("{}")
    data, marker = _payload("exec", tmp_path)
    (path / "eval_data.pkl").write_bytes(data)
    return path, read, eval_data, marker


def test_readers_open_accepted_pickle(evaluation):
    path, read, eval_data, _ = evaluation
    BaseEvaluator._dump_pickle(None, eval_data, path / "eval_data.pkl")
    with open(path / "eval_data.pkl", "rb") as f:
        expected = pickle.load(f)
    assert not (path / "eval_data.zip").exists()  # the readers would fall back to it

    _assert_same(read(path), expected)


@pytest.mark.parametrize("content", ["payload", "empty list"])
def test_refused_pickle_falls_back_to_archive(evaluation, content):
    path, read, eval_data, marker = evaluation
    if content == "empty list":
        (path / "eval_data.pkl").write_bytes(pickle.dumps([]))
    evaluator = BaseEvaluator(str(path), str(path), result_dir=str(path), evaluation_params={})
    evaluator.eval_data = eval_data
    evaluator._dump_eval_results_archive()

    loaded = read(path)

    assert set(loaded) == set(eval_data)
    if "matches" in eval_data:
        assert [m["type"] for m in loaded["matches"]] == [m["type"] for m in eval_data["matches"]]
        np.testing.assert_array_equal(
            loaded["coco_metrics"]["precision"], eval_data["coco_metrics"]["precision"]
        )
    else:
        np.testing.assert_array_equal(loaded["confusion_matrix"], eval_data["confusion_matrix"])
    assert not marker.exists()


def test_refused_pickle_without_archive_asks_to_evaluate_again(evaluation):
    path, read, _, marker = evaluation

    with pytest.raises(ValueError, match="run the evaluation again"):
        read(path)
    assert not marker.exists()
