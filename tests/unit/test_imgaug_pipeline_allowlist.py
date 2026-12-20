"""build_pipeline must only build imgaug augmenters, never other attributes reachable from iaa.

imgaug.augmenters re-exports modules such as os and sys, so a pipeline config entry
{"category": "os", "name": "system", "params": {"command": ...}} used to run a shell command.
A fake imgaug package is used because the real one does not import with NumPy 2.
"""

import sys
import types

import pytest


@pytest.fixture
def fake_imgaug(monkeypatch):
    imgaug = types.ModuleType("imgaug")
    iaa = types.ModuleType("imgaug.augmenters")
    meta = types.ModuleType("imgaug.augmenters.meta")
    arithmetic = types.ModuleType("imgaug.augmenters.arithmetic")

    class Augmenter:
        def __init__(self, **params):
            self.params = params

    class Add(Augmenter):
        pass

    class Sequential(Augmenter):
        def __init__(self, children, random_order=False):
            super().__init__()
            self.children = children

    class Sometimes(Augmenter):
        def __init__(self, p, then_list):
            super().__init__()
            self.then_list = then_list

    def not_an_augmenter(**params):
        raise AssertionError("must not be called")

    # imgaug keeps renamed augmenters as functions defined in the augmenter module
    def ContrastNormalization(**params):  # pylint: disable=invalid-name
        return Add(**params)

    def add_scalar(**params):
        raise AssertionError("must not be called")

    ContrastNormalization.__module__ = add_scalar.__module__ = arithmetic.__name__

    meta.Augmenter, meta.Sequential, meta.Sometimes = Augmenter, Sequential, Sometimes
    arithmetic.Add, arithmetic.helper = Add, not_an_augmenter
    arithmetic.ContrastNormalization, arithmetic.add_scalar = ContrastNormalization, add_scalar
    iaa.meta, iaa.arithmetic, iaa.Sequential = meta, arithmetic, Sequential
    calls = []
    leaked_os = types.ModuleType("os")
    leaked_os.system = lambda command: calls.append(command)
    iaa.os = leaked_os  # what `from imgaug.augmenters.debug import *` leaks in imgaug 0.4.0
    imgaug.augmenters = iaa
    for name, mod in {
        "imgaug": imgaug,
        "imgaug.augmenters": iaa,
        "imgaug.augmenters.meta": meta,
        "imgaug.augmenters.arithmetic": arithmetic,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return types.SimpleNamespace(iaa=iaa, Add=Add, calls=calls)


def test_augmenter_classes_still_build(fake_imgaug):
    from supervisely.aug import imgaug_utils

    pipeline = imgaug_utils.build_pipeline(
        [{"category": "arithmetic", "name": "Add", "params": {"value": [-10, 10]}}]
    )
    (aug,) = pipeline.children
    assert isinstance(aug, fake_imgaug.Add)
    assert aug.params == {"value": (-10, 10)}


@pytest.mark.parametrize(
    "category,name",
    [
        ("os", "system"),
        ("arithmetic", "helper"),
        ("arithmetic", "add_scalar"),  # a helper function of the augmenter module
        ("meta", "__class__"),
        ("nope", "Add"),
    ],
)
def test_anything_else_is_rejected_without_being_called(fake_imgaug, category, name):
    from supervisely.aug import imgaug_utils

    with pytest.raises(ValueError, match="Unknown augmentation"):
        imgaug_utils.build_pipeline(
            [{"category": category, "name": name, "params": {"command": "touch /tmp/pwned"}}]
        )
    assert fake_imgaug.calls == []


def test_renamed_augmenter_functions_build(fake_imgaug):
    from supervisely.aug import imgaug_utils

    pipeline = imgaug_utils.build_pipeline(
        [{"category": "arithmetic", "name": "ContrastNormalization", "params": {"alpha": [0.5, 1.5]}}]
    )
    (aug,) = pipeline.children
    assert isinstance(aug, fake_imgaug.Add)
    assert aug.params == {"alpha": (0.5, 1.5)}


def _real_imgaug():
    try:
        import imgaug.augmenters as iaa
    except Exception as e:  # pylint: disable=broad-except
        pytest.skip(f"imgaug does not import here: {e}")
    return iaa


@pytest.mark.parametrize(
    "category,name",
    [
        ("arithmetic", "ContrastNormalization"),
        ("flip", "HorizontalFlip"),
        ("flip", "VerticalFlip"),
        ("size", "Scale"),
        ("blend", "Alpha"),
        ("color", "InColorspace"),
    ],
)
def test_real_imgaug_renamed_augmenters_resolve(category, name):
    _real_imgaug()
    from supervisely.aug import imgaug_utils

    assert imgaug_utils.get_function(category, name) is not None
    assert isinstance(imgaug_utils.get_default_params_by_name(category, name), list)


def test_real_imgaug_pipeline_with_renamed_augmenters():
    iaa = _real_imgaug()
    from supervisely.aug import imgaug_utils

    pipeline = imgaug_utils.build_pipeline(
        [
            {"category": "arithmetic", "name": "ContrastNormalization", "params": {"alpha": [0.5, 1.5]}},
            {"category": "flip", "name": "HorizontalFlip", "params": {"p": 0.5}},
        ]
    )
    assert isinstance(pipeline, iaa.Sequential)
    assert len(pipeline) == 2


@pytest.mark.parametrize(
    "category,name",
    [
        ("os", "system"),
        ("arithmetic", "os"),
        ("arithmetic", "add_scalar"),
        ("debug", "SaveDebugImageEveryNBatches"),  # writes into a folder from the params
    ],
)
def test_real_imgaug_non_augmenters_rejected(category, name):
    _real_imgaug()
    from supervisely.aug import imgaug_utils

    assert imgaug_utils.get_function(category, name) is None


def test_load_imgaug_builds_augmenters(fake_imgaug):
    from supervisely.aug.aug import load_imgaug

    pipeline = load_imgaug(
        {"pipeline": [{"category": "arithmetic", "name": "Add", "params": {"value": 5}}]}
    )
    (aug,) = pipeline.children
    assert isinstance(aug, fake_imgaug.Add)


@pytest.mark.parametrize("category,name", [("os", "system"), ("arithmetic", "helper")])
def test_load_imgaug_rejects_anything_else_without_calling_it(fake_imgaug, category, name):
    """sly.aug.load_imgaug reads the same pipeline configs as build_pipeline."""
    from supervisely.aug.aug import load_imgaug

    with pytest.raises(ValueError, match="Unknown augmentation"):
        load_imgaug(
            {"pipeline": [{"category": category, "name": name, "params": {"command": "touch /tmp/pwned"}}]}
        )
    assert fake_imgaug.calls == []
