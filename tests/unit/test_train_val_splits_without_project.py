import os
import re
from types import SimpleNamespace

import numpy as np
import pytest

import supervisely as sly
from supervisely.app import DataJson
from supervisely.app.widgets import (
    Field,
    RadioTabs,
    SelectString,
    SelectTagMeta,
    Sidebar,
    Text,
)
from supervisely.app.widgets.train_val_splits import train_val_splits as tvs_module
from supervisely.app.widgets.train_val_splits.split_method import SplitMethod
from supervisely.app.widgets.train_val_splits.train_val_splits import TrainValSplits


@pytest.fixture(autouse=True)
def offline_api_env(monkeypatch):
    """Child widgets create an Api client in their constructors; it must not need a server here."""
    monkeypatch.setenv("SERVER_ADDRESS", "http://localhost")
    monkeypatch.setenv("API_TOKEN", "x" * 128)
    monkeypatch.setenv("TEAM_ID", "1")
    monkeypatch.setenv("WORKSPACE_ID", "1")
    monkeypatch.delenv("PROJECT_ID", raising=False)


@pytest.fixture
def local_project(tmp_path):
    """Image project with datasets ds_a (6 items) and ds_b (4 items), every item tagged train or val."""
    train_tag = sly.TagMeta("train", sly.TagValueType.NONE)
    val_tag = sly.TagMeta("val", sly.TagValueType.NONE)
    obj_class = sly.ObjClass("box", sly.Rectangle)
    meta = sly.ProjectMeta(obj_classes=[obj_class], tag_metas=[train_tag, val_tag])
    project = sly.Project(str(tmp_path / "project"), sly.OpenMode.CREATE)
    project.set_meta(meta)
    for ds_name, count in (("ds_a", 6), ("ds_b", 4)):
        dataset = project.create_dataset(ds_name)
        for i in range(count):
            tag = train_tag if i % 3 else val_tag
            ann = sly.Annotation(
                (16, 16),
                labels=[sly.Label(sly.Rectangle(1, 1, 8, 8), obj_class)],
                img_tags=[sly.Tag(tag)],
            )
            dataset.add_item_np(f"{ds_name}_{i}.png", np.zeros((16, 16, 3), np.uint8), ann=ann)
    return sly.Project(project.directory, sly.OpenMode.READ)


def test_builds_without_project():
    widget = TrainValSplits(project_id=None, collections_splits=True)
    labels = [item["label"] for item in widget._untagged_select.get_json_data()["items"]]
    assert labels[0] == "add untagged items to train set"


def test_random_split_with_project_fs_set_later(local_project):
    widget = TrainValSplits()
    widget._project_fs = local_project
    widget.set_split_method("random")
    train_set, val_set = widget.get_splits()
    assert (len(train_set), len(val_set)) == (8, 2)
    assert widget._project_type == "images"
    widget.set_random_splits("train", 50)
    train_set, val_set = widget.get_splits()
    assert (len(train_set), len(val_set)) == (5, 5)


def _image_project(directory, items_count):
    project = sly.Project(str(directory), sly.OpenMode.CREATE)
    project.set_meta(sly.ProjectMeta())
    dataset = project.create_dataset("ds")
    for i in range(items_count):
        dataset.add_item_np(f"{i}.png", np.zeros((4, 4, 3), np.uint8))
    return sly.Project(project.directory, sly.OpenMode.READ)


@pytest.mark.parametrize("items_count, train_percent", [(5, 90), (2, 80), (7, 80)])
def test_random_split_set_later_matches_split_built_with_project(
    tmp_path, items_count, train_percent
):
    project = _image_project(tmp_path / "project", items_count)
    built_with_project = TrainValSplits(project_fs=project)
    built_with_project.set_random_splits("train", train_percent)
    set_later = TrainValSplits()
    set_later._project_fs = project
    set_later.set_random_splits("train", train_percent)
    expected = tuple(len(split) for split in built_with_project.get_splits())
    assert tuple(len(split) for split in set_later.get_splits()) == expected


@pytest.mark.parametrize(
    "items_count, train_percent, expected",
    [(58, 50, (29, 29)), (10, 1, (1, 9)), (10, 99, (9, 1)), (5, 90, (4, 1)), (1, 80, (1, 0))],
)
def test_random_split_set_later_counts_like_the_slider(
    tmp_path, items_count, train_percent, expected
):
    widget = TrainValSplits()
    widget._project_fs = _image_project(tmp_path / "project", items_count)
    widget.set_random_splits("train", train_percent)
    assert tuple(len(split) for split in widget.get_splits()) == expected


def test_no_project_fields_show_placeholder_not_none():
    widget = TrainValSplits()
    html = widget._content.to_html()
    assert "\n  None\n</sly-field>" not in html
    fields = {
        item.title: [w for w in item.content._widgets if isinstance(w, sly.app.widgets.Field)]
        for item in widget._content._items
    }
    placeholders = [
        field._content
        for tab in (SplitMethod.TAGS, SplitMethod.DATASETS)
        for field in fields[tab][:2]
    ]
    assert [type(p).__name__ for p in placeholders] == ["Text"] * 4
    assert {p.text for p in placeholders} == {
        "Not available: the widget was created without a project"
    }


def _tab_disabled(widget, tab):
    return DataJson()[widget._content.widget_id]["tabsOptions"][tab]["disabled"]


def _visible_selectors(widget, tab):
    item = next(i for i in widget._content._items if i.name == tab)
    return [w._content for w in item.content._widgets if isinstance(w, Field)][:2]


def test_tags_and_datasets_tabs_disabled_only_without_project(local_project):
    without_project = TrainValSplits()
    assert _tab_disabled(without_project, SplitMethod.TAGS)
    assert _tab_disabled(without_project, SplitMethod.DATASETS)
    assert not _tab_disabled(without_project, SplitMethod.RANDOM)
    with_project = TrainValSplits(project_fs=local_project)
    assert not _tab_disabled(with_project, SplitMethod.TAGS)
    assert not _tab_disabled(with_project, SplitMethod.DATASETS)


def test_disabled_tab_radio_is_disabled_too():
    widget = TrainValSplits()
    html = widget._content.to_html()
    radios = {
        re.search(r'label="([^"]*)"', tag).group(1): tag
        for tag in re.findall(r"<el-radio[^>]*>", html)
    }
    for tab in (SplitMethod.TAGS, SplitMethod.DATASETS):
        binding = f":disabled=\"data.{widget._content.widget_id}.tabsOptions['{tab}'].disabled\""
        assert binding in radios[tab]


def test_selectors_in_tabs_an_app_built_itself_are_used(local_project):
    widget = TrainValSplits(project_fs=local_project)
    widget._train_ds_select = SelectString(["ds_a", "ds_b"], multiple=True)
    widget._val_ds_select = SelectString(["ds_a", "ds_b"], multiple=True)
    widget._content = RadioTabs(
        titles=[SplitMethod.DATASETS],
        contents=[
            Sidebar(left_content=widget._train_ds_select, right_content=widget._val_ds_select)
        ],
    )
    widget._train_ds_select.set_value(["ds_a"])
    widget._val_ds_select.set_value(["ds_b"])
    assert tuple(len(s) for s in widget.get_splits()) == (6, 4)


def test_tags_rebuilt_after_project_set_are_not_used_while_hidden(local_project):
    widget = TrainValSplits()
    widget._project_fs = local_project
    widget._get_tags_content()
    assert [type(w) for w in _visible_selectors(widget, SplitMethod.TAGS)] == [Text, Text]
    with pytest.raises(ValueError, match="Tags split is not available"):
        widget.set_tags_splits("train", "val", "ignore")
    widget.set_split_method("tags")
    with pytest.raises(ValueError, match="Tags split is not available"):
        widget.get_splits()


def test_datasets_rebuilt_after_project_set_are_not_used_while_hidden(local_project):
    widget = TrainValSplits()
    widget._project_fs = local_project
    widget._get_datasets_content()
    widget._train_ds_select.set_value(["ds_a"])
    widget._val_ds_select.set_value(["ds_a"])
    assert [type(w) for w in _visible_selectors(widget, SplitMethod.DATASETS)] == [Text, Text]
    widget.set_split_method("datasets")
    with pytest.raises(ValueError, match="Datasets split is not available"):
        widget.get_splits()


def _show_rebuilt_tabs(widget):
    """What an app does to show tabs rebuilt for a project (e.g. inside a ReloadableArea)."""
    widget._content = RadioTabs(
        titles=[SplitMethod.TAGS, SplitMethod.DATASETS],
        contents=[widget._get_tags_content(), widget._get_datasets_content()],
    )


def test_tags_split_with_project_fs_set_later_and_tabs_shown(local_project):
    widget = TrainValSplits()
    widget._project_fs = local_project
    _show_rebuilt_tabs(widget)
    assert isinstance(_visible_selectors(widget, SplitMethod.TAGS)[0], SelectTagMeta)
    widget.set_tags_splits("train", "val", "ignore")
    train_set, val_set = widget.get_splits()
    assert (len(train_set), len(val_set)) == (6, 4)


def test_datasets_split_with_project_fs_set_later_and_tabs_shown(local_project):
    widget = TrainValSplits()
    widget._project_fs = local_project
    _show_rebuilt_tabs(widget)
    widget._train_ds_select.set_value(["ds_a"])
    widget._val_ds_select.set_value(["ds_b"])
    widget.set_split_method("datasets")
    train_set, val_set = widget.get_splits()
    assert {i.dataset_name for i in train_set} == {"ds_a"}
    assert {i.dataset_name for i in val_set} == {"ds_b"}


def test_tags_split_without_any_tag_selected_raises(local_project):
    widget = TrainValSplits(project_fs=local_project)
    widget.set_split_method("tags")
    with pytest.raises(ValueError, match="select a train tag or a validation tag"):
        widget.get_splits()


@pytest.mark.parametrize(
    "split, percent, expected", [("train", 80.0, (8, 2)), ("val", 20.5, (7, 3))]
)
def test_random_split_set_later_accepts_float_percent(tmp_path, split, percent, expected):
    widget = TrainValSplits()
    widget._project_fs = _image_project(tmp_path / "project", 10)
    widget.set_random_splits(split, percent)
    assert tuple(len(s) for s in widget.get_splits()) == expected


# Results with a project passed at construction, pinned to what the widget returned before it
# could be created without a project.
CONSTRUCTION_RANDOM_CASES = [(10, 1, (0, 10)), (58, 50, (28, 30)), (1, 80, (0, 1))]


@pytest.mark.parametrize("items_count, train_percent, expected", CONSTRUCTION_RANDOM_CASES)
def test_random_split_built_with_project_fs_unchanged(
    tmp_path, items_count, train_percent, expected
):
    widget = TrainValSplits(project_fs=_image_project(tmp_path / "project", items_count))
    widget.set_random_splits("train", train_percent)
    assert tuple(len(s) for s in widget.get_splits()) == expected


def _fake_project_id_api(monkeypatch, project, tmp_path, project_type="images"):
    project_info = SimpleNamespace(id=7, type=project_type, items_count=project.total_items)
    fake_api = SimpleNamespace(project=SimpleNamespace(get_info_by_id=lambda *a, **k: project_info))
    monkeypatch.setattr(tvs_module, "Api", lambda: fake_api)
    data_dir = tmp_path / "app_data"
    data_dir.mkdir()
    monkeypatch.setattr(tvs_module, "get_data_dir", lambda: str(data_dir))

    def fake_download(api, project_id, dest_dir, *args, **kwargs):
        sly.fs.copy_dir_recursively(project.directory, dest_dir)

    monkeypatch.setattr(sly.Project, "download", staticmethod(fake_download))
    return fake_api


@pytest.mark.parametrize("items_count, train_percent, expected", CONSTRUCTION_RANDOM_CASES)
def test_random_split_built_with_project_id_unchanged(
    monkeypatch, tmp_path, items_count, train_percent, expected
):
    project = _image_project(tmp_path / "project", items_count)
    _fake_project_id_api(monkeypatch, project, tmp_path)
    widget = TrainValSplits(project_id=7, tags_splits=False, datasets_splits=False)
    widget.set_random_splits("train", train_percent)
    assert tuple(len(s) for s in widget.get_splits()) == expected


def test_tags_split_built_with_project_fs_unchanged(local_project):
    widget = TrainValSplits(project_fs=local_project)
    widget.set_tags_splits("train", "val", "ignore")
    train_set, val_set = widget.get_splits()
    assert (len(train_set), len(val_set)) == (6, 4)
    widget.set_tags_splits("train", "train", "ignore")
    assert tuple(len(s) for s in widget.get_splits()) == (6, 6)


def test_datasets_split_built_with_project_fs_unchanged(local_project):
    widget = TrainValSplits(project_fs=local_project)
    widget._train_ds_select.set_value(["ds_a"])
    widget._val_ds_select.set_value(["ds_b"])
    widget.set_split_method("datasets")
    train_set, val_set = widget.get_splits()
    assert (len(train_set), len(val_set)) == (6, 4)
    assert {i.dataset_name for i in train_set} == {"ds_a"}
    assert {i.dataset_name for i in val_set} == {"ds_b"}


def test_tags_content_built_later_names_the_project_type(local_project):
    widget = TrainValSplits()
    widget._project_fs = local_project
    widget._get_tags_content()
    labels = [item["label"] for item in widget._untagged_select.get_json_data()["items"]]
    assert labels[0] == "add untagged images to train set"


def test_datasets_content_built_later_filters_by_project_type(monkeypatch, tmp_path, local_project):
    _fake_project_id_api(monkeypatch, local_project, tmp_path)
    widget = TrainValSplits()
    widget._project_id = 7
    widget._get_datasets_content()
    assert widget._project_type == "images"
    assert widget._train_ds_select._project_types == ["images"]
    assert widget._val_ds_select._project_types == ["images"]


def test_project_class_follows_a_switched_project_id(monkeypatch):
    infos = {
        7: SimpleNamespace(id=7, type="images", items_count=1),
        8: SimpleNamespace(id=8, type="videos", items_count=1),
    }
    fake_api = SimpleNamespace(
        project=SimpleNamespace(get_info_by_id=lambda project_id, **k: infos[project_id])
    )
    monkeypatch.setattr(tvs_module, "Api", lambda: fake_api)
    widget = TrainValSplits()
    widget._project_id = 7
    widget._update_project_type()
    assert widget._project_class is sly.Project
    widget._project_id = 8
    widget._update_project_type()
    assert widget._project_type == "videos"
    assert widget._project_class is sly.VideoProject


def test_tags_split_without_tag_selectors_raises_value_error(local_project):
    widget = TrainValSplits()
    widget._project_fs = local_project
    widget._content.set_active_tab(SplitMethod.TAGS)
    with pytest.raises(ValueError, match="Tags split is not available"):
        widget.get_splits()


def test_api_created_when_project_id_and_project_fs_are_set(monkeypatch, local_project):
    fake_api = SimpleNamespace()
    monkeypatch.setattr(tvs_module, "Api", lambda: fake_api)
    widget = TrainValSplits()
    widget._project_fs = local_project
    widget._project_id = 1
    widget._update_project_type()
    assert widget._api is fake_api
    assert widget._project_type == "images"


def test_failed_split_removes_temporary_download(monkeypatch, tmp_path, local_project):
    data_dir = tmp_path / "app_data"
    data_dir.mkdir()
    monkeypatch.setattr(tvs_module, "get_data_dir", lambda: str(data_dir))
    project_info = SimpleNamespace(id=7, type="images", items_count=10)
    fake_api = SimpleNamespace(project=SimpleNamespace(get_info_by_id=lambda *a, **k: project_info))
    monkeypatch.setattr(tvs_module, "Api", lambda: fake_api)

    def fake_download(api, project_id, dest_dir, *args, **kwargs):
        sly.fs.copy_dir_recursively(local_project.directory, dest_dir)

    def failing_split(*args, **kwargs):
        raise RuntimeError("split failed")

    monkeypatch.setattr(sly.Project, "download", staticmethod(fake_download))
    monkeypatch.setattr(sly.Project, "get_train_val_splits_by_count", staticmethod(failing_split))

    widget = TrainValSplits()
    widget._project_id = 7
    widget.set_split_method("random")
    with pytest.raises(RuntimeError, match="split failed"):
        widget.get_splits()
    assert os.listdir(data_dir) == []


def test_datasets_split_without_selectors_raises_before_download(monkeypatch):
    project_info = SimpleNamespace(id=7, type="images", items_count=10)
    fake_api = SimpleNamespace(project=SimpleNamespace(get_info_by_id=lambda *a, **k: project_info))
    monkeypatch.setattr(tvs_module, "Api", lambda: fake_api)
    downloads = []
    monkeypatch.setattr(
        sly.Project, "download", staticmethod(lambda *args, **kwargs: downloads.append(args))
    )
    widget = TrainValSplits()
    widget._project_id = 7
    widget.set_split_method("datasets")
    with pytest.raises(ValueError, match="Datasets split is not available"):
        widget.get_splits()
    assert downloads == []


def test_datasets_split_without_selectors_raises_with_project_fs(local_project):
    widget = TrainValSplits()
    widget._project_fs = local_project
    widget.set_split_method("datasets")
    with pytest.raises(ValueError, match="Datasets split is not available"):
        widget.get_splits()


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda w: w.get_train_tag(), "Tags split"),
        (lambda w: w.get_val_tag(), "Tags split"),
        (lambda w: w.set_tags_splits("train", "val", "ignore"), "Tags split"),
        (lambda w: w.get_train_dataset_ids(), "Datasets split"),
        (lambda w: w.get_val_dataset_ids(), "Datasets split"),
        (lambda w: w.set_datasets_splits([1], [2]), "Datasets split"),
    ],
)
def test_selector_methods_without_project_raise_value_error(call, message):
    widget = TrainValSplits()
    with pytest.raises(ValueError, match=message):
        call(widget)
    assert widget.get_split_method() == SplitMethod.RANDOM
