import os
from types import SimpleNamespace

import numpy as np
import pytest

import supervisely as sly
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


def test_datasets_split_with_project_fs_set_later(local_project):
    widget = TrainValSplits()
    widget._project_fs = local_project
    widget._get_datasets_content()
    widget._train_ds_select.set_value(["ds_a"])
    widget._val_ds_select.set_value(["ds_b"])
    widget.set_split_method("datasets")
    train_set, val_set = widget.get_splits()
    assert {i.dataset_name for i in train_set} == {"ds_a"}
    assert {i.dataset_name for i in val_set} == {"ds_b"}


def test_tags_split_with_project_fs_set_later(local_project):
    widget = TrainValSplits()
    widget._project_fs = local_project
    widget._get_tags_content()
    widget.set_tags_splits("train", "val", "ignore")
    train_set, val_set = widget.get_splits()
    assert (len(train_set), len(val_set)) == (6, 4)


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
