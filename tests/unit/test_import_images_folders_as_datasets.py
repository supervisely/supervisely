"""Images without annotations: input folders -> nested datasets (``folders_as_datasets``).

Runs ImportManager on local folders with an in-memory stand-in for the API, so the
resulting dataset tree and image names can be checked without a Supervisely instance.
"""

import json
import os
import shutil
import threading
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import supervisely.convert.converter as converter_module
import supervisely.convert.image.image_converter as image_converter_module
from supervisely.app import get_data_dir
from supervisely.convert.converter import ImportManager
from supervisely.convert.image.image_converter import (
    _FOLDER_DATASETS,
    _FOLDER_ITEMS,
    ImageConverter,
    _group_items_by_folders,
)
from supervisely.project.project_type import ProjectType

# ----------------------------------------------------------------------------- fake API


class _FakeDatasetApi:
    def __init__(self, store):
        self._s = store

    def _info(self, ds):
        return SimpleNamespace(
            id=ds["id"],
            name=ds["name"],
            project_id=1,
            parent_id=ds["parent_id"],
            items_count=len(self._s.images[ds["id"]]),
        )

    def add(self, name, parent_id=None):
        ds_id = 100 + len(self._s.datasets)
        self._s.datasets[ds_id] = {"id": ds_id, "name": name, "parent_id": parent_id}
        self._s.images[ds_id] = []
        return self._info(self._s.datasets[ds_id])

    def get_info_by_id(self, ds_id, raise_error=False):
        return self._info(self._s.datasets[ds_id])

    def get_list(self, project_id, filters=None, recursive=False, parent_id=None):
        res = [
            self._info(d)
            for d in self._s.datasets.values()
            if recursive or d["parent_id"] == parent_id
        ]
        for f in filters or []:
            res = [d for d in res if getattr(d, f["field"]) == f["value"]]
        return res

    def get_info_by_name(self, project_id, name, parent_id=None):
        found = self.get_list(project_id, [{"field": "name", "value": name}], parent_id=parent_id)
        return found[0] if found else None

    def _get_effective_new_name(self, project_id, name, change_name_if_conflict, parent_id=None):
        res, i = name, 1
        while change_name_if_conflict and self.get_info_by_name(project_id, res, parent_id):
            res, i = f"{name}_{i:03d}", i + 1
        return res

    def create(self, project_id, name, change_name_if_conflict=False, parent_id=None, **kw):
        name = self._get_effective_new_name(project_id, name, change_name_if_conflict, parent_id)
        self._s.calls.append(("dataset.create", name, parent_id))
        return self.add(name, parent_id)

    def update(self, ds_id, name=None, **kw):
        self._s.calls.append(("dataset.update", ds_id, name))
        self._s.datasets[ds_id]["name"] = name
        return self._info(self._s.datasets[ds_id])


class _FakeImageApi:
    def __init__(self, store):
        self._s = store

    def get_list(self, ds_id):
        return [SimpleNamespace(name=n) for n in self._s.images[ds_id]]

    def upload_paths(self, ds_id, names, paths, metas=None, conflict_resolution=None, **kw):
        self._s.images[ds_id].extend(names)
        self._s.calls.append(("image.upload_paths", ds_id, tuple(names)))
        infos = []
        for name in names:
            self._s.next_img += 1
            infos.append(SimpleNamespace(id=self._s.next_img, name=name, height=8, width=8))
        return infos


class FakeApi:
    def __init__(self):
        self.datasets = {}
        self.images = {}
        self.calls = []
        self.next_img = 0
        self.optimization_context = {}
        self.dataset = _FakeDatasetApi(self)
        self.image = _FakeImageApi(self)
        self.project = SimpleNamespace(
            get_meta=lambda pid, with_settings=False: {"classes": [], "tags": []},
            update_meta=lambda pid, meta: meta,
        )
        self.annotation = SimpleNamespace(
            upload_anns=lambda ids, anns, **kw: self.calls.append(
                ("annotation.upload_anns", tuple(ids), tuple(len(a.labels) for a in anns))
            )
        )

    def tree(self):
        """{"path/of/dataset": sorted image names}"""

        def path(ds):
            parts = [ds["name"]]
            while ds["parent_id"] is not None:
                ds = self.datasets[ds["parent_id"]]
                parts.insert(0, ds["name"])
            return "/".join(parts)

        return {path(d): sorted(self.images[i]) for i, d in self.datasets.items()}


# ----------------------------------------------------------------------------- inputs


def _img(path, ext="jpg"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.random.randint(0, 255, (8, 8, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path, format="JPEG" if ext == "jpg" else ext.upper())


def _nested_parity_input(root):
    """The layout of /agents-sandbox/import-parity/images/nested/ (PARITY.md)."""
    for name in ("IMG_1836.jpeg", "IMG_3861.jpeg", "IMG_8144.jpeg"):
        _img(os.path.join(root, "nested", "lemons", name))
    _img(os.path.join(root, "nested", "fruits", "apple_2.jpg"))
    _img(os.path.join(root, "nested", "fruits", "apples", "apple_1.jpg"))
    _img(os.path.join(root, "nested", "fruits", "apples", "pear_3.jpg"))
    _img(os.path.join(root, "nested", "fruits", "kiwis", "IMG_8144.jpeg"))
    _img(os.path.join(root, "nested", "fruits", "kiwis", "pear_1.jpg"))
    return os.path.join(root, "nested")


NESTED_EXPECTED = {
    "lemons": ["IMG_1836.jpeg", "IMG_3861.jpeg", "IMG_8144.jpeg"],
    "fruits": ["apple_2.jpg"],
    "fruits/apples": ["apple_1.jpg", "pear_3.jpg"],
    "fruits/kiwis": ["IMG_8144.jpeg", "pear_1.jpg"],
}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("SLY_APP_DATA_DIR", str(tmp_path / "app_data"))
    monkeypatch.setenv("TEAM_ID", "1")
    monkeypatch.setattr(converter_module.Api, "from_env", classmethod(lambda cls: object()))
    src = tmp_path / "src"
    src.mkdir()
    return src


TARGET = "dataset 2026-10-25 04-12-28"


def under(target, expected):
    """`expected` (paths relative to the input) as datasets nested inside the target dataset."""
    return {target: [], **{f"{target}/{path}": items for path, items in expected.items()}}


def _run(src, folders_as_datasets, target_name=TARGET, prefill=None):
    """ImportManager + upload into a fresh target dataset, as main-import does."""
    importer = ImportManager(
        str(src), ProjectType.IMAGES, folders_as_datasets=folders_as_datasets
    )
    api = FakeApi()
    target = api.dataset.add(target_name)
    if prefill:
        api.images[target.id].extend(prefill)
    importer._api = api
    importer.upload_dataset(target.id)
    return importer, api


# ----------------------------------------------------------------------------- grouping


def _items(root, rel_paths):
    return [ImageConverter.Item(os.path.join(root, p)) for p in rel_paths]


def _shape(tree):
    return {
        "items": sorted(os.path.basename(i.path) for i in tree[_FOLDER_ITEMS]),
        "datasets": {k: _shape(v) for k, v in tree[_FOLDER_DATASETS].items()},
    }


def test_grouping_drops_the_input_folder_and_single_folder_chains(tmp_path):
    root = str(tmp_path)
    tree = _group_items_by_folders(_items(root, ["in/a/b/x.jpg", "in/a/b/c/y.jpg"]), root)
    # "in" is the input folder, "a" only holds "b"; "b" holds images, so it stays
    assert _shape(tree) == {
        "items": [],
        "datasets": {"b": {"items": ["x.jpg"], "datasets": {"c": {"items": ["y.jpg"], "datasets": {}}}}},
    }


def test_grouping_keeps_root_images_at_the_root(tmp_path):
    root = str(tmp_path)
    tree = _group_items_by_folders(_items(root, ["in/x.jpg", "in/sub/y.jpg"]), root)
    assert _shape(tree) == {
        "items": ["x.jpg"],
        "datasets": {"sub": {"items": ["y.jpg"], "datasets": {}}},
    }


def test_grouping_flat_input_has_no_datasets(tmp_path):
    root = str(tmp_path)
    tree = _group_items_by_folders(_items(root, ["flat/a.jpg", "flat/b.png"]), root)
    assert _shape(tree) == {"items": ["a.jpg", "b.png"], "datasets": {}}


def test_grouping_several_inputs_become_datasets(tmp_path):
    root = str(tmp_path)
    tree = _group_items_by_folders(_items(root, ["A/x.jpg", "B/y.jpg"]), root)
    assert sorted(tree[_FOLDER_DATASETS]) == ["A", "B"]


# ----------------------------------------------------------------------------- upload


def test_nested_on_matches_import_images_tree_and_names(env):
    _nested_parity_input(env)
    _, api = _run(env, True)
    # same tree and names as Import Images, nested inside the target dataset (which keeps its name)
    assert api.tree() == under(TARGET, NESTED_EXPECTED)
    assert not [c for c in api.calls if c[0] == "dataset.update"]
    assert ("dataset.create", "lemons", 100) in api.calls


def test_nested_off_is_one_flat_dataset_with_renamed_duplicate(env):
    _nested_parity_input(env)
    _, api = _run(env, False)
    assert api.tree() == {
        "dataset 2026-10-25 04-12-28": sorted(
            [
                "IMG_1836.jpeg",
                "IMG_3861.jpeg",
                "IMG_8144.jpeg",
                "IMG_8144_01.jpeg",
                "apple_1.jpg",
                "apple_2.jpg",
                "pear_1.jpg",
                "pear_3.jpg",
            ]
        )
    }
    assert not [c for c in api.calls if c[0].startswith("dataset.")]


def test_default_keeps_todays_behaviour(env, monkeypatch):
    _nested_parity_input(env)
    assert image_converter_module.DEFAULT_FOLDERS_AS_DATASETS is False
    _, default_api = _run(env, None)
    _, off_api = _run(env, False)
    assert default_api.tree() == off_api.tree()
    monkeypatch.setattr(image_converter_module, "DEFAULT_FOLDERS_AS_DATASETS", True)
    _, flipped_api = _run(env, None)
    assert flipped_api.tree() == under(TARGET, NESTED_EXPECTED)


def test_non_empty_target_is_root_and_never_renamed(env):
    _nested_parity_input(env)
    _, api = _run(env, True, target_name="my data", prefill=["old.jpg"])
    tree = api.tree()
    assert tree["my data"] == ["old.jpg"]
    assert tree["my data/lemons"] == NESTED_EXPECTED["lemons"]
    assert tree["my data/fruits/kiwis"] == NESTED_EXPECTED["fruits/kiwis"]
    assert not [c for c in api.calls if c[0] == "dataset.update"]


def test_root_images_go_into_target_and_folders_nest_inside(env):
    # env is the selected input folder itself (main-import downloads it into one folder)
    _img(str(env / "root.jpg"))
    _img(str(env / "sub" / "root.jpg"))
    _, api = _run(env, True)
    assert api.tree() == {
        "dataset 2026-10-25 04-12-28": ["root.jpg"],
        "dataset 2026-10-25 04-12-28/sub": ["root.jpg"],
    }


def test_single_subfolder_of_the_input_becomes_the_dataset(env):
    # as Import Images: the selected folder is the root, its only subfolder holds images and becomes a
    # dataset — nested inside the target, which keeps its name
    for name in ("a.jpg", "b.jpg"):
        _img(str(env / "photos" / name))
    _, api = _run(env, True)
    assert api.tree() == under(TARGET, {"photos": ["a.jpg", "b.jpg"]})


def test_empty_chosen_dataset_is_never_renamed_and_nothing_lands_outside(env):
    # the user picked an existing, empty dataset in the wizard: everything must go inside it
    _nested_parity_input(env)
    importer = ImportManager(str(env), ProjectType.IMAGES, folders_as_datasets=True)
    api = FakeApi()
    api.dataset.add("fruits")  # a dataset of the user's at the project root, must stay untouched
    target = api.dataset.add("my chosen dataset")
    importer._api = api
    importer.upload_dataset(target.id)
    tree = api.tree()
    assert not [c for c in api.calls if c[0] == "dataset.update"]
    assert tree["fruits"] == []
    assert {k: v for k, v in tree.items() if k != "fruits"} == under("my chosen dataset", NESTED_EXPECTED)


def test_flat_input_identical_with_option_on_and_off(env):
    for name in ("a.jpg", "b.jpg"):
        _img(str(env / name))
    _img(str(env / "c.png"), ext="png")
    (env / "notes.txt").write_text("x")
    _, on = _run(env, True)
    _, off = _run(env, False)
    assert on.calls == off.calls
    assert on.tree() == {"dataset 2026-10-25 04-12-28": ["a.jpg", "b.jpg", "c.png"]}


# ------------------------------------------------- annotation formats are not affected


def _sly_project(root):
    p = os.path.join(root, "proj")
    os.makedirs(p)
    meta = {"classes": [{"title": "box", "shape": "rectangle", "color": "#FF0000"}], "tags": []}
    with open(os.path.join(p, "meta.json"), "w") as f:
        json.dump(meta, f)
    for ds in ("ds1", "ds2"):
        _img(os.path.join(p, ds, "img", "a.jpg"))
        os.makedirs(os.path.join(p, ds, "ann"))
        ann = {
            "size": {"height": 8, "width": 8},
            "tags": [],
            "objects": [
                {
                    "classTitle": "box",
                    "tags": [],
                    "points": {"exterior": [[1, 1], [4, 4]], "interior": []},
                }
            ],
        }
        with open(os.path.join(p, ds, "ann", "a.jpg.json"), "w") as f:
            json.dump(ann, f)


def _coco(root):
    d = os.path.join(root, "coco", "part1")
    _img(os.path.join(d, "images", "a.jpg"))
    _img(os.path.join(d, "images", "b.jpg"))
    os.makedirs(os.path.join(d, "annotations"))
    data = {
        "images": [
            {"id": 1, "file_name": "a.jpg", "height": 8, "width": 8},
            {"id": 2, "file_name": "b.jpg", "height": 8, "width": 8},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 3, 3], "area": 9,
             "iscrowd": 0, "segmentation": []}
        ],
        "categories": [{"id": 1, "name": "box"}],
    }
    with open(os.path.join(d, "annotations", "instances.json"), "w") as f:
        json.dump(data, f)


def _yolo(root):
    d = os.path.join(root, "yolo")
    _img(os.path.join(d, "images", "train", "a.jpg"))
    _img(os.path.join(d, "images", "val", "b.jpg"))
    os.makedirs(os.path.join(d, "labels", "train"))
    os.makedirs(os.path.join(d, "labels", "val"))
    with open(os.path.join(d, "labels", "train", "a.txt"), "w") as f:
        f.write("0 0.5 0.5 0.25 0.25\n")
    with open(os.path.join(d, "labels", "val", "b.txt"), "w") as f:
        f.write("0 0.5 0.5 0.25 0.25\n")
    with open(os.path.join(d, "data.yaml"), "w") as f:
        f.write("names: ['box']\nnc: 1\ntrain: images/train\nval: images/val\n")


def _images_with_meta(root):
    d = os.path.join(root, "withmeta")
    _img(os.path.join(d, "sub", "a.jpg"))
    os.makedirs(os.path.join(d, "meta"))
    with open(os.path.join(d, "meta", "a.jpg.json"), "w") as f:
        json.dump({"k": "v"}, f)


@pytest.mark.parametrize(
    "make, fmt",
    [
        (_sly_project, "supervisely"),
        (_coco, "coco"),
        (_yolo, "yolo"),
        (_images_with_meta, None),  # images + meta/ folder: plain images, kept flat
    ],
)
def test_other_inputs_upload_exactly_as_before(env, make, fmt):
    make(str(env))
    importer_on, on = _run(env, True)
    importer_off, off = _run(env, False)
    if fmt is not None:
        assert str(importer_on.converter) == fmt
    assert str(importer_on.converter) == str(importer_off.converter)
    assert on.calls == off.calls
    assert on.tree() == off.tree()


# ----------------------------------------------------- inputs selected in Team Files


class _FakeStorage:
    """Team Files served from a local folder: "/photos.zip" is ``<remote>/photos.zip``."""

    def __init__(self, remote):
        self._remote = remote

    def _local(self, path):
        return os.path.join(self._remote, path.strip("/"))

    def exists(self, team_id, path):
        return os.path.isfile(self._local(path))

    def dir_exists(self, team_id, path):
        return os.path.isdir(self._local(path))

    def get_info_by_path(self, team_id, path):
        return SimpleNamespace(sizeb=os.path.getsize(self._local(path)), id=None, path=path)

    def list(self, team_id, path, include_folders=True, **kwargs):
        found = []
        for root, _, names in os.walk(self._local(path)):
            for name in names:
                rel = os.path.relpath(os.path.join(root, name), self._remote)
                found.append(SimpleNamespace(id=None, path="/" + rel.replace(os.sep, "/")))
        return found

    def get_directory_size(self, team_id, path):
        return 0

    def download(self, team_id, path, save_path, progress_cb=None):
        shutil.copyfile(self._local(path), save_path)

    def download_directory(self, team_id, path, local_path, progress_cb=None):
        shutil.copytree(self._local(path), local_path)

    def is_on_agent(self, path):
        return False

    async def download_directory_async(self, team_id, path, local_path, progress_cb=None):
        shutil.copytree(self._local(path), local_path, dirs_exist_ok=True)


@pytest.fixture
def team_files(env, tmp_path, monkeypatch):
    remote = tmp_path / "team_files"
    remote.mkdir()
    storage = _FakeStorage(str(remote))
    monkeypatch.setattr(
        converter_module.Api, "from_env", classmethod(lambda cls: SimpleNamespace(storage=storage))
    )
    return remote


def _zip_images(path, names):
    staging = path.parent / (path.name + "_staging")
    for name in names:
        _img(str(staging / name))
    with zipfile.ZipFile(str(path), "w") as zf:
        for name in names:
            zf.write(str(staging / name), name)
    shutil.rmtree(str(staging))


def _run_inputs(inputs):
    importer = ImportManager(inputs, ProjectType.IMAGES, folders_as_datasets=True)
    api = FakeApi()
    target = api.dataset.add(TARGET)
    importer._api = api
    importer.upload_dataset(target.id)
    return api


def test_team_files_archive_images_go_into_target(team_files):
    _zip_images(team_files / "photos.zip", ["a.jpg", "b.jpg"])
    assert _run_inputs("/photos.zip").tree() == {TARGET: ["a.jpg", "b.jpg"]}


def test_team_files_archive_folders_nest_inside_target(team_files):
    _zip_images(team_files / "photos.zip", ["root.jpg", "cats/c.jpg"])
    assert _run_inputs("/photos.zip").tree() == {TARGET: ["root.jpg"], f"{TARGET}/cats": ["c.jpg"]}


def test_team_files_archive_same_as_local_archive(team_files, tmp_path, monkeypatch):
    _zip_images(team_files / "photos.zip", ["root.jpg", "cats/c.jpg"])
    local = tmp_path / "local"
    local.mkdir()
    shutil.copyfile(str(team_files / "photos.zip"), str(local / "photos.zip"))
    remote_tree = _run_inputs("/photos.zip").tree()
    # each import runs in a fresh app data dir
    monkeypatch.setenv("SLY_APP_DATA_DIR", str(tmp_path / "app_data_local"))
    assert remote_tree == _run_inputs(str(local / "photos.zip")).tree()


def test_team_files_file_and_folder_inputs(team_files):
    _img(str(team_files / "a.jpg"))
    _img(str(team_files / "photos" / "b.jpg"))
    _img(str(team_files / "photos" / "c.jpg"))
    tree = _run_inputs(["/a.jpg", "/photos/"]).tree()
    assert tree == {TARGET: ["a.jpg"], f"{TARGET}/photos": ["b.jpg", "c.jpg"]}


def test_team_files_inputs_of_the_same_name_stay_apart(team_files):
    _zip_images(team_files / "photos.zip", ["a.jpg"])
    _img(str(team_files / "photos" / "b.jpg"))
    tree = _run_inputs(["/photos.zip", "/photos/"]).tree()
    assert sorted(tree) == [TARGET, f"{TARGET}/photos", f"{TARGET}/photos_2"]
    assert sorted(tree[f"{TARGET}/photos"] + tree[f"{TARGET}/photos_2"]) == ["a.jpg", "b.jpg"]


def test_team_files_archive_inside_archive(team_files, tmp_path):
    inner = tmp_path / "inner.zip"
    _zip_images(inner, ["c.jpg"])
    staging = tmp_path / "outer"
    _img(str(staging / "root.jpg"))
    with zipfile.ZipFile(str(team_files / "photos.zip"), "w") as zf:
        zf.write(str(staging / "root.jpg"), "root.jpg")
        zf.write(str(inner), "inner.zip")
    tree = _run_inputs("/photos.zip").tree()
    assert tree == {TARGET: ["root.jpg"], f"{TARGET}/inner": ["c.jpg"]}


def test_grouping_item_outside_inputs_keeps_the_others_rooted(tmp_path):
    root = str(tmp_path)
    items = _items(root, ["Import data/photos/a.jpg", "Import data/photos/cats/b.jpg", "x/old.jpg"])
    tree = _group_items_by_folders(items, root, [os.path.join(root, "Import data", "photos")])
    assert _shape(tree) == {
        "items": ["a.jpg"],
        "datasets": {
            "cats": {"items": ["b.jpg"], "datasets": {}},
            "x": {"items": ["old.jpg"], "datasets": {}},
        },
    }


def test_team_files_selected_folder_keeps_its_own_name(team_files):
    (team_files / "x").mkdir()
    _zip_images(team_files / "x" / "photos.zip", ["a.jpg"])
    _img(str(team_files / "photos" / "b.jpg"))
    _img(str(team_files / "photos_2" / "c.jpg"))
    tree = _run_inputs(["/x/photos.zip", "/photos/", "/photos_2/"]).tree()
    assert tree[f"{TARGET}/photos_2"] == ["c.jpg"]
    assert sorted(tree) == [TARGET, f"{TARGET}/photos", f"{TARGET}/photos_2", f"{TARGET}/photos_3"]


# ------------------------------------------- inputs of the same name are kept apart


def _uploaded_count(api):
    return sum(len(names) for names in api.images.values())


def test_local_folders_of_the_same_name_stay_apart(env, tmp_path):
    _img(str(tmp_path / "a" / "photos" / "x.jpg"))
    _img(str(tmp_path / "b" / "photos" / "x.jpg"))
    _img(str(tmp_path / "b" / "photos" / "y.jpg"))
    api = _run_inputs([str(tmp_path / "a" / "photos"), str(tmp_path / "b" / "photos")])
    assert api.tree() == {
        TARGET: [],
        f"{TARGET}/photos": ["x.jpg"],
        f"{TARGET}/photos_2": ["x.jpg", "y.jpg"],
    }
    assert _uploaded_count(api) == 3


@pytest.mark.parametrize("third", ["folder", "archive"])
def test_input_named_like_a_moved_input_stays_apart(env, tmp_path, third):
    _img(str(tmp_path / "a" / "photos" / "x.jpg"))
    _img(str(tmp_path / "b" / "photos" / "y.jpg"))
    if third == "folder":
        _img(str(tmp_path / "c" / "input_2" / "photos" / "z.jpg"))
        third_input = str(tmp_path / "c" / "input_2")
    else:
        (tmp_path / "c").mkdir()
        _zip_images(tmp_path / "c" / "input_2.zip", ["photos/z.jpg"])
        third_input = str(tmp_path / "c" / "input_2.zip")
    api = _run_inputs([str(tmp_path / "a" / "photos"), str(tmp_path / "b" / "photos"), third_input])
    assert api.tree() == {
        TARGET: [],
        f"{TARGET}/photos": ["x.jpg"],
        f"{TARGET}/photos_2": ["y.jpg"],
        f"{TARGET}/input_2": [],
        f"{TARGET}/input_2/photos": ["z.jpg"],
    }


def test_local_archive_and_folder_of_the_same_name_stay_apart(env, tmp_path):
    (tmp_path / "x").mkdir()
    _zip_images(tmp_path / "x" / "photos.zip", ["a.jpg"])
    _img(str(tmp_path / "y" / "photos" / "a.jpg"))
    _img(str(tmp_path / "y" / "photos" / "b.jpg"))
    api = _run_inputs([str(tmp_path / "x" / "photos.zip"), str(tmp_path / "y" / "photos")])
    assert api.tree() == {
        TARGET: [],
        f"{TARGET}/photos": ["a.jpg"],
        f"{TARGET}/photos_2": ["a.jpg", "b.jpg"],
    }


def test_local_files_of_the_same_name_are_both_uploaded(env, tmp_path):
    _img(str(tmp_path / "a" / "x.jpg"))
    _img(str(tmp_path / "b" / "x.jpg"))
    api = _run_inputs([str(tmp_path / "a" / "x.jpg"), str(tmp_path / "b" / "x.jpg")])
    assert list(api.tree()) == [TARGET]
    assert _uploaded_count(api) == 2


def test_team_files_archives_keep_the_dots_in_their_names(team_files):
    _zip_images(team_files / "2024.01.05.zip", ["a.jpg"])
    _zip_images(team_files / "2024.02.10.zip", ["a.jpg", "b.jpg"])
    tree = _run_inputs(["/2024.01.05.zip", "/2024.02.10.zip"]).tree()
    assert tree == {
        TARGET: [],
        f"{TARGET}/2024.01.05": ["a.jpg"],
        f"{TARGET}/2024.02.10": ["a.jpg", "b.jpg"],
    }


def test_team_files_folders_of_the_same_name_stay_apart(team_files):
    _img(str(team_files / "a" / "photos" / "x.jpg"))
    _img(str(team_files / "b" / "photos" / "x.jpg"))
    _img(str(team_files / "b" / "photos" / "y.jpg"))
    api = _run_inputs(["/a/photos/", "/b/photos/"])
    assert api.tree() == {
        TARGET: [],
        f"{TARGET}/photos": ["x.jpg"],
        f"{TARGET}/photos_2": ["x.jpg", "y.jpg"],
    }
    assert _uploaded_count(api) == 3


def test_same_input_imported_twice_in_one_data_dir_gives_the_same_tree(env, tmp_path):
    _img(str(tmp_path / "a" / "photos" / "x.jpg"))
    first = _run_inputs([str(tmp_path / "a" / "photos")]).tree()
    assert _run_inputs([str(tmp_path / "a" / "photos")]).tree() == first


def test_team_files_files_of_the_same_name_are_both_uploaded(team_files):
    _img(str(team_files / "a" / "x.jpg"))
    _img(str(team_files / "b" / "x.jpg"))
    assert _uploaded_count(_run_inputs(["/a/x.jpg", "/b/x.jpg"])) == 2


def test_team_files_archives_of_the_same_name_are_both_unpacked(team_files):
    (team_files / "a").mkdir()
    (team_files / "b").mkdir()
    _zip_images(team_files / "a" / "photos.zip", ["p.jpg"])
    _zip_images(team_files / "b" / "photos.zip", ["q.jpg", "r.jpg"])
    assert _uploaded_count(_run_inputs(["/a/photos.zip", "/b/photos.zip"])) == 3


@pytest.mark.parametrize("order", [1, -1])
def test_team_files_file_does_not_land_in_a_folder_input_named_import_data(team_files, order):
    _img(str(team_files / "Import data" / "x.jpg"))
    _img(str(team_files / "Import data" / "y.jpg"))
    _img(str(team_files / "other" / "x.jpg"))
    assert _uploaded_count(_run_inputs(["/Import data/", "/other/x.jpg"][::order])) == 3


class _StringDownloadImportManager(ImportManager):
    """A subclass whose _download_input_data returns the local path, as ImportManager always
    did (main-import's point cloud streaming overrides it this way)."""

    def _download_input_data(self, remote_path, is_dir=False):
        return super()._download_input_data(remote_path, is_dir)


def test_download_input_data_still_returns_the_local_path(team_files):
    _img(str(team_files / "photos" / "a.jpg"))
    _img(str(team_files / "b.jpg"))
    importer = _StringDownloadImportManager(["/photos/", "/b.jpg"], ProjectType.IMAGES)
    local_dir = importer._download_input_data("/photos/", is_dir=True)
    assert isinstance(local_dir, str) and os.path.isfile(os.path.join(local_dir, "a.jpg"))
    assert isinstance(importer._download_input_data("/b.jpg"), str)


def test_subclass_returning_a_string_from_download_input_data(team_files):
    _img(str(team_files / "photos" / "a.jpg"))
    _img(str(team_files / "b.jpg"))

    class _Override(ImportManager):
        def _download_input_data(self, remote_path, is_dir=False):
            res = ImportManager._download_input_data(self, remote_path, is_dir)
            return res if isinstance(res, str) else res[0]

    importer = _Override(["/photos/", "/b.jpg"], ProjectType.IMAGES, folders_as_datasets=True)
    api = FakeApi()
    target = api.dataset.add(TARGET)
    importer._api = api
    importer.upload_dataset(target.id)
    assert _uploaded_count(api) == 2


@pytest.mark.parametrize(
    "inputs",
    [["/a/x.jpg", "/a/x.jpg"], ["/a/", "/a/"], ["/a/", "/a"]],
    ids=["file", "folder", "folder-without-slash"],
)
def test_team_files_input_given_twice_is_imported_once(team_files, inputs):
    _img(str(team_files / "a" / "x.jpg"))
    assert _uploaded_count(_run_inputs(inputs)) == 1


def test_skipped_archive_inside_a_folder_input_is_named_by_its_path(team_files, monkeypatch):
    _img(str(team_files / "a" / "x.jpg"))
    _img(str(team_files / "b" / "y.jpg"))
    (team_files / "a" / "photos.zip").write_bytes(b"PK\x03\x04garbage")
    (team_files / "b" / "photos.zip").write_bytes(b"PK\x03\x04garbage")
    warnings = []
    monkeypatch.setattr(converter_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    ImportManager(["/a/", "/b/"], ProjectType.IMAGES)

    skipped = [w for w in warnings if "corrupt" in w]
    assert len(skipped) == 1
    assert "'/a/photos.zip'" in skipped[0] and "'/b/photos.zip'" in skipped[0]


def test_local_folder_given_twice_is_imported_once(env, tmp_path):
    _img(str(tmp_path / "src" / "a.jpg"))
    api = FakeApi()
    target = api.dataset.add(TARGET)
    importer = ImportManager([str(tmp_path / "src"), str(tmp_path / "src")], ProjectType.IMAGES)
    importer._api = api
    importer.upload_dataset(target.id)
    assert _uploaded_count(api) == 1


def test_skipped_archives_of_the_same_name_are_told_apart(team_files, monkeypatch):
    for folder in ("a", "b", "c"):
        (team_files / folder).mkdir()
    _zip_images(team_files / "a" / "photos.zip", ["p.jpg"])
    (team_files / "b" / "photos.zip").write_bytes(b"PK\x03\x04garbage")
    (team_files / "c" / "photos.zip").write_bytes(b"PK\x03\x04garbage")
    warnings = []
    monkeypatch.setattr(converter_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    ImportManager(["/a/photos.zip", "/b/photos.zip", "/c/photos.zip"], ProjectType.IMAGES)

    skipped = [w for w in warnings if "corrupt" in w]
    assert len(skipped) == 1
    assert "'/b/photos.zip'" in skipped[0] and "'/c/photos.zip'" in skipped[0]


def test_skipped_archive_named_like_an_unpacked_one_is_told_apart(team_files, monkeypatch):
    (team_files / "a").mkdir()
    (team_files / "b").mkdir()
    _zip_images(team_files / "a" / "photos.zip", ["p.jpg"])
    (team_files / "b" / "photos.zip").write_bytes(b"PK\x03\x04garbage")
    warnings = []
    monkeypatch.setattr(converter_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    ImportManager(["/a/photos.zip", "/b/photos.zip"], ProjectType.IMAGES)

    skipped = [w for w in warnings if "corrupt" in w]
    assert len(skipped) == 1 and "'/b/photos.zip'" in skipped[0]


def test_skipped_archive_inside_an_archive_is_named_by_the_input(team_files, tmp_path, monkeypatch):
    staging = tmp_path / "outer"
    _img(str(staging / "root.jpg"))
    (staging / "photos.zip").write_bytes(b"PK\x03\x04garbage")
    with zipfile.ZipFile(str(team_files / "outer.zip"), "w") as zf:
        zf.write(str(staging / "root.jpg"), "root.jpg")
        zf.write(str(staging / "photos.zip"), "photos.zip")
    (team_files / "b").mkdir()
    (team_files / "b" / "photos.zip").write_bytes(b"PK\x03\x04garbage")
    warnings = []
    monkeypatch.setattr(converter_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    ImportManager(["/outer.zip", "/b/photos.zip"], ProjectType.IMAGES)

    skipped = [w for w in warnings if "corrupt" in w]
    assert len(skipped) == 1
    assert "'/outer.zip/photos.zip'" in skipped[0] and "'/b/photos.zip'" in skipped[0]


@pytest.mark.parametrize("second", ["{}/./src", "{}//src", "{}/src/"])
def test_local_folder_spelled_differently_is_imported_once(env, tmp_path, second):
    _img(str(tmp_path / "src" / "a.jpg"))
    api = FakeApi()
    target = api.dataset.add(TARGET)
    inputs = [str(tmp_path / "src"), second.format(tmp_path)]
    importer = ImportManager(inputs, ProjectType.IMAGES)
    importer._api = api
    importer.upload_dataset(target.id)
    assert _uploaded_count(api) == 1


# ------------------------------------------------------------- the Team Files root folder


def _bare_import_manager(team_files, modality, upload_as_links=False):
    """An ImportManager that has only run as far as choosing its inputs."""
    importer = ImportManager.__new__(ImportManager)
    importer._api = SimpleNamespace(storage=_FakeStorage(str(team_files)))
    importer._team_id = 1
    importer._modality = modality
    importer._upload_as_links = upload_as_links
    importer._remote_files_map = {}
    importer._team_files_id_map = {}
    importer._input_data = os.path.abspath(get_data_dir())
    return importer


def test_team_files_root_file_as_volume_link_is_downloaded_inside_the_data_folder(team_files):
    """A volume at the Team Files root, imported as a link: the scan of its folder (the root)
    once took the data folder itself, and finding a folder for the download then never ended."""
    (team_files / "scan.nrrd").write_bytes(b"not read here")
    importer = _bare_import_manager(team_files, ProjectType.VOLUMES, upload_as_links=True)
    data_dir = os.path.abspath(get_data_dir())

    result = {}
    worker = threading.Thread(
        target=lambda: result.update(path=importer._prepare_input_data("/scan.nrrd")), daemon=True
    )
    worker.start()
    worker.join(timeout=10)

    assert not worker.is_alive(), "staging the input did not finish"
    (saved,) = importer._input_roots
    assert os.path.isfile(saved) and saved.startswith(data_dir + os.sep)
    assert all(p.startswith(data_dir + os.sep) for p in importer._staged_paths)
    assert all(p.startswith(data_dir + os.sep) for p in importer._remote_files_map)


def test_team_files_root_folder_never_maps_onto_or_next_to_the_data_folder(team_files):
    _img(str(team_files / "a.jpg"))
    importer = _bare_import_manager(team_files, ProjectType.IMAGES)
    data_dir = os.path.abspath(get_data_dir())
    importer._download_input_data("/a.jpg")  # stages <data>/Import data/a.jpg

    root = importer._local_dir_of_remote("/")

    assert root.startswith(data_dir + os.sep)
    assert importer._local_dir_of_remote("") == root  # the same folder for the same remote one
    assert importer._files_dir().startswith(data_dir + os.sep)


def _run_inputs_within(inputs, timeout=30):
    result = {}
    worker = threading.Thread(target=lambda: result.update(api=_run_inputs(inputs)), daemon=True)
    worker.start()
    worker.join(timeout=timeout)
    assert not worker.is_alive(), "the import did not finish"
    return result["api"]


@pytest.mark.parametrize("order", [1, -1])
def test_root_folder_input_next_to_a_file_input_finishes(team_files, order):
    """A bare "/" is the local root before it is a Team Files folder, and copies nothing; it took
    the data folder itself, and a file input after it then never found a folder of its own."""
    _img(str(team_files / "a.jpg"))
    api = _run_inputs_within(["/a.jpg", "/"][::order])
    assert api.tree() == {TARGET: ["a.jpg"]}


def test_team_files_root_folder_with_another_input_is_imported(team_files, monkeypatch):
    _img(str(team_files / "a.jpg"))
    _img(str(team_files / "cats" / "c.jpg"))
    # as on a machine where "/" is not a local folder, so that it is read from Team Files
    local_dir_exists = converter_module.dir_exists
    monkeypatch.setattr(converter_module, "dir_exists", lambda p: p != "/" and local_dir_exists(p))
    tree = _run_inputs_within(["/a.jpg", "/"]).tree()
    assert tree == {
        TARGET: ["a.jpg"],
        f"{TARGET}/root": ["a.jpg"],
        f"{TARGET}/root/cats": ["c.jpg"],
    }


# --------------------------------------------- a selected folder that holds only an archive


def test_team_files_folder_holding_only_an_archive_is_rooted_at_its_contents(team_files):
    """As in Import Images: the archive's contents are the root, not a dataset named after it."""
    (team_files / "upload").mkdir()
    _zip_images(team_files / "upload" / "photos.zip", ["root.jpg", "cats/c.jpg"])
    assert _run_inputs("/upload/").tree() == {TARGET: ["root.jpg"], f"{TARGET}/cats": ["c.jpg"]}


def test_team_files_folder_holding_only_a_flat_archive_goes_into_target(team_files):
    (team_files / "upload").mkdir()
    _zip_images(team_files / "upload" / "photos.zip", ["a.jpg", "b.jpg"])
    assert _run_inputs("/upload/").tree() == {TARGET: ["a.jpg", "b.jpg"]}


def test_folder_holding_an_archive_and_more_keeps_the_archive_as_a_folder(team_files):
    (team_files / "upload").mkdir()
    _zip_images(team_files / "upload" / "photos.zip", ["a.jpg"])
    _img(str(team_files / "upload" / "b.jpg"))
    assert _run_inputs("/upload/").tree() == {TARGET: ["b.jpg"], f"{TARGET}/photos": ["a.jpg"]}


def test_folders_holding_only_an_archive_keep_their_names_among_several_inputs(team_files):
    """Rooted at the archive's contents, each selected folder is still the dataset named after it."""
    for folder in ("a", "b"):
        (team_files / folder).mkdir()
        _zip_images(team_files / folder / "photos.zip", ["root.jpg", "cats/c.jpg"])
    _img(str(team_files / "other" / "o.jpg"))
    tree = _run_inputs(["/a/", "/b/", "/other/"]).tree()
    assert tree == {
        TARGET: [],
        f"{TARGET}/a": ["root.jpg"],
        f"{TARGET}/a/cats": ["c.jpg"],
        f"{TARGET}/b": ["root.jpg"],
        f"{TARGET}/b/cats": ["c.jpg"],
        f"{TARGET}/other": ["o.jpg"],
    }


@pytest.mark.parametrize(
    "junk, expected",
    [
        ([".DS_Store", "__MACOSX/._photos.zip"], {TARGET: ["root.jpg"]}),
        (["Thumbs.db"], {TARGET: [], f"{TARGET}/photos": ["root.jpg"]}),
    ],
)
def test_junk_next_to_the_only_archive_is_what_the_import_removes(team_files, junk, expected):
    """Junk counts as remove_junk_from_dir sees it: .DS_Store and __MACOSX are removed after
    unpacking and do not count as files; Thumbs.db is kept, so the folder holds two files and
    stays the root. (Import Images counts every file, so it keeps the root for all of these.)"""
    (team_files / "upload").mkdir()
    _zip_images(team_files / "upload" / "photos.zip", ["root.jpg"])
    for name in junk:
        (team_files / "upload" / name).parent.mkdir(parents=True, exist_ok=True)
        (team_files / "upload" / name).write_bytes(b"junk")
    assert _run_inputs("/upload/").tree() == expected


# ------------------------------------------------ an archive named like the file next to it


@pytest.mark.parametrize("taken", [False, True])
def test_archive_named_like_the_file_next_to_it_is_unpacked(env, monkeypatch, taken):
    """photo.jpg.zip next to photo.jpg (macOS Compress) cannot be unpacked into "photo.jpg"."""
    _img(str(env / "photo.jpg"))
    _zip_images(env / "photo.jpg.zip", ["inner.jpg"])
    expected = {TARGET: ["photo.jpg"], f"{TARGET}/photo.jpg_2": ["inner.jpg"]}
    if taken:  # a folder that already has the next name is not merged into
        _img(str(env / "photo.jpg_2" / "inner.jpg"))
        expected[f"{TARGET}/photo.jpg_3"] = ["inner.jpg"]
    warnings = []
    monkeypatch.setattr(converter_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    _, api = _run(env, True)

    assert api.tree() == expected
    assert not [w for w in warnings if "could not be unpacked" in w]


# ----------------------------------------------------------------- images imported as links


def _run_links(team_files, monkeypatch, inputs):
    """Upload `inputs` as links; returns (dataset tree, {local path: remote path}, linked paths)."""
    api = FakeApi()
    api.storage = _FakeStorage(str(team_files))
    linked = []

    def upload_links(ds_id, names, links, *args, **kwargs):
        linked.extend(links)
        return api.image.upload_paths(ds_id, names, links)

    api.image.upload_links = upload_links
    monkeypatch.setattr(converter_module.Api, "from_env", classmethod(lambda cls: api))
    importer = ImportManager(
        inputs, ProjectType.IMAGES, upload_as_links=True, folders_as_datasets=True
    )
    target = api.dataset.add(TARGET)
    importer.upload_dataset(target.id)
    return api.tree(), importer._remote_files_map, sorted(linked)


@pytest.mark.parametrize(
    "inputs, files, expected",
    [
        (
            "/photos/",
            ["/photos/a.jpg", "/photos/sub/photos/b.jpg"],
            {TARGET: ["a.jpg"], f"{TARGET}/sub": [], f"{TARGET}/sub/photos": ["b.jpg"]},
        ),
        (["/x.jpg", "/b/"], ["/x.jpg", "/b/y.jpg"], {TARGET: ["x.jpg"], f"{TARGET}/b": ["y.jpg"]}),
        (
            ["/a/x.jpg", "/b/"],
            ["/a/x.jpg", "/b/y.jpg"],
            {TARGET: ["x.jpg"], f"{TARGET}/b": ["y.jpg"]},
        ),
    ],
    ids=["folder-name-repeated-inside", "file-at-the-root", "file-in-a-folder"],
)
def test_images_as_links_mirror_the_remote_tree(team_files, monkeypatch, inputs, files, expected):
    for path in files:
        _img(str(team_files) + path)

    tree, remote_files_map, linked = _run_links(team_files, monkeypatch, inputs)

    assert tree == expected
    assert linked == sorted(files)
    assert sorted(remote_files_map.values()) == sorted(files)
    for local, remote in remote_files_map.items():
        assert os.path.isfile(local)
        assert local.replace(os.sep, "/").endswith(remote)
