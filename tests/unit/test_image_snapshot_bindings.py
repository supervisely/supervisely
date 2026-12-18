# coding: utf-8
"""Label bindings in image snapshots: stored by the snapshot, set again by the restore.

On an image, labels bound together share one object id. A snapshot that does not store it,
or a restore that does not bind the new figures again, turns every group into loose labels.
"""

import io
import os
import pickle
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("pyarrow", reason="image snapshot v2 needs the 'versioning' extra")

import supervisely.project.project as project_module
from supervisely.annotation.obj_class import ObjClass
from supervisely.annotation.obj_class_collection import ObjClassCollection
from supervisely.annotation.tag_meta_collection import TagMetaCollection
from supervisely.api.dataset_api import DatasetInfo
from supervisely.api.entity_annotation.figure_api import FigureInfo
from supervisely.api.image_api import ImageInfo
from supervisely.api.project_api import ProjectInfo
from supervisely.geometry.alpha_mask import AlphaMask
from supervisely.geometry.polygon import Polygon
from supervisely.geometry.rectangle import Rectangle
from supervisely.project.project import Project
from supervisely.project.project_meta import ProjectMeta
from supervisely.project.versioning import image_snapshot_io
from supervisely.project.versioning.common import (
    IMAGE_SCHEMA_VERSION_V2,
    IMAGE_SCHEMA_VERSION_V2_1,
)
from supervisely.project.versioning.schema_fields import VersionSchemaField

PROJECT_ID = 777


def _make(cls, **values):
    return cls(**{field: values.get(field) for field in cls._fields})


def _meta():
    return ProjectMeta(
        obj_classes=ObjClassCollection(
            [
                ObjClass("car", Rectangle, color=[255, 0, 0], sly_id=11),
                ObjClass("plate", Polygon, color=[0, 255, 0], sly_id=12),
                ObjClass("blob", AlphaMask, color=[0, 0, 255], sly_id=13),
            ]
        ),
        tag_metas=TagMetaCollection([]),
    )


def _project_info():
    return _make(
        ProjectInfo,
        id=PROJECT_ID,
        name="vehicles",
        type="images",
        custom_data={},
        settings={},
        version={"id": 5, "version": 4},
    )


def _datasets():
    return [
        _make(DatasetInfo, id=1, name="train", parent_id=None, custom_data={}),
        _make(DatasetInfo, id=2, name="night", parent_id=1, custom_data={}),
    ]


def _images():
    return {
        1: [
            _make(ImageInfo, id=101, dataset_id=1, name="a.jpg", hash="hash-a", meta={}, tags=[]),
            _make(ImageInfo, id=102, dataset_id=1, name="b.jpg", hash="hash-b", meta={}, tags=[]),
        ],
        2: [
            _make(ImageInfo, id=201, dataset_id=2, name="c.jpg", hash="hash-c", meta={}, tags=[]),
        ],
    }


RECT = {"points": {"exterior": [[0, 0], [10, 10]], "interior": []}}
POLY = {"points": {"exterior": [[1, 1], [5, 1], [5, 5]], "interior": []}}


def _figure(fig_id, image_id, class_id, object_id, dataset_id=1):
    geometry_type = {11: Rectangle, 12: Polygon, 13: AlphaMask}[class_id].geometry_name()
    return _make(
        FigureInfo,
        id=fig_id,
        entity_id=image_id,
        object_id=object_id,
        dataset_id=dataset_id,
        class_id=class_id,
        geometry_type=geometry_type,
        geometry=None if class_id == 13 else (RECT if class_id == 11 else POLY),
        geometry_meta={},
        # Carried through the restore unchanged, so the fake API can tell which source
        # figure each new one was made from.
        meta={"src": fig_id},
        tags=[],
    )


def _figures():
    return {
        101: [
            _figure(9001, 101, 11, 500),  # car + plate
            _figure(9002, 101, 12, 500),
            _figure(9003, 101, 13, 501),  # an alpha mask bound to a rectangle: the two
            _figure(9004, 101, 11, 501),  # are created in separate calls
            _figure(9005, 101, 11, None),  # not bound
            _figure(9006, 101, 11, 502),  # the only figure left of its group
        ],
        102: [
            _figure(9007, 102, 11, 600),
            _figure(9008, 102, 12, 600),
        ],
        201: [
            _figure(9009, 201, 11, 700, dataset_id=2),
            _figure(9010, 201, 12, 700, dataset_id=2),
        ],
    }


# Source figure ids that have to end up bound together after a restore.
EXPECTED_GROUPS = {
    frozenset({9001, 9002}),
    frozenset({9003, 9004}),
    frozenset({9007, 9008}),
    frozenset({9009, 9010}),
}
ALPHA_GEOMETRY = {"bitmap": {"origin": [0, 0], "data": "payload"}}


class _SnapshotApi:
    """Just enough of the API for Project.build_snapshot."""

    def __init__(self):
        figures = _figures()
        images = _images()

        def download(dataset_id, image_ids, integer_coords=False):
            return {i: figures[i] for i in image_ids if i in figures}

        def get_list_generator(dataset_id, batch_size=None, force_metadata_for_links=False):
            yield images.get(dataset_id, [])

        self.project = SimpleNamespace(
            get_info_by_id=lambda project_id: _project_info(),
            get_meta=lambda project_id, with_settings=False: _meta().to_json(),
        )
        self.dataset = SimpleNamespace(
            get_list=lambda *a, **k: _datasets(),
            tree=lambda project_id: iter([([], _datasets()[0]), (["train"], _datasets()[1])]),
        )
        self.image = SimpleNamespace(
            get_list=lambda dataset_id: images.get(dataset_id, []),
            get_list_generator=get_list_generator,
            figure=SimpleNamespace(
                download=download,
                download_geometries_batch=lambda ids: [ALPHA_GEOMETRY for _ in ids],
            ),
        )
        self.annotation = SimpleNamespace(_figure_tags_batch=lambda dataset_id, image_ids: {})


def _parquet_snapshot(schema_version=IMAGE_SCHEMA_VERSION_V2_1):
    return Project.build_snapshot(
        _SnapshotApi(),
        project_id=PROJECT_ID,
        batch_size=10,
        log_progress=False,
        schema_version=schema_version,
    )


def _pickle_snapshot():
    """A legacy v1.0.0 backup, written the way the SDK writes one."""
    return Project.download_bin(
        _SnapshotApi(),
        PROJECT_ID,
        return_bytesio=True,
        log_progress=False,
        schema_version="v1.0.0",
    )


def _object_ids(payload):
    return {f.id: f.object_id for figures in payload[4].values() for f in figures}


EXPECTED_OBJECT_IDS = {
    f.id: f.object_id for figures in _figures().values() for f in figures
}


@pytest.mark.parametrize("schema_version", [IMAGE_SCHEMA_VERSION_V2, IMAGE_SCHEMA_VERSION_V2_1])
def test_a_snapshot_keeps_each_figures_binding(schema_version):
    payload = Project._read_snapshot(_parquet_snapshot(schema_version))

    assert _object_ids(payload) == EXPECTED_OBJECT_IDS


def test_a_snapshot_written_before_the_binding_column_reads_as_unbound(tmp_path):
    """v2.1.0 snapshots already stored lack the column: every figure reads as not bound."""
    pyarrow, parquet = image_snapshot_io.import_pyarrow()
    payload_dir = str(tmp_path / "payload")
    os.makedirs(payload_dir)
    from supervisely.project.versioning.container import unpack_snapshot

    unpack_snapshot(_parquet_snapshot().getvalue(), payload_dir)
    path = image_snapshot_io.table_path(payload_dir, image_snapshot_io.FIGURES_TABLE)
    table = parquet.read_table(path)
    assert VersionSchemaField.SRC_OBJECT_ID in table.column_names
    parquet.write_table(table.drop([VersionSchemaField.SRC_OBJECT_ID]), path)

    payload = image_snapshot_io.read_payload(payload_dir)

    assert set(_object_ids(payload)) == set(EXPECTED_OBJECT_IDS)
    assert set(_object_ids(payload).values()) == {None}


def test_a_repacked_pickle_keeps_the_bindings():
    payload = Project._read_snapshot(Project.repack_snapshot(_pickle_snapshot()))

    assert _object_ids(payload) == EXPECTED_OBJECT_IDS


class _RestoreApi:
    """Just enough of the API for Project.upload_bin, recording what it was asked to do."""

    def __init__(self, bind_error=None, fail_bind_of=None):
        self.bind_retries = []
        self.binds = []  # each: list of new figure ids
        self.src_by_new_id = {}
        self.image_by_new_id = {}
        self._next_id = 50000
        self._bind_error = bind_error
        self._fail_bind_of = fail_bind_of or set()

        def new_id():
            self._next_id += 1
            return self._next_id

        def upload_hashes(dataset_id, names, hashes, metas, batch_size=None, progress_cb=None):
            return [SimpleNamespace(id=new_id(), dataset_id=dataset_id) for _ in names]

        def create_bulk(figures_json, dataset_id=None, entity_id=None, batch_size=200):
            ids = []
            for figure in figures_json:
                fig_id = new_id()
                self.src_by_new_id[fig_id] = figure["meta"]["src"]
                self.image_by_new_id[fig_id] = figure["entityId"]
                ids.append(fig_id)
            return ids

        self.project = SimpleNamespace(
            create=lambda *a, **k: SimpleNamespace(id=888, custom_data={}),
            update_custom_data=lambda *a, **k: None,
            update_meta=lambda project_id, meta: meta,
            update_settings=lambda *a, **k: None,
        )
        self.dataset = SimpleNamespace(
            create=lambda project_id, name, **k: SimpleNamespace(id=new_id(), name=name)
        )
        self.image = SimpleNamespace(
            upload_hashes=upload_hashes,
            figure=SimpleNamespace(
                create_bulk=create_bulk,
                upload_geometries_batch=lambda ids, geometries: None,
            ),
            tag=SimpleNamespace(
                add_to_entities_json=lambda *a, **k: None,
                add_to_objects=lambda *a, **k: None,
            ),
        )

    def post(self, method, data, retries=None):
        assert method == "figures.bind"
        ids = data["ids"]
        self.binds.append(ids)
        self.bind_retries.append(retries)
        if self._bind_error is not None:
            raise self._bind_error
        if {self.src_by_new_id[i] for i in ids} & self._fail_bind_of:
            raise RuntimeError("bind failed")
        return SimpleNamespace(json=lambda: {"id": 1})

    def bound_groups(self):
        return {frozenset(self.src_by_new_id[i] for i in ids) for ids in self.binds}


@pytest.mark.parametrize("snapshot", [_parquet_snapshot, _pickle_snapshot], ids=["v2.1.0", "pickle"])
def test_a_restore_binds_the_figures_again(snapshot):
    api = _RestoreApi()

    Project.upload_bin(api, snapshot(), workspace_id=1, log_progress=False)

    assert api.bound_groups() == EXPECTED_GROUPS
    # A bind does not get the default ten retries: a server that keeps failing would hold
    # the restore for minutes per group.
    assert set(api.bind_retries) == {project_module._RESTORE_BIND_QUICK_RETRIES}
    for ids in api.binds:
        # The endpoint refuses figures on different images.
        assert len({api.image_by_new_id[i] for i in ids}) == 1


def test_a_snapshot_without_bindings_restores_without_binding_anything(monkeypatch):
    monkeypatch.setattr(
        image_snapshot_io, "build_figure_info", _drop_object_id(image_snapshot_io.build_figure_info)
    )
    api = _RestoreApi()

    Project.upload_bin(api, _parquet_snapshot(), workspace_id=1, log_progress=False)

    assert api.binds == []
    assert len(api.src_by_new_id) == len(EXPECTED_OBJECT_IDS)


def _drop_object_id(build):
    def wrapper(row, *args, **kwargs):
        return build(row, *args, **kwargs)._replace(object_id=None)

    return wrapper


def test_a_server_without_the_bind_endpoint_is_asked_once_per_restore(monkeypatch):
    """Not once per dataset: the fixture has two, and only one call is sent."""
    import requests

    response = requests.Response()
    response.status_code = 404
    api = _RestoreApi(bind_error=requests.exceptions.HTTPError(response=response))
    warnings = []
    monkeypatch.setattr(project_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    info = Project.upload_bin(api, _parquet_snapshot(), workspace_id=1, log_progress=False)

    assert info.id == 888
    assert len(api.binds) == 1
    assert len(api.src_by_new_id) == len(EXPECTED_OBJECT_IDS)
    assert any("figures.bind" in w for w in warnings)


def test_a_binding_that_fails_partway_leaves_the_rest_bound(monkeypatch):
    api = _RestoreApi(fail_bind_of={9003})
    warnings = []
    monkeypatch.setattr(project_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    info = Project.upload_bin(api, _parquet_snapshot(), workspace_id=1, log_progress=False)

    assert info.id == 888
    # Every group was still tried, and the restore finished.
    assert api.bound_groups() == EXPECTED_GROUPS
    assert any("Label bindings not restored: 1 of 4" in w for w in warnings)


@pytest.mark.parametrize("failing", [0, 1, 2])
def test_a_failed_binding_is_counted_whether_it_is_the_first_call_or_not(failing):
    """The first group is sent alone, the rest in a pool: a failure counts the same in both."""
    calls = []

    def post(method, data, retries=None):
        calls.append(data["ids"])
        if data["ids"][0] == failing * 10:
            raise RuntimeError("bind failed")

    groups = [[0, 1], [10, 11], [20, 21]]

    failed = project_module._bind_restored_figures(SimpleNamespace(post=post), groups)

    assert failed == 1
    # The failed one is tried once more, with the usual retries.
    assert sorted(calls) == sorted(groups + [groups[failing]])


def test_nothing_to_bind_makes_no_call():
    api = SimpleNamespace(post=lambda *a, **k: pytest.fail("no call expected"))

    assert project_module._bind_restored_figures(api, []) == 0


def _counting_post(fails):
    """A figures.bind whose n-th call (from 0) fails when ``fails(n, ids)`` says so."""
    lock = threading.Lock()
    calls = []

    def post(method, data, retries=None):
        with lock:
            n = len(calls)
            calls.append((data["ids"], retries))
        if fails(n, data["ids"]):
            raise RuntimeError("500 Server Error")

    return SimpleNamespace(post=post), calls


def test_bindings_stop_being_sent_once_the_server_refuses_them_all():
    """Concurrent workers: one full chunk fails, one probe with the usual retries fails, stop."""
    api, calls = _counting_post(lambda n, ids: True)
    groups = [[i, i + 1] for i in range(0, 400, 2)]

    not_bound = project_module._bind_restored_figures(api, groups)

    assert not_bound == len(groups)
    # The first call, one chunk, one probe.
    assert len(calls) == 1 + project_module._RESTORE_BIND_CHUNK + 1
    assert calls[-1][1] is None


def test_a_short_outage_loses_no_binding():
    """What fails on the quick retries is tried again with the usual ones once it is over."""
    api, calls = _counting_post(lambda n, ids: n < 30)
    groups = [[i, i + 1] for i in range(0, 400, 2)]

    not_bound = project_module._bind_restored_figures(api, groups)

    assert not_bound == 0
    assert len(calls) == len(groups) + 30
    assert sum(1 for _, retries in calls if retries is None) == 30


def test_an_outage_that_outlasts_a_chunk_does_not_stop_a_server_that_recovers():
    """A chunk fails whole, the probe gets through, and every binding is set in the end."""
    chunk = project_module._RESTORE_BIND_CHUNK
    api, calls = _counting_post(lambda n, ids: n <= chunk)
    groups = [[i, i + 1] for i in range(0, 400, 2)]

    not_bound = project_module._bind_restored_figures(api, groups)

    assert not_bound == 0
    assert len({tuple(ids) for ids, _ in calls}) == len(groups)


def test_bindings_that_always_fail_are_tried_twice_and_counted():
    api, calls = _counting_post(lambda n, ids: ids[0] % 4 == 0)
    groups = [[i, i + 1] for i in range(0, 200, 2)]

    not_bound = project_module._bind_restored_figures(api, groups)

    assert not_bound == len(groups) // 2
    assert len(calls) == len(groups) + len(groups) // 2
