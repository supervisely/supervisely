# coding: utf-8
"""Label bindings in image snapshots: stored by the snapshot, set again by the restore.

On an image, labels bound together share one object id. A snapshot that does not store it,
or a restore that does not bind the new figures again, turns every group into loose labels.
"""

import os
import threading
from types import SimpleNamespace

import pytest
import requests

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


def _http_error(status):
    """What Api.post raises for a status it does not retry."""
    response = requests.Response()
    response.status_code = status
    return requests.exceptions.HTTPError(f"{status} Client Error", response=response)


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
    _, parquet = image_snapshot_io.import_pyarrow()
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
            raise _http_error(400)
        return SimpleNamespace(json=lambda: {"id": 1})

    def bound_groups(self):
        return {frozenset(self.src_by_new_id[i] for i in ids) for ids in self.binds}


@pytest.mark.parametrize("snapshot", [_parquet_snapshot, _pickle_snapshot], ids=["v2.1.0", "pickle"])
def test_a_restore_binds_the_figures_again(snapshot):
    api = _RestoreApi()

    Project.upload_bin(api, snapshot(), workspace_id=1, log_progress=False)

    assert api.bound_groups() == EXPECTED_GROUPS
    # The API's usual retries, like every other call of the restore.
    assert set(api.bind_retries) == {None}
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
    api = _RestoreApi(bind_error=_http_error(404))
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
    """The first group is sent alone, the rest in a pool: a rejection counts the same in both."""
    calls = []

    def post(method, data, retries=None):
        calls.append(data["ids"])
        if data["ids"][0] == failing * 10:
            raise _http_error(400)

    groups = [[0, 1], [10, 11], [20, 21]]

    failed = project_module._bind_restored_figures(SimpleNamespace(post=post), groups)

    assert failed == 1
    # A rejected group is about that group: the others are all still sent.
    assert sorted(calls) == groups


def test_nothing_to_bind_makes_no_call():
    api = SimpleNamespace(post=lambda *a, **k: pytest.fail("no call expected"))

    assert project_module._bind_restored_figures(api, []) == 0


def _counting_post(error_for, server_up=True):
    """A figures.bind whose n-th call (from 0) raises ``error_for(n, ids)`` unless it is None.

    The check of the server before the rest are dropped answers when ``server_up``, and runs
    out of retries otherwise; ``api.probes`` records the retries each check was sent with,
    ``api.retries_of`` those of each figures.bind call.
    """
    lock = threading.Lock()
    calls = []
    retries_of = []  # the retries each figures.bind call was sent with, in call order
    probes = []

    def post(method, data, retries=None):
        if method == "instance.version":
            with lock:
                probes.append(retries)
            if not server_up:
                raise requests.exceptions.RetryError("Retry limit exceeded")
            return SimpleNamespace(json=lambda: {"version": "6.20.16"})
        assert method == "figures.bind"
        with lock:
            n = len(calls)
            calls.append(data["ids"])
            retries_of.append(retries)
        error = error_for(n, data["ids"])
        if error is not None:
            raise error

    return SimpleNamespace(post=post, probes=probes, retries_of=retries_of), calls


GROUPS = [[i, i + 1] for i in range(0, 400, 2)]


def test_a_server_that_stopped_answering_is_not_asked_for_the_rest():
    """Api.post raises RetryError once its retries are spent: the remaining groups are not sent."""
    api, calls = _counting_post(
        lambda n, ids: None if n < 5 else requests.exceptions.RetryError("Retry limit exceeded"),
        server_up=False,
    )

    not_bound = project_module._bind_restored_figures(api, GROUPS)

    # The ones already in flight when the first one ran out of retries, and no more.
    assert len(calls) <= 5 + project_module._RESTORE_BIND_WORKERS
    assert not_bound == len(GROUPS) - 5


def test_a_dead_server_is_asked_for_little_more_than_one_round():
    """The first group alone, then at most one call per worker before the rest are dropped."""
    api, calls = _counting_post(
        lambda n, ids: requests.exceptions.RetryError("Retry limit exceeded"), server_up=False
    )

    assert project_module._bind_restored_figures(api, GROUPS) == len(GROUPS)
    assert len(calls) <= 1 + project_module._RESTORE_BIND_WORKERS
    # Checked with a few attempts, not the full retries the bindings already waited out.
    assert api.probes and set(api.probes) == {project_module._RESTORE_BIND_PROBE_RETRIES}


def test_a_first_group_the_server_keeps_failing_does_not_stop_the_others():
    api, calls = _counting_post(
        lambda n, ids: requests.exceptions.RetryError("Retry limit exceeded") if n == 0 else None
    )

    assert project_module._bind_restored_figures(api, GROUPS) == 1
    assert len(calls) == len(GROUPS)


def test_rejected_groups_do_not_stop_the_others():
    """A long run of 400s is about those groups, not the server."""
    api, calls = _counting_post(lambda n, ids: _http_error(400) if n < 150 else None)

    not_bound = project_module._bind_restored_figures(api, GROUPS)

    assert len(calls) == len(GROUPS)
    assert not_bound == 150


def test_the_warning_says_how_many_were_not_sent(monkeypatch):
    warnings = []
    monkeypatch.setattr(project_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    api, calls = _counting_post(
        lambda n, ids: requests.exceptions.RetryError("Retry limit exceeded"), server_up=False
    )

    project_module._bind_restored_figures(api, GROUPS)
    calls_made = len(calls)

    assert any(
        f"Label bindings not restored: {len(GROUPS)} of {len(GROUPS)}" in w
        and f"Not sent, because no call was getting through: {len(GROUPS) - calls_made}" in w
        and "Retry limit exceeded" in w
        for w in warnings
    )


def test_one_group_the_server_keeps_failing_does_not_stop_the_others():
    """A group that fails on every retry while other calls succeed is that group's problem."""
    import time

    def error_for(n, ids):
        if ids == GROUPS[5]:
            # Retrying takes a while, and the other workers bind meanwhile.
            time.sleep(0.3)
            return requests.exceptions.RetryError("Retry limit exceeded")
        return None

    api, calls = _counting_post(error_for)

    not_bound = project_module._bind_restored_figures(api, GROUPS)

    assert not_bound == 1
    assert len(calls) == len(GROUPS)


def test_a_404_after_bindings_went_through_is_about_that_group(monkeypatch):
    warnings = []
    monkeypatch.setattr(project_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    api, calls = _counting_post(lambda n, ids: _http_error(404) if n == 50 else None)

    not_bound = project_module._bind_restored_figures(api, GROUPS)

    assert not_bound == 1
    assert len(calls) == len(GROUPS)
    assert not any("no figures.bind endpoint" in w for w in warnings)


def test_a_5xx_the_api_does_not_retry_stops_a_server_answering_nothing():
    api, calls = _counting_post(lambda n, ids: _http_error(501), server_up=False)

    assert project_module._bind_restored_figures(api, GROUPS) == len(GROUPS)
    assert len(calls) <= 1 + project_module._RESTORE_BIND_WORKERS


def test_one_worker_and_one_bad_group_loses_only_that_group(monkeypatch):
    """No other call is in flight to prove the server works: the next call has to."""
    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 1)
    api, calls = _counting_post(
        lambda n, ids: requests.exceptions.RetryError("Retry limit exceeded") if n == 3 else None
    )

    assert project_module._bind_restored_figures(api, GROUPS) == 1
    assert len(calls) == len(GROUPS)


def test_as_many_bad_groups_as_workers_at_once_lose_only_themselves():
    """Every worker busy with a failing group, so nothing else gets through meanwhile.

    The bad groups fail in order while the good ones wait for the last of them, so the
    last call in flight at the first failure fails with nothing bound since: it started
    before that failure, so it does not confirm an outage. The check of the server fails
    too here, so only that rule keeps the rest.
    """
    import time

    workers = project_module._RESTORE_BIND_WORKERS
    bad = [tuple(g) for g in GROUPS[1 : 1 + workers]]
    all_bad_failed = threading.Event()
    failures = []
    lock = threading.Lock()

    def error_for(n, ids):
        if tuple(ids) in bad:
            # Running out of retries takes minutes: all of them are in flight together.
            time.sleep(0.3 + 0.03 * bad.index(tuple(ids)))
            with lock:
                failures.append(ids)
                if len(failures) == len(bad):
                    all_bad_failed.set()
            return requests.exceptions.RetryError("Retry limit exceeded")
        if n > 0 and not all_bad_failed.is_set():
            all_bad_failed.wait(10)
            # Until the last failure is counted, not only raised.
            time.sleep(0.1)
        return None

    api, calls = _counting_post(error_for, server_up=False)

    assert project_module._bind_restored_figures(api, GROUPS) == len(bad)
    assert len(calls) == len(GROUPS)
    assert api.probes == []


def test_a_warning_never_reports_zero_not_sent(monkeypatch):
    warnings = []
    monkeypatch.setattr(project_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    api, _ = _counting_post(
        lambda n, ids: requests.exceptions.RetryError("Retry limit exceeded"), server_up=False
    )

    project_module._bind_restored_figures(api, GROUPS[:2])

    assert not any("Not sent" in w and ": 0 " in w for w in warnings)


def test_a_rejected_group_between_two_failing_ones_shows_the_server_is_up(monkeypatch):
    """The check of the server fails here, so only the rejection keeps the rest."""
    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 1)

    def error_for(n, ids):
        if n in (3, 5):
            return requests.exceptions.RetryError("Retry limit exceeded")
        if n == 4:
            return _http_error(400)
        return None

    api, calls = _counting_post(error_for, server_up=False)

    assert project_module._bind_restored_figures(api, GROUPS) == 3
    assert len(calls) == len(GROUPS)


def test_a_run_of_groups_the_server_keeps_failing_does_not_drop_the_rest():
    """Groups go image by image: one image's groups can fail several calls in a row.

    Twice as many as there are workers fill every worker twice with nothing bound in
    between, which looks like an outage; the server still answers, so only they are lost.
    """
    import time

    workers = project_module._RESTORE_BIND_WORKERS
    groups = [[i, i + 1] for i in range(0, 800, 2)]
    bad = [tuple(g) for g in groups[100 : 100 + 2 * workers]]
    lock = threading.Lock()
    failures = []
    all_bad_failed = threading.Event()

    def error_for(n, ids):
        if tuple(ids) in bad:
            time.sleep(0.3)
            with lock:
                failures.append(ids)
                if len(failures) == len(bad):
                    all_bad_failed.set()
            return requests.exceptions.RetryError("Retry limit exceeded")
        if groups.index(list(ids)) > 100 and not all_bad_failed.is_set():
            # Nothing binds while the run is failing, however the threads are scheduled.
            all_bad_failed.wait(10)
            time.sleep(0.1)
        return None

    api, calls = _counting_post(error_for)

    assert project_module._bind_restored_figures(api, groups) == len(bad)
    assert len(calls) == len(groups)
    assert api.probes and set(api.probes) == {project_module._RESTORE_BIND_PROBE_RETRIES}


def test_a_run_of_failing_groups_stops_when_the_server_does_not_answer_either():
    """The same run, and the check of the server fails too: the rest are dropped."""
    api, calls = _counting_post(
        lambda n, ids: requests.exceptions.RetryError("Retry limit exceeded") if n >= 100 else None,
        server_up=False,
    )

    not_bound = project_module._bind_restored_figures(api, GROUPS)

    assert not_bound == len(GROUPS) - 100
    assert len(calls) <= 100 + 2 * project_module._RESTORE_BIND_WORKERS
    assert len(api.probes) == 1


def test_a_failure_after_bindings_went_through_meanwhile_does_not_confirm_an_outage(monkeypatch):
    """Two workers. A slow failing group A, while group B binds; then group C, started
    after A failed, fails with nothing bound since.

    A's failure is not the server's, because B got through while A was in flight, so C's
    is the first suspicion and not a confirmation. The check of the server fails here, so
    only that rule keeps the rest.
    """
    import time

    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 2)
    groups = [[i, i + 1] for i in range(0, 48, 2)]
    # groups[0] goes alone first; then one worker takes A, then C; the other B, then D.
    group_a, group_b, group_d, group_c = groups[1], groups[2], groups[3], groups[4]
    d_started = threading.Event()
    c_failed = threading.Event()

    def error_for(n, ids):
        if ids == group_a:
            # D is taken only once B's binding is counted.
            d_started.wait(10)
            return requests.exceptions.RetryError("Retry limit exceeded")
        if ids == group_d:
            # Nothing binds between A's failure and C's.
            d_started.set()
            c_failed.wait(10)
            # Until C's failure is counted, not only raised.
            time.sleep(0.1)
            return None
        if ids == group_c:
            c_failed.set()
            return requests.exceptions.RetryError("Retry limit exceeded")
        return None

    api, calls = _counting_post(error_for, server_up=False)

    assert project_module._bind_restored_figures(api, groups) == 2
    assert len(calls) == len(groups)
    assert api.probes == []


def test_a_binding_between_two_failures_clears_the_suspicion(monkeypatch):
    """Failures far apart with bindings in between are not an outage, even with one worker.

    The check of the server fails here, so only clearing the suspicion keeps the rest.
    """
    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 1)
    api, calls = _counting_post(
        lambda n, ids: requests.exceptions.RetryError("Retry limit exceeded")
        if n in (3, 50)
        else None,
        server_up=False,
    )

    assert project_module._bind_restored_figures(api, GROUPS) == 2
    assert len(calls) == len(GROUPS)
    assert api.probes == []


def test_a_server_without_the_bind_endpoint_is_asked_once_even_when_it_answers_slowly():
    """The first group is sent alone, not raced by the others: one call, whatever the timing."""
    import time

    def error_for(n, ids):
        time.sleep(0.05)
        return _http_error(404)

    api, calls = _counting_post(error_for)

    assert project_module._bind_restored_figures(api, GROUPS) == len(GROUPS)
    assert len(calls) == 1
    assert api.probes == []


@pytest.mark.parametrize(
    "error, up",
    [
        (None, True),
        (_http_error(401), True),
        (_http_error(400), True),
        (_http_error(502), False),
        (requests.exceptions.RetryError("Retry limit exceeded"), False),
        (requests.exceptions.ConnectionError("Connection refused"), False),
    ],
    ids=["200", "401", "400", "502", "retries-ran-out", "no-connection"],
)
def test_the_check_of_the_server_counts_any_answer_below_500_as_up(error, up):
    sent = []

    def post(method, data, retries=None):
        sent.append((method, retries))
        if error is not None:
            raise error

    assert project_module._server_answers(SimpleNamespace(post=post)) is up
    assert sent == [("instance.version", project_module._RESTORE_BIND_PROBE_RETRIES)]


def test_bindings_the_server_keeps_failing_while_it_answers_are_sent_with_few_attempts(
    monkeypatch,
):
    """Each would otherwise wait out the full retries: hours for a project of thousands.

    The ones that fail that way are sent again with the usual retries once bindings go
    through: the trouble was passing, and they are not lost to it.
    """
    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 1)
    few = project_module._RESTORE_BIND_PROBE_RETRIES
    api, calls = _counting_post(
        lambda n, ids: requests.exceptions.RetryError("Retry limit exceeded") if n < 10 else None
    )

    # Only the two that failed on the usual retries.
    assert project_module._bind_restored_figures(api, GROUPS) == 2
    # The first two with the usual retries, then few until one binds, then the usual again.
    assert api.retries_of[:2] == [None, None]
    assert api.retries_of[2:11] == [few] * 9
    assert set(api.retries_of[11:]) == {None}
    # Every group once, then the eight that failed on few attempts once more.
    assert calls[: len(GROUPS)] == GROUPS
    assert calls[len(GROUPS) :] == GROUPS[2:10]


def test_a_binding_that_never_recovers_is_not_sent_twice(monkeypatch):
    """No binding goes through after them: a second pass would only cost the time saved."""
    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 1)
    api, calls = _counting_post(
        lambda n, ids: requests.exceptions.RetryError("Retry limit exceeded") if n >= 5 else None
    )

    assert project_module._bind_restored_figures(api, GROUPS) == len(GROUPS) - 5
    assert len(calls) == len(GROUPS)
    assert api.retries_of[7:] == [project_module._RESTORE_BIND_PROBE_RETRIES] * (len(GROUPS) - 7)


def test_a_group_rejected_on_few_attempts_is_not_sent_again(monkeypatch):
    """A 4xx is the server's answer about that group, however many attempts it had."""
    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 1)

    def error_for(n, ids):
        if n < 2:
            return requests.exceptions.RetryError("Retry limit exceeded")
        if n == 2:
            return _http_error(400)
        return None

    api, calls = _counting_post(error_for)

    assert project_module._bind_restored_figures(api, GROUPS) == 3
    assert api.retries_of[2] == project_module._RESTORE_BIND_PROBE_RETRIES
    assert calls == GROUPS


def test_the_second_pass_starts_with_the_usual_retries_even_if_the_first_ended_failing(monkeypatch):
    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 1)
    failing = {tuple(g) for g in GROUPS[:6] + GROUPS[-10:]}
    sent = set()
    lock = threading.Lock()

    def error_for(n, ids):
        with lock:
            again = tuple(ids) in sent
            sent.add(tuple(ids))
        if tuple(ids) in failing and not again:
            return requests.exceptions.RetryError("Retry limit exceeded")
        return None

    api, calls = _counting_post(error_for)

    # The last ten have nothing bound after them, so they are not sent again.
    assert project_module._bind_restored_figures(api, GROUPS) == 2 + 10
    assert calls[len(GROUPS) :] == GROUPS[2:6]
    assert api.retries_of[len(GROUPS) :] == [None] * 4


def test_a_server_that_dies_after_answering_the_check_is_still_not_asked_for_the_rest(
    monkeypatch,
):
    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 1)
    probes = []

    def post(method, data, retries=None):
        if method == "instance.version":
            probes.append(retries)
            if len(probes) > 1:
                raise requests.exceptions.RetryError("Retry limit exceeded")
            return None
        raise requests.exceptions.RetryError("Retry limit exceeded")

    assert project_module._bind_restored_figures(SimpleNamespace(post=post), GROUPS) == len(GROUPS)
    # Up; then down after bindings sent with few attempts, which goes back to the full
    # retries; then down after those too.
    assert len(probes) == 3


def test_an_outage_during_few_attempts_goes_back_to_full_retries_not_drop(monkeypatch):
    """Bindings sent with a few attempts fail within seconds: the check failing after them
    may be a short outage, which the usual retries ride out."""
    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 1)
    probes = []
    calls = []
    retries_of = []

    def post(method, data, retries=None):
        if method == "instance.version":
            probes.append(retries)
            if len(probes) == 2:  # the outage is on during the second check
                raise requests.exceptions.RetryError("Retry limit exceeded")
            return None
        calls.append(data["ids"])
        retries_of.append(retries)
        if len(calls) <= 4:  # two with full retries, two with few, all during trouble
            raise requests.exceptions.RetryError("Retry limit exceeded")

    # The two sent with few attempts are bound on their second pass.
    assert project_module._bind_restored_figures(SimpleNamespace(post=post), GROUPS) == 2
    assert len(calls) == len(GROUPS) + 2
    few = project_module._RESTORE_BIND_PROBE_RETRIES
    assert retries_of[:5] == [None, None, few, few, None]


@pytest.mark.parametrize("server_up", [True, False], ids=["check-up", "check-down"])
def test_a_check_overtaken_by_a_binding_is_not_acted_on(monkeypatch, server_up):
    """A binding set while the check was in flight shows more than the check can."""
    import time

    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 2)
    groups = [[i, i + 1] for i in range(0, 20, 2)]
    check_started = threading.Event()
    g3_started = threading.Event()
    check_done = threading.Event()

    def error_for(n, ids):
        if ids in (groups[0], groups[1]):
            return requests.exceptions.RetryError("Retry limit exceeded")
        if ids == groups[2]:
            check_started.wait(10)
            return None
        if ids == groups[3]:
            # Taken once the binding of groups[2] is counted.
            g3_started.set()
            check_done.wait(10)
            time.sleep(0.1)
        return None

    api, calls = _counting_post(error_for, server_up=server_up)
    real_post = api.post

    def post(method, data, retries=None):
        if method == "instance.version":
            check_started.set()
            g3_started.wait(10)
            try:
                return real_post(method, data, retries)
            finally:
                check_done.set()
        return real_post(method, data, retries)

    api.post = post

    assert project_module._bind_restored_figures(api, groups) == 2
    assert len(calls) == len(groups)
    assert len(api.probes) == 1
    # groups[4], taken after the stale answer, still gets the usual retries.
    assert api.retries_of[calls.index(groups[4])] is None


def test_few_attempts_are_never_more_than_the_apis_own_retries(monkeypatch):
    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 1)
    api, calls = _counting_post(
        lambda n, ids: requests.exceptions.RetryError("Retry limit exceeded") if n < 4 else None
    )
    api.retry_count = 2

    assert project_module._bind_restored_figures(api, GROUPS) == 2
    assert api.probes == [2, 2]
    assert api.retries_of[:6] == [None, None, 2, 2, 2, None]


def test_a_binding_before_the_check_starts_makes_it_unnecessary(monkeypatch):
    """Two confirmed failures, the second waiting for the first one's check; a binding
    lands meanwhile, so the second sends no check of its own, which could miss."""
    import time

    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 3)
    groups = [[i, i + 1] for i in range(0, 40, 2)]
    check_started = threading.Event()
    g2_failed = threading.Event()
    g3_bound = threading.Event()

    def error_for(n, ids):
        if ids in (groups[0], groups[1]):
            return requests.exceptions.RetryError("Retry limit exceeded")
        if ids == groups[2]:
            check_started.wait(10)
            g2_failed.set()
            return requests.exceptions.RetryError("Retry limit exceeded")
        if ids == groups[3]:
            g2_failed.wait(10)
            # Until groups[2]'s failure is counted.
            time.sleep(0.1)
            g3_bound.set()
        return None

    api, calls = _counting_post(error_for, server_up=False)
    real_post = api.post

    def post(method, data, retries=None):
        if method == "instance.version":
            check_started.set()
            g3_bound.wait(10)
            # Until groups[3]'s binding is counted.
            time.sleep(0.1)
        return real_post(method, data, retries)

    api.post = post

    assert project_module._bind_restored_figures(api, groups) == 3
    assert len(calls) == len(groups)
    assert len(api.probes) == 1


def test_few_attempts_are_announced_once_per_restore(monkeypatch):
    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 1)
    warnings = []
    monkeypatch.setattr(project_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    api, calls = _counting_post(
        lambda n, ids: requests.exceptions.RetryError("Retry limit exceeded")
        if n in (0, 1, 20, 21, 40, 41)
        else None
    )

    assert project_module._bind_restored_figures(api, GROUPS) == 6
    # Few-attempt mode switched on three times.
    assert len(api.probes) == 3
    announced = [w for w in warnings if "keep failing while the server answers" in w]
    assert len(announced) == 1
    assert f"{project_module._RESTORE_BIND_PROBE_RETRIES} attempts each" in announced[0]


def test_the_second_pass_follows_the_few_attempts_rule_too(monkeypatch):
    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 1)
    few = project_module._RESTORE_BIND_PROBE_RETRIES
    warnings = []
    monkeypatch.setattr(project_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    sent = set()

    def error_for(n, ids):
        again = tuple(ids) in sent
        sent.add(tuple(ids))
        if n < 10 or again:
            return requests.exceptions.RetryError("Retry limit exceeded")
        return None

    api, calls = _counting_post(error_for)

    assert project_module._bind_restored_figures(api, GROUPS) == 10
    assert calls[len(GROUPS) :] == GROUPS[2:10]
    assert api.retries_of[len(GROUPS) :] == [None, None] + [few] * 6
    assert not any("Not sent" in w or "not sent again" in w for w in warnings)


def test_a_stop_in_the_second_pass_is_reported_as_not_sent_again(monkeypatch):
    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 1)
    warnings = []
    monkeypatch.setattr(project_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    sent = set()
    second_pass = threading.Event()

    def post(method, data, retries=None):
        if method == "instance.version":
            if second_pass.is_set():  # the server is down by then
                raise requests.exceptions.RetryError("Retry limit exceeded")
            return None
        ids = tuple(data["ids"])
        if ids in sent:
            second_pass.set()
        sent.add(ids)
        if len(sent) <= 10 or second_pass.is_set():
            raise requests.exceptions.RetryError("Retry limit exceeded")
        return None

    assert project_module._bind_restored_figures(SimpleNamespace(post=post), GROUPS) == 10
    # The eight sent again: two fail on the usual retries, the check fails, six are dropped.
    assert any(
        "Label bindings not restored: 10 of 200" in w
        and "not sent again, because no call was getting through: 6" in w
        and "Not sent," not in w
        for w in warnings
    )


@pytest.mark.parametrize("retry_count, few", [(None, 3), (10, 3), (3, 3), (2, 2), (1, 1), (0, 1)])
def test_few_attempts_follow_the_apis_retries_when_they_are_fewer(monkeypatch, retry_count, few):
    monkeypatch.setattr(project_module, "_RESTORE_BIND_PROBE_RETRIES", 3)
    api = SimpleNamespace() if retry_count is None else SimpleNamespace(retry_count=retry_count)

    assert project_module._few_attempts(api) == few
