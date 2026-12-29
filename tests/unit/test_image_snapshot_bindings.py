# coding: utf-8
"""Label bindings in image snapshots: stored by the snapshot, set again by the restore.

On an image, labels bound together share one object id. A snapshot that does not store it,
or a restore that does not bind the new figures again, turns every group into loose labels.
"""

import json
import os
import socket
import threading
from types import SimpleNamespace

import pytest
import requests

pytest.importorskip("pyarrow", reason="image snapshot v2 needs the 'versioning' extra")

import supervisely.project.project as project_module
from supervisely.annotation.obj_class import ObjClass
from supervisely.annotation.obj_class_collection import ObjClassCollection
from supervisely.annotation.tag_meta_collection import TagMetaCollection
from supervisely.api.api import Api
from supervisely.api.dataset_api import DatasetInfo
from supervisely.api.entity_annotation.figure_api import FigureInfo
from supervisely.api.image_api import ImageInfo
from supervisely.api.project_api import ProjectInfo
from supervisely.geometry.alpha_mask import AlphaMask
from supervisely.geometry.polygon import Polygon
from supervisely.geometry.rectangle import Rectangle
from supervisely.io.network_exceptions import RETRY_STATUS_CODES
from supervisely.project.project import Project
from supervisely.project.project_meta import ProjectMeta
from supervisely.project.versioning import image_snapshot_io
from supervisely.project.versioning.common import (
    IMAGE_SCHEMA_VERSION_V2,
    IMAGE_SCHEMA_VERSION_V2_1,
)
from supervisely.project.versioning.schema_fields import VersionSchemaField

PROJECT_ID = 777


def _http_error(status, **headers):
    """What Api.post raises for a status, with one attempt."""
    response = requests.Response()
    response.headers.update({name.replace("_", "-"): value for name, value in headers.items()})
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


EXPECTED_OBJECT_IDS = {f.id: f.object_id for figures in _figures().values() for f in figures}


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
        self.saved_custom_data = []
        self.fail_save = False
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

    def post(self, method, data, raise_error=False, timeout=None):
        # One attempt per call: the restore does the retrying. No call may stall it.
        assert raise_error
        assert timeout
        if method == "projects.editInfo":
            self.saved_custom_data.append(data)
            if self.fail_save:
                raise requests.exceptions.ConnectionError("Connection refused")
            return None
        assert method == "figures.bind"
        ids = data["ids"]
        self.binds.append(ids)
        if self._bind_error is not None:
            raise self._bind_error
        if {self.src_by_new_id[i] for i in ids} & self._fail_bind_of:
            raise _http_error(400)
        return SimpleNamespace(json=lambda: {"id": 1})

    def bound_groups(self):
        return {frozenset(self.src_by_new_id[i] for i in ids) for ids in self.binds}


@pytest.mark.parametrize(
    "snapshot", [_parquet_snapshot, _pickle_snapshot], ids=["v2.1.0", "pickle"]
)
def test_a_restore_binds_the_figures_again(snapshot):
    api = _RestoreApi()

    Project.upload_bin(api, snapshot(), workspace_id=1, log_progress=False)

    assert api.bound_groups() == EXPECTED_GROUPS
    assert api.saved_custom_data == []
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


@pytest.mark.parametrize("fail_save", [False, True], ids=["saved", "save-fails"])
def test_a_binding_that_fails_partway_leaves_the_rest_bound(monkeypatch, fail_save):
    api = _RestoreApi(fail_bind_of={9003})
    api.fail_save = fail_save
    warnings = _warnings(monkeypatch)

    info = Project.upload_bin(api, _parquet_snapshot(), workspace_id=1, log_progress=False)

    assert info.id == 888
    # Every group was still tried, and the restore finished.
    assert api.bound_groups() == EXPECTED_GROUPS
    assert any("Label bindings not restored: 1 of 4" in w for w in warnings)
    # Reported on the returned project and on the server, next to what was there.
    assert info.custom_data["restored_from"]["label_groups_not_bound"] == 1
    assert info.custom_data["restored_from"]["project_id"] == PROJECT_ID
    assert [d["customData"] for d in api.saved_custom_data] == [info.custom_data]


def _warnings(monkeypatch):
    warnings = []
    monkeypatch.setattr(project_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    return warnings


class _Server:
    """A figures.bind on a simulated clock.

    ``error_for(ids, now)`` is the error a call at that time fails with, or None; each call
    takes ``call_sec``, or ``failed_call_sec`` when it fails. The clock is per thread, as the
    calls of a wave run side by side, and only the waits of the restore move it for everyone.
    A failing call longer than its timeout is cut off by it, as requests does.
    """

    def __init__(self, monkeypatch, error_for, call_sec=0.0, failed_call_sec=0.0):
        self.error_for = error_for
        self.call_sec = call_sec
        self.failed_call_sec = failed_call_sec
        self.calls = []
        self.bound = []
        self.waits = []
        self.timeouts = []
        self.sent_at = []
        self.failed_sec = []
        self._lock = threading.Lock()
        self._local = threading.local()
        monkeypatch.setattr(
            project_module,
            "time",
            SimpleNamespace(monotonic=self._monotonic, sleep=self.waits.append),
        )

    def _monotonic(self):
        return sum(self.waits) + getattr(self._local, "offset", 0.0)

    def post(self, method, data, raise_error=False, timeout=None):
        assert method == "figures.bind"
        assert raise_error
        ids = data["ids"]
        error = self.error_for(ids, sum(self.waits))
        seconds = self.call_sec if error is None else self.failed_call_sec
        if error is not None and seconds > timeout:
            error, seconds = requests.exceptions.ReadTimeout("Read timed out."), timeout
        self._local.offset = getattr(self._local, "offset", 0.0) + seconds
        with self._lock:
            self.calls.append(ids)
            self.timeouts.append(timeout)
            self.sent_at.append(sum(self.waits))
            if error is None:
                self.bound.append(ids)
            else:
                self.failed_sec.append(seconds)
        if error is not None:
            raise error


GROUPS = [[i, i + 1] for i in range(0, 4000, 2)]
LIMIT = project_module._RESTORE_BIND_LOST_SEC
WORKERS = project_module._RESTORE_BIND_WORKERS
OUTAGE = requests.exceptions.ConnectionError("Connection refused")


def _bind(server, groups=None):
    """Binds and checks what holds whatever happens: every group is bound or returned."""
    groups = GROUPS if groups is None else groups
    not_bound = project_module._bind_restored_figures(server, groups)
    assert sorted(server.bound + not_bound) == sorted(groups)
    assert sum(server.waits) <= LIMIT
    return not_bound


def test_nothing_to_bind_makes_no_call(monkeypatch):
    server = _Server(monkeypatch, lambda ids, now: None)

    assert _bind(server, []) == []
    assert server.calls == []


def test_a_healthy_server_is_sent_each_group_once_without_waiting(monkeypatch):
    # Far more healthy time than the limit, which counts only time lost to failures.
    server = _Server(monkeypatch, lambda ids, now: None, call_sec=10)
    warnings = _warnings(monkeypatch)

    assert _bind(server) == []
    assert sorted(server.calls) == GROUPS
    assert server.waits == []
    assert warnings == []


@pytest.mark.parametrize("status", [400, 403, 404, 501])
def test_a_rejected_group_is_final_and_the_others_are_sent(monkeypatch, status):
    """An answer the API does not retry is about that group, a late 404 included."""
    first = _first_sent(monkeypatch)
    rejected = [g for g in GROUPS if g != first][:500]
    server = _Server(monkeypatch, lambda ids, now: _http_error(status) if ids in rejected else None)

    assert sorted(_bind(server)) == rejected
    assert sorted(server.calls) == GROUPS
    assert server.waits == []


def _first_sent(monkeypatch):
    server = _Server(monkeypatch, lambda ids, now: None)
    _bind(server)
    return server.calls[0]


def test_an_error_that_is_not_the_networks_is_final(monkeypatch):
    server = _Server(monkeypatch, lambda ids, now: RuntimeError("bug") if ids == [10, 11] else None)

    assert _bind(server) == [[10, 11]]
    assert server.waits == []


@pytest.mark.parametrize("status", sorted(RETRY_STATUS_CODES))
def test_a_status_the_api_retries_is_sent_again(monkeypatch, status):
    failed = []

    def error_for(ids, now):
        if ids == [10, 11] and not failed:
            failed.append(ids)
            return _http_error(status)
        return None

    server = _Server(monkeypatch, error_for)

    assert _bind(server) == []
    assert server.calls.count([10, 11]) == 2


def test_a_missing_endpoint_is_asked_once(monkeypatch):
    server = _Server(monkeypatch, lambda ids, now: _http_error(404))

    assert len(_bind(server)) == len(GROUPS)
    assert len(server.calls) == 1


@pytest.mark.parametrize("start", ["first-call", "middle", "last-calls"])
@pytest.mark.parametrize("seconds", [1, 30, LIMIT - 1])
def test_an_outage_within_the_limit_loses_nothing(monkeypatch, start, seconds):
    """Wherever it falls, the calls it caught are sent again: the last ones too."""
    start_after = {"first-call": 0, "middle": 1000, "last-calls": len(GROUPS) - 3}[start]
    server = _Server(
        monkeypatch,
        lambda ids, now: OUTAGE if len(server.bound) >= start_after and now < seconds else None,
    )

    assert _bind(server) == []
    # It is waited out, not hammered: at most one wave per pause.
    assert len(server.calls) <= len(GROUPS) + WORKERS * (len(server.waits) + 1)


def test_a_server_back_when_the_limit_is_reached_gets_the_rest(monkeypatch):
    """The last attempt is made at the end of the limit; answered, the rest are still sent."""
    server = _Server(monkeypatch, lambda ids, now: OUTAGE if now < LIMIT else None)

    assert _bind(server) == []
    assert sum(server.waits) == LIMIT
    # With none of the limit left, these calls still get time to be answered.
    assert min(server.timeouts) == project_module._RESTORE_BIND_MIN_TIMEOUT_SEC


def test_a_dead_server_costs_the_limit_once(monkeypatch):
    server = _Server(monkeypatch, lambda ids, now: OUTAGE)
    warnings = _warnings(monkeypatch)

    not_bound = _bind(server)

    assert len(not_bound) == len(GROUPS)
    assert sum(server.waits) == LIMIT
    assert len(server.calls) <= WORKERS * (len(server.waits) + 1)
    assert max(server.waits) <= project_module._RESTORE_BIND_MAX_PAUSE_SEC
    # Every group is in the log by its figures' ids, with the reason.
    assert any("not restored: 2000 of 2000" in w and "Connection refused" in w for w in warnings)
    logged = [
        ids
        for w in warnings
        if w.startswith("Figures left unbound")
        for ids in json.loads(w.split(": ", 1)[1])
    ]
    assert sorted(logged) == GROUPS


@pytest.mark.parametrize("bound_first", [0, 500])
def test_a_bind_that_keeps_failing_on_a_healthy_server_costs_the_limit_once(
    monkeypatch, bound_first
):
    """Whether anything else on the server answers makes no difference: nothing asks."""
    server = _Server(
        monkeypatch,
        lambda ids, now: _http_error(500) if len(server.bound) >= bound_first else None,
        failed_call_sec=0.2,
    )

    not_bound = _bind(server)

    assert len(not_bound) >= len(GROUPS) - bound_first - WORKERS
    assert sum(server.waits) <= LIMIT
    # The wave the failures start in, one after each pause, and one more.
    assert len(server.calls) - len(server.bound) <= WORKERS * (len(server.waits) + 2)


@pytest.mark.parametrize("seconds", [60, float("inf")], ids=["504-after-a-minute", "never-answers"])
def test_calls_that_hang_count_towards_the_limit(monkeypatch, seconds):
    """A minute for each of 2000 groups would be hours, and a stalled call would never end."""
    server = _Server(monkeypatch, lambda ids, now: _http_error(504), failed_call_sec=seconds)

    assert len(_bind(server)) == len(GROUPS)
    # The first call goes alone; the others side by side, so each wave counts once.
    in_calls = server.failed_sec[0] + sum(server.failed_sec[1:]) / WORKERS
    # Only the last attempts may pass the limit, by the shortest timeout.
    least = project_module._RESTORE_BIND_MIN_TIMEOUT_SEC
    assert LIMIT <= sum(server.waits) + in_calls <= LIMIT + least
    assert max(server.timeouts) == project_module._RESTORE_BIND_TIMEOUT_SEC
    assert min(server.timeouts) >= least


def test_a_stalled_call_is_cut_off_and_sent_again(monkeypatch):
    """One stall may not use up the limit: the group is bound on its next attempt."""
    stalled = []

    def error_for(ids, now):
        if ids == [10, 11] and not stalled:
            stalled.append(ids)
            return OUTAGE
        return None

    server = _Server(monkeypatch, error_for, failed_call_sec=float("inf"))

    assert _bind(server) == []
    assert server.failed_sec == [project_module._RESTORE_BIND_TIMEOUT_SEC]


@pytest.fixture
def silent_server():
    """Accepts connections, answers 503 to ``answers`` of them and nothing to the others."""
    listener = socket.create_server(("127.0.0.1", 0))
    connections = []
    state = SimpleNamespace(answers=0, address=f"http://127.0.0.1:{listener.getsockname()[1]}")

    def serve():
        while True:
            try:
                connection, _ = listener.accept()
            except OSError:
                return
            connections.append(connection)
            if len(connections) <= state.answers:
                connection.recv(65536)
                connection.sendall(b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\n\r\n")

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    state.connections = connections
    yield state
    listener.close()
    for connection in connections:
        connection.close()


def _real_api(server):
    api = Api(server.address, "x" * 128, ignore_task_id=True)
    api._skip_https_redirect_check = True
    return api


def _in_time(call, seconds=20):
    """The result of the call, or a failure instead of a test run that never ends."""
    result = []
    thread = threading.Thread(target=lambda: result.append(call()), daemon=True)
    thread.start()
    thread.join(seconds)
    assert result, f"still waiting after {seconds} s"
    return result[0]


@pytest.mark.parametrize("answers", [0, 1], ids=["silent", "silent-after-a-503"])
def test_a_restore_ends_when_the_server_accepts_calls_and_never_answers(
    monkeypatch, silent_server, answers
):
    """The real Api.post over a real socket. After its first error it also asks for the
    server's version, with retries and no time limit: not from a call that has one."""
    silent_server.answers = answers
    monkeypatch.setattr(project_module, "_RESTORE_BIND_LOST_SEC", 1)
    monkeypatch.setattr(project_module, "_RESTORE_BIND_TIMEOUT_SEC", 0.3)
    monkeypatch.setattr(project_module, "_RESTORE_BIND_MIN_TIMEOUT_SEC", 0.1)
    api = _real_api(silent_server)

    not_bound = _in_time(lambda: project_module._bind_restored_figures(api, GROUPS))

    assert sorted(not_bound) == GROUPS


def test_a_429_is_waited_for_when_nothing_else_got_through(monkeypatch):
    server = _Server(
        monkeypatch, lambda ids, now: _http_error(429, Retry_After="7") if now < 7 else None
    )

    assert _bind(server) == []
    assert server.waits == [7]


def test_a_429_among_bound_groups_is_waited_for_before_the_next_wave(monkeypatch):
    server = _Server(
        monkeypatch,
        lambda ids, now: _http_error(429, Retry_After="7") if ids == [10, 11] and now < 7 else None,
    )

    assert _bind(server) == []
    assert server.waits == [7]
    # Until then only the wave it was in is finished; the other groups wait too.
    assert server.sent_at.count(0) <= server.calls.index([10, 11]) + WORKERS
    assert server.sent_at.count(0) < len(GROUPS) / 2


def test_a_429_is_not_waited_for_past_the_limit(monkeypatch):
    server = _Server(monkeypatch, lambda ids, now: _http_error(429, Retry_After="86400"))

    assert len(_bind(server)) == len(GROUPS)
    assert server.waits == [LIMIT]


@pytest.mark.parametrize("value", ["", "soon", "-5", "0"])
def test_a_429_without_a_usable_wait_is_paused_for_as_usual(monkeypatch, value):
    server = _Server(
        monkeypatch, lambda ids, now: _http_error(429, Retry_After=value) if now < 3 else None
    )

    assert _bind(server) == []
    assert server.waits == [1, 2]


def test_hanging_groups_among_good_ones_count_towards_the_limit(monkeypatch):
    """Something is bound in most waves, so there is hardly a pause: the calls are the cost."""
    bad = GROUPS[::4]
    server = _Server(
        monkeypatch, lambda ids, now: _http_error(504) if ids in bad else None, failed_call_sec=60
    )

    _bind(server)

    assert sum(ids in bad for ids in server.calls) <= WORKERS * (LIMIT / 60 + 1)


@pytest.mark.parametrize("bad", [GROUPS[:1], GROUPS[700:1300], GROUPS[-300:], GROUPS[::3]])
def test_groups_the_server_keeps_failing_lose_only_themselves(monkeypatch, bad):
    """One, a third of them scattered, or a long run: one heavily labelled image's groups."""
    server = _Server(
        monkeypatch, lambda ids, now: _http_error(500) if ids in bad else None, failed_call_sec=0.2
    )

    assert sorted(_bind(server)) == bad


def test_a_failed_group_waits_behind_the_ones_not_tried_yet(monkeypatch):
    server = _Server(monkeypatch, lambda ids, now: OUTAGE if ids == [10, 11] else None)

    assert _bind(server) == [[10, 11]]
    first, second = [i for i, ids in enumerate(server.calls) if ids == [10, 11]][:2]
    assert {tuple(g) for g in server.calls[:second]} == {tuple(g) for g in GROUPS}


def test_a_pause_starts_short_again_once_a_call_is_answered(monkeypatch):
    """Two outages: the second is not waited for with the long pauses the first ended on."""

    def error_for(ids, now):
        if now < 20 or (len(server.bound) >= 1000 and now < 40):
            return OUTAGE
        return None

    server = _Server(monkeypatch, error_for)

    assert _bind(server) == []
    assert server.waits == [1, 2, 4, 8, 16, 1, 2, 4, 8]


def test_a_rejection_shows_the_server_answers(monkeypatch):
    """The pause is for a server that answers nothing; a 4xx is an answer."""
    monkeypatch.setattr(project_module, "_RESTORE_BIND_WORKERS", 1)
    errors = [OUTAGE, OUTAGE, _http_error(400), OUTAGE]
    server = _Server(monkeypatch, lambda ids, now: errors.pop(0) if errors else None)

    assert len(_bind(server, GROUPS[:10])) == 1
    assert server.waits == [1, 2, 1]


def test_calls_of_a_wave_run_side_by_side():
    """The binds of a restore are thousands of round trips: one at a time is too slow."""
    barrier = threading.Barrier(WORKERS)
    first = []

    def post(method, data, raise_error=False, timeout=None):
        if not first:
            first.append(data)
            return
        barrier.wait(10)

    assert (
        project_module._bind_restored_figures(SimpleNamespace(post=post), GROUPS[: 1 + 3 * WORKERS])
        == []
    )


@pytest.mark.parametrize("value", ["soon", "-5"])
def test_a_429_among_bound_groups_without_a_usable_wait_does_not_stop_them(monkeypatch, value):
    errors = {(10, 11): _http_error(429, Retry_After=value)}
    server = _Server(monkeypatch, lambda ids, now: errors.pop(tuple(ids), None))

    assert _bind(server) == []
    assert server.waits == []
