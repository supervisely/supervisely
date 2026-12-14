"""Downloading a custom model's files from Team Files for serving.

A checkpoint was downloaded with one request and no resume, so a gateway that cuts a request
after a fixed time aborted the deploy of any checkpoint that took longer to download. The files
are downloaded with the resumable asynchronous download now.
"""

import asyncio
import contextvars
import threading
import time
import types

import httpx
import pytest
import requests

from supervisely.api.api import Api
from supervisely.nn.inference.inference import Inference

DATA = bytes(range(256)) * 64  # 16 KB


class _Response:
    """Serves DATA from the requested Range, dropping the connection after ``fail_after`` bytes."""

    def __init__(self, request, headers, fail_after):
        rng = headers.get("Range")
        start = 0 if rng is None else int(rng.split("=", 1)[1].split("-", 1)[0])
        self.request = request
        self.status_code = 206 if rng else 200
        self._body = DATA[start:]
        self.headers = {"content-length": str(len(self._body))}
        self._fail_after = fail_after

    async def aiter_raw(self, chunk_size):
        body = self._body if self._fail_after is None else self._body[: self._fail_after]
        for i in range(0, len(body), chunk_size):
            yield body[i : i + chunk_size]
        if self._fail_after is not None:
            raise httpx.RemoteProtocolError("Server disconnected")


class _Ctx:
    def __init__(self, resp):
        self.resp = resp

    async def __aenter__(self):
        return self.resp

    async def __aexit__(self, *exc):
        return False


class _AsyncClient:
    """Each attempt streams ``fail_after[i]`` bytes and drops; ``None`` streams to the end."""

    def __init__(self, fail_after):
        self.fail_after = fail_after
        self.ranges = []

    def stream(self, method, url, headers=None, **kwargs):
        headers = dict(headers or {})
        self.ranges.append(headers.get("Range"))
        attempt = len(self.ranges) - 1
        fail_after = self.fail_after[min(attempt, len(self.fail_after) - 1)]
        return _Ctx(_Response(httpx.Request(method, url), headers, fail_after))


class _Progress:
    def __init__(self):
        self.received = 0

    def update(self, n):
        self.received += n


class _DownloadProgress:
    def __init__(self):
        self.bar = _Progress()

    def __call__(self, **kwargs):
        bar = self.bar

        class _Cm:
            def __enter__(self):
                return bar

            def __exit__(self, *exc):
                return False

        return _Cm()

    def show(self):
        pass

    def hide(self):
        pass


class _FileInfo:
    sizeb = len(DATA)


@pytest.fixture
def api(monkeypatch):
    api = Api("https://example.com", "fake-token")
    api.retry_sleep_sec = 0
    api._version_check_completed = True
    # keep the fake client: the cooldown stops _recreate_client_if_needed from replacing it
    api._last_client_recreation_time = time.time()
    api._client_recreation_cooldown = 10**9
    monkeypatch.setattr(api.file, "get_info_by_path", lambda team_id, path: _FileInfo())

    def single_request_download(*args, **kwargs):
        # the one-request download a gateway cuts: it cannot resume
        raise requests.exceptions.ChunkedEncodingError("IncompleteRead")

    monkeypatch.setattr(api, "post", single_request_download)
    monkeypatch.setenv("TEAM_ID", "1")
    return api


def _serving(api, model_dir):
    model = types.SimpleNamespace(
        api=api,
        model_dir=str(model_dir),
        gui=types.SimpleNamespace(download_progress=_DownloadProgress()),
    )
    if hasattr(Inference, "_download_team_file"):
        model._download_team_file = types.MethodType(Inference._download_team_file, model)
    model._extract_model_files_from_checkpoint = lambda path: {}
    return model


def _download_in_fresh_thread(fn):
    # the serving app deploys from a worker thread that has no event loop of its own
    result = {}

    def run():
        try:
            result["value"] = fn()
        except BaseException as e:  # pylint: disable=broad-except
            result["error"] = e

    t = threading.Thread(target=run)
    t.start()
    t.join()
    if "error" in result:
        raise result["error"]
    return result["value"]


def test_checkpoint_download_resumes_after_the_connection_drops(api, tmp_path):
    client = _AsyncClient([5000, None])
    model = _serving(api, tmp_path)

    def deploy():
        api.async_httpx_client = client
        return Inference._download_custom_model(model, {"checkpoint": "/models/ckpt.pt"}, True)

    files = _download_in_fresh_thread(deploy)

    assert (tmp_path / "ckpt.pt").read_bytes() == DATA
    assert files["checkpoint"] == str(tmp_path / "ckpt.pt")
    assert client.ranges == [None, "bytes=5000-"]
    assert model.gui.download_progress.bar.received == len(DATA)


def test_checkpoint_download_without_progress_resumes_too(api, tmp_path):
    client = _AsyncClient([100, 900, None])
    model = _serving(api, tmp_path)

    def deploy():
        api.async_httpx_client = client
        return Inference._download_custom_model(model, {"checkpoint": "/models/ckpt.pt"}, False)

    _download_in_fresh_thread(deploy)

    assert (tmp_path / "ckpt.pt").read_bytes() == DATA
    assert client.ranges == [None, "bytes=100-", "bytes=1000-"]


def test_checkpoint_download_from_a_running_loop_resumes_too(api, tmp_path):
    # e.g. an app imported by a server whose loop already runs, or a notebook
    client = _AsyncClient([3000, None])
    model = _serving(api, tmp_path)

    # assigned outside of a loop, so the loop the download runs on uses it too
    api.async_httpx_client = client

    async def deploy():
        return Inference._download_custom_model(model, {"checkpoint": "/models/ckpt.pt"}, True)

    asyncio.run(asyncio.wait_for(deploy(), timeout=30))

    assert (tmp_path / "ckpt.pt").read_bytes() == DATA
    assert client.ranges == [None, "bytes=3000-"]


def test_download_from_a_running_loop_keeps_the_callers_context(api, tmp_path):
    # a multiuser app finds the user its progress belongs to in a context variable
    user = contextvars.ContextVar("user", default=None)
    seen = set()
    api.async_httpx_client = _AsyncClient([None])
    model = _serving(api, tmp_path)

    async def deploy():
        user.set(42)
        model._download_team_file(
            1,
            "/models/ckpt.pt",
            str(tmp_path / "ckpt.pt"),
            progress_cb=lambda n: seen.add(user.get()),
        )

    asyncio.run(asyncio.wait_for(deploy(), timeout=30))

    assert seen == {42}


def test_tensorrt_fallback_checkpoint_download_resumes(api, tmp_path):
    client = _AsyncClient([7000, None])
    model = _serving(api, tmp_path)
    deploy_params = {
        "model_files": {"checkpoint": str(tmp_path / "best.engine")},
        "model_info": {"artifacts_dir": "/experiments/1_model", "checkpoints": ["best.pth"]},
    }

    def deploy():
        api.async_httpx_client = client
        return Inference._fallback_download_custom_model_pt(model, deploy_params)

    path = _download_in_fresh_thread(deploy)

    assert path == str(tmp_path / "best.pth")
    assert (tmp_path / "best.pth").read_bytes() == DATA
    assert client.ranges == [None, "bytes=7000-"]


def test_agent_file_uses_the_sync_download(api, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(api.file, "download", lambda *a, **kw: calls.append(a[:3]))
    monkeypatch.setattr(api.file, "download_async", None)
    model = _serving(api, tmp_path)

    model._download_team_file(1, "agent://5/models/ckpt.pt", str(tmp_path / "ckpt.pt"))

    assert calls == [(1, "agent://5/models/ckpt.pt", str(tmp_path / "ckpt.pt"))]
