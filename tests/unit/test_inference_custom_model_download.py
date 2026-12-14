"""Downloading a custom model's files from Team Files for serving.

A checkpoint was downloaded with one request and no resume, so a gateway that cuts a request
after a fixed time aborted the deploy of any checkpoint that took longer to download. The files
are downloaded with the resumable asynchronous download now.
"""

import asyncio
import base64
import contextvars
import hashlib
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

    def __init__(
        self, request, headers, fail_after, honour_range=True, range_shift=0, content_range=True
    ):
        rng = headers.get("Range") if honour_range else None
        start = 0 if rng is None else int(rng.split("=", 1)[1].split("-", 1)[0])
        self.request = request
        self.status_code = 206 if rng else 200
        self.headers = {}
        if rng is not None:
            # a server that answers 206 from another offset than the one asked for
            start = max(min(start + range_shift, len(DATA) - 1), 0)
            if content_range:
                self.headers["content-range"] = f"bytes {start}-{len(DATA) - 1}/{len(DATA)}"
        self._body = DATA[start:]
        self.headers["content-length"] = str(len(self._body))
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

    def __init__(self, fail_after, honour_range=True, range_shift=0, content_range=True):
        self.fail_after = fail_after
        self.honour_range = honour_range
        self.range_shift = range_shift
        self.content_range = content_range
        self.ranges = []

    def stream(self, method, url, headers=None, **kwargs):
        headers = dict(headers or {})
        self.ranges.append(headers.get("Range"))
        attempt = len(self.ranges) - 1
        fail_after = self.fail_after[min(attempt, len(self.fail_after) - 1)]
        request = httpx.Request(method, url)
        response = _Response(
            request,
            headers,
            fail_after,
            self.honour_range,
            self.range_shift,
            self.content_range,
        )
        return _Ctx(response)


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
    hash = base64.b64encode(hashlib.sha256(DATA).digest()).decode("utf-8")


@pytest.fixture(autouse=True)
def _no_proxy_or_ca_bundle(monkeypatch):
    for name in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)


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
    if hasattr(Inference, "_check_downloaded_file"):
        model._check_downloaded_file = Inference._check_downloaded_file
    if hasattr(Inference, "_async_download_reaches_server"):
        model._async_download_reaches_server = types.MethodType(
            Inference._async_download_reaches_server, model
        )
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


def test_download_cut_more_times_than_retries_still_completes(api, tmp_path):
    # a gateway that cuts every request at a fixed time: each attempt gets a little further
    client = _AsyncClient([1000] * 16 + [None])
    model = _serving(api, tmp_path)

    def deploy():
        api.async_httpx_client = client
        return Inference._download_custom_model(model, {"checkpoint": "/models/ckpt.pt"}, False)

    _download_in_fresh_thread(deploy)

    assert (tmp_path / "ckpt.pt").read_bytes() == DATA
    assert len(client.ranges) == 17


def test_download_that_never_progresses_still_gives_up(api, tmp_path):
    client = _AsyncClient([0])
    model = _serving(api, tmp_path)

    def deploy():
        api.async_httpx_client = client
        return Inference._download_custom_model(model, {"checkpoint": "/models/ckpt.pt"}, False)

    with pytest.raises(httpx.RequestError, match="Retry limit exceeded"):
        _download_in_fresh_thread(deploy)
    assert len(client.ranges) == api.retry_count


def test_resume_answered_with_the_whole_file_is_not_appended_twice(api, tmp_path):
    # an intermediary drops the Range header and answers 200 with the whole body
    client = _AsyncClient([5000, None], honour_range=False)
    model = _serving(api, tmp_path)

    def deploy():
        api.async_httpx_client = client
        return Inference._download_custom_model(model, {"checkpoint": "/models/ckpt.pt"}, True)

    _download_in_fresh_thread(deploy)

    assert (tmp_path / "ckpt.pt").read_bytes() == DATA
    assert client.ranges == [None, "bytes=5000-"]
    assert model.gui.download_progress.bar.received == len(DATA)


def test_downloaded_file_that_differs_from_team_files_fails_the_deploy(api, tmp_path, monkeypatch):
    class _BiggerInTeamFiles(_FileInfo):
        sizeb = len(DATA) + 1

    monkeypatch.setattr(api.file, "get_info_by_path", lambda team_id, path: _BiggerInTeamFiles())
    api.async_httpx_client = _AsyncClient([None])
    model = _serving(api, tmp_path)

    with pytest.raises(RuntimeError, match="does not match the file in Team Files"):
        _download_in_fresh_thread(
            lambda: Inference._download_custom_model(
                model, {"checkpoint": "/models/ckpt.pt"}, False
            )
        )
    assert not (tmp_path / "ckpt.pt").exists()


def test_downloaded_file_with_another_hash_fails_the_deploy(api, tmp_path, monkeypatch):
    class _OtherHash(_FileInfo):
        hash = "not-the-hash"

    api.async_httpx_client = _AsyncClient([None])
    model = _serving(api, tmp_path)

    with pytest.raises(RuntimeError, match="hash does not match"):
        _download_in_fresh_thread(
            lambda: model._download_team_file(
                1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"), file_info=_OtherHash()
            )
        )


_PROXY = "http://proxy.corp:3128"


@pytest.mark.parametrize(
    "server, env, use_sync",
    [
        ("https://example.com", {}, False),
        ("https://example.com", {"REQUESTS_CA_BUNDLE": "/etc/ssl/private-ca.pem"}, True),
        ("https://example.com", {"CURL_CA_BUNDLE": "/etc/ssl/private-ca.pem"}, True),
        ("http://example.com", {"REQUESTS_CA_BUNDLE": "/etc/ssl/private-ca.pem"}, False),
        (
            "https://example.com",
            {"REQUESTS_CA_BUNDLE": "/etc/ssl/ca.pem", "SSL_CERT_FILE": "/etc/ssl/ca.pem"},
            False,
        ),
        ("https://10.1.2.3", {"HTTPS_PROXY": _PROXY, "NO_PROXY": "10.0.0.0/8"}, True),
        ("https://192.168.1.5", {"HTTPS_PROXY": _PROXY, "NO_PROXY": "10.0.0.0/8"}, False),
        ("https://10.1.2.3", {"NO_PROXY": "10.0.0.0/8"}, False),
        # both libraries go direct: the host name or the address itself is listed
        ("https://sly.corp.local", {"HTTPS_PROXY": _PROXY, "NO_PROXY": "10.0.0.0/8,.corp.local"}, False),
        ("https://10.1.2.3", {"HTTPS_PROXY": _PROXY, "NO_PROXY": "10.0.0.0/8,10.1.2.3"}, False),
        # the lower-case variable wins, as in requests and urllib
        (
            "https://10.1.2.3",
            {"HTTPS_PROXY": _PROXY, "NO_PROXY": "example.com", "no_proxy": "10.0.0.0/8"},
            True,
        ),
    ],
)
def test_sync_download_where_httpx_would_reach_the_server_differently(
    api, tmp_path, monkeypatch, server, env, use_sync
):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(api, "server_address", server)
    calls = []
    monkeypatch.setattr(api.file, "download", lambda *a, **kw: calls.append("sync"))

    async def download_async(*a, **kw):
        calls.append("async")

    monkeypatch.setattr(api.file, "download_async", download_async)
    model = _serving(api, tmp_path)

    _download_in_fresh_thread(
        lambda: model._download_team_file(1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"))
    )

    assert calls == ["sync" if use_sync else "async"]


def test_partial_answer_from_an_earlier_offset_is_not_appended_twice(api, tmp_path):
    # a server answers each Range retry with 206 from byte 0 and the connection keeps dropping
    client = _AsyncClient([3000, 3000, 3000, None], range_shift=-(10**9))
    model = _serving(api, tmp_path)

    def deploy():
        api.async_httpx_client = client
        return Inference._download_custom_model(model, {"checkpoint": "/models/ckpt.pt"}, False)

    _download_in_fresh_thread(deploy)

    assert (tmp_path / "ckpt.pt").read_bytes() == DATA


def test_partial_answer_from_a_later_offset_gives_up(api, tmp_path):
    client = _AsyncClient([3000, None], range_shift=100)
    model = _serving(api, tmp_path)

    def deploy():
        api.async_httpx_client = client
        return Inference._download_custom_model(model, {"checkpoint": "/models/ckpt.pt"}, False)

    with pytest.raises(httpx.RequestError, match="Retry limit exceeded"):
        _download_in_fresh_thread(deploy)
    assert len(client.ranges) == 1 + api.retry_count


def test_range_answered_with_the_whole_content_yields_only_the_range(api):
    api.async_httpx_client = _AsyncClient([None], honour_range=False)

    async def read():
        chunks = []
        async for chunk, _ in api.stream_async(
            "file-storage.download", "POST", {}, range_start=1000, range_end=1999
        ):
            chunks.append(chunk)
        return b"".join(chunks)

    assert asyncio.run(read()) == DATA[1000:2000]


@pytest.mark.parametrize("range_shift", [0, -(10**9)])
def test_partial_answer_without_content_range_is_placed_by_its_length(api, tmp_path, range_shift):
    # the Team Files download answers 206 without Content-Range
    client = _AsyncClient([3000, 3000, None], range_shift=range_shift, content_range=False)
    model = _serving(api, tmp_path)

    def deploy():
        api.async_httpx_client = client
        return Inference._download_custom_model(model, {"checkpoint": "/models/ckpt.pt"}, False)

    _download_in_fresh_thread(deploy)

    assert (tmp_path / "ckpt.pt").read_bytes() == DATA


def test_environment_httpx_cannot_use_falls_back_to_the_sync_download(api, tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "localhost,::1,10.0.0.0/8,fd00::/8")
    api.async_httpx_client = None
    calls = []
    monkeypatch.setattr(api.file, "download", lambda *a, **kw: calls.append(a[:3]))
    model = _serving(api, tmp_path)

    _download_in_fresh_thread(
        lambda: model._download_team_file(1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"))
    )

    assert calls == [(1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"))]
