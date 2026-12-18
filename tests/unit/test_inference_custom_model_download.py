"""Downloading a custom model's files from Team Files for serving.

A checkpoint was downloaded with one request and no resume, so a gateway that cuts a request
after a fixed time aborted the deploy of any checkpoint that took longer to download. The files
are downloaded with the resumable asynchronous download now.
"""

import asyncio
import base64
import contextvars
import hashlib
import signal
import threading
import time
import types
from pathlib import Path

import certifi
import httpx
import pytest
import requests

from supervisely.api.api import Api
from supervisely.nn.inference.inference import Inference

DATA = bytes(range(256)) * 64  # 16 KB


class _Response:
    """Serves DATA from the requested Range, dropping the connection after ``fail_after`` bytes."""

    def __init__(
        self,
        request,
        headers,
        fail_after,
        honour_range=True,
        range_shift=0,
        content_range=True,
        content_length=True,
        checksum=None,
    ):
        rng = headers.get("Range") if honour_range else None
        start = 0 if rng is None else int(rng.split("=", 1)[1].split("-", 1)[0])
        self.request = request
        self.status_code = 206 if rng else 200
        self.headers = {}
        if rng is not None and start >= len(DATA):
            self.status_code = 416
            self.headers["content-range"] = f"bytes */{len(DATA)}"
            self._body = b""
            self._fail_after = None
            return
        if rng is not None:
            # a server that answers 206 from another offset than the one asked for
            start = max(min(start + range_shift, len(DATA) - 1), 0)
            if content_range:
                self.headers["content-range"] = f"bytes {start}-{len(DATA) - 1}/{len(DATA)}"
        self._body = DATA[start:]
        if content_length:
            self.headers["content-length"] = str(len(self._body))
        if checksum is not None and rng is None:
            self.headers["x-content-checksum-sha256"] = checksum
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

    def __init__(
        self,
        fail_after,
        honour_range=True,
        range_shift=0,
        content_range=True,
        content_length=True,
        checksum=None,
    ):
        self.fail_after = fail_after
        self.checksum = checksum
        self.honour_range = honour_range
        self.range_shift = range_shift
        self.content_range = content_range
        self.content_length = content_length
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
            self.content_length,
            self.checksum,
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


def _sha256(data):
    return base64.b64encode(hashlib.sha256(data).digest()).decode("utf-8")


class _FileInfo:
    sizeb = len(DATA)
    hash = _sha256(DATA)


@pytest.fixture(autouse=True)
def _no_proxy_or_ca_bundle(monkeypatch):
    for name in (
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "SUPERVISELY_API_SERVER_ADDRESS",
        "NO_PROXY",
        "no_proxy",
    ):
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


def _serving(api, model_dir, gui=True):
    model = types.SimpleNamespace(
        api=api,
        model_dir=str(model_dir),
        gui=types.SimpleNamespace(download_progress=_DownloadProgress()) if gui else None,
    )
    if hasattr(Inference, "_download_team_file"):
        model._download_team_file = types.MethodType(Inference._download_team_file, model)
    if hasattr(Inference, "_check_downloaded_file"):
        model._check_downloaded_file = Inference._check_downloaded_file
    if hasattr(Inference, "_async_client_can_be_built"):
        model._async_client_can_be_built = Inference._async_client_can_be_built
    if hasattr(Inference, "_async_download_reaches_server"):
        model._async_download_reaches_server = types.MethodType(
            Inference._async_download_reaches_server, model
        )
    model._extract_model_files_from_checkpoint = lambda path: {}
    return model


def _download_in_fresh_thread(fn, timeout=30):
    # the serving app deploys from a worker thread that has no event loop of its own;
    # a download that hangs fails the test instead of hanging it
    result = {}

    def run():
        try:
            result["value"] = fn()
        except BaseException as e:  # pylint: disable=broad-except
            result["error"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), f"the download did not finish in {timeout} s"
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

    # deploy() blocks the loop, so asyncio.wait_for could never time out
    _download_in_fresh_thread(lambda: asyncio.run(deploy()))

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

    _download_in_fresh_thread(lambda: asyncio.run(deploy()))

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
    monkeypatch.setattr(api.file, "_download_async", None)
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
        hash = _sha256(b"other content")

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
        # {ca} is a CA bundle file, {no_ca} a file without certificates and {ca_dir} a directory
        ("https://example.com", {"REQUESTS_CA_BUNDLE": "{ca}", "SSL_CERT_FILE": "{ca}"}, False),
        ("https://example.com", {"SSL_CERT_FILE": "{ca}"}, True),
        ("https://example.com", {"SSL_CERT_DIR": "{ca_dir}"}, True),
        ("https://example.com", {"REQUESTS_CA_BUNDLE": "{ca_dir}", "SSL_CERT_DIR": "{ca_dir}"}, False),
        # httpx ignores an SSL_CERT_FILE that is not a file, as requests ignores it anyway
        ("https://example.com", {"SSL_CERT_FILE": "/no/such/ca.pem"}, False),
        ("http://example.com", {"SSL_CERT_FILE": "{ca}"}, False),
        # httpx cannot build a client that loads no certificates, requests does not need one
        ("http://example.com", {"SSL_CERT_FILE": "{no_ca}"}, True),
        ("https://10.1.2.3", {"HTTPS_PROXY": _PROXY, "NO_PROXY": "10.0.0.0/8"}, True),
        ("https://192.168.1.5", {"HTTPS_PROXY": _PROXY, "NO_PROXY": "10.0.0.0/8"}, False),
        ("https://10.1.2.3", {"NO_PROXY": "10.0.0.0/8"}, False),
        # both libraries go direct: the host name or the address itself is listed
        ("https://sly.corp.local", {"HTTPS_PROXY": _PROXY, "NO_PROXY": "10.0.0.0/8,.corp.local"}, False),
        ("https://10.1.2.3", {"HTTPS_PROXY": _PROXY, "NO_PROXY": "10.0.0.0/8,10.1.2.3"}, False),
        # requests also exempts the domain itself, httpx only its subdomains
        ("https://corp.local", {"HTTPS_PROXY": _PROXY, "NO_PROXY": ".corp.local"}, True),
        ("https://corp.local", {"HTTPS_PROXY": _PROXY, "NO_PROXY": "corp.local"}, False),
        ("https://other.local", {"HTTPS_PROXY": _PROXY, "NO_PROXY": ".corp.local"}, False),
        # a NO_PROXY entry httpx cannot read
        ("https://10.1.2.3", {"HTTPS_PROXY": _PROXY, "NO_PROXY": "fe80::/10"}, True),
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
    ca = tmp_path / "ca.pem"
    ca.write_bytes(Path(certifi.where()).read_bytes())
    no_ca = tmp_path / "empty.pem"
    no_ca.write_text("")
    ca_dir = tmp_path / "certs"
    ca_dir.mkdir()
    for name, value in env.items():
        monkeypatch.setenv(name, value.format(ca=ca, no_ca=no_ca, ca_dir=ca_dir))
    monkeypatch.setattr(api, "server_address", server)
    calls = []
    monkeypatch.setattr(api.file, "download", lambda *a, **kw: calls.append("sync"))

    async def download_async(*a, **kw):
        calls.append("async")

    monkeypatch.setattr(api.file, "_download_async", download_async)
    model = _serving(api, tmp_path)

    _download_in_fresh_thread(
        lambda: model._download_team_file(1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"))
    )

    assert calls == ["sync" if use_sync else "async"]


@pytest.mark.parametrize(
    "server, api_server, env",
    [
        (
            "https://example.com",
            "http://10.1.2.3/public/api",
            {"HTTPS_PROXY": _PROXY, "HTTP_PROXY": _PROXY, "NO_PROXY": "10.0.0.0/8"},
        ),
        ("http://example.com", "https://api.example.com/public/api", {"REQUESTS_CA_BUNDLE": "{ca}"}),
        # a proxy URL that cannot be read fails neither the check nor the deploy
        (
            "https://corp.local",
            "https://corp.local/public/api",
            {"HTTPS_PROXY": "http://proxy:abc", "NO_PROXY": ".corp.local"},
        ),
        (
            "https://corp.local",
            "https://corp.local/public/api",
            {"HTTPS_PROXY": "http://[::1", "NO_PROXY": ".corp.local"},
        ),
    ],
)
def test_sync_download_where_httpx_would_reach_the_api_server_differently(
    api, tmp_path, monkeypatch, server, api_server, env
):
    # the downloads request the API server, not the server address the app opens in a browser
    ca = tmp_path / "ca.pem"
    ca.write_bytes(Path(certifi.where()).read_bytes())
    for name, value in env.items():
        monkeypatch.setenv(name, value.format(ca=ca))
    monkeypatch.setattr(api, "server_address", server)
    monkeypatch.setattr(api, "_api_server_address", api_server)
    calls = []
    monkeypatch.setattr(api.file, "download", lambda *a, **kw: calls.append("sync"))
    model = _serving(api, tmp_path)

    _download_in_fresh_thread(
        lambda: model._download_team_file(1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"))
    )

    assert calls == ["sync"]


def test_ca_bundle_path_httpx_cannot_check_does_not_fail_the_deploy(api, tmp_path, monkeypatch):
    # e.g. SSL_CERT_FILE in a directory the app's user cannot enter; Python 3.14's
    # Path.is_file ignores the error, and httpx with it, so either download may be used
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / ("x" * 300)))
    calls = []
    monkeypatch.setattr(api.file, "download", lambda *a, **kw: calls.append("sync"))

    async def download_async(*a, **kw):
        calls.append("async")

    monkeypatch.setattr(api.file, "_download_async", download_async)
    model = _serving(api, tmp_path)

    _download_in_fresh_thread(
        lambda: model._download_team_file(1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"))
    )

    assert len(calls) == 1


def test_sync_download_where_requests_would_not_verify_the_certificate(
    api, tmp_path, monkeypatch
):
    # requests 2.27 takes CURL_CA_BUNDLE="" as verify="", which does not verify; httpx does
    merge = requests.Session.merge_environment_settings

    def unverified(self, *args, **kwargs):
        return {**merge(self, *args, **kwargs), "verify": ""}

    monkeypatch.setattr(requests.Session, "merge_environment_settings", unverified)
    calls = []
    monkeypatch.setattr(api.file, "download", lambda *a, **kw: calls.append("sync"))
    model = _serving(api, tmp_path)

    _download_in_fresh_thread(
        lambda: model._download_team_file(1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"))
    )

    assert calls == ["sync"]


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


@pytest.mark.parametrize(
    "proxy",
    [
        "socks5h://10.1.2.3:1080",
        "socks4://10.1.2.3:1080",
        # without socksio installed
        "socks5://10.1.2.3:1080",
    ],
)
def test_socks_proxy_falls_back_to_the_sync_download(api, tmp_path, monkeypatch, proxy):
    if proxy.startswith("socks5://"):
        try:
            import socksio  # pylint: disable=unused-import,import-outside-toplevel

            pytest.skip("socksio is installed: httpx builds a SOCKS5 client")
        except ImportError:
            pass
    monkeypatch.setenv("ALL_PROXY", proxy)
    monkeypatch.setenv("NO_PROXY", "example.com")
    api.async_httpx_client = None
    calls = []
    monkeypatch.setattr(api.file, "download", lambda *a, **kw: calls.append(a[:3]))
    model = _serving(api, tmp_path)

    _download_in_fresh_thread(
        lambda: model._download_team_file(1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"))
    )

    assert calls == [(1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"))]


@pytest.mark.skipif(not hasattr(signal, "pthread_kill"), reason="needs POSIX signals")
def test_ctrl_c_inside_a_running_loop_cancels_the_download(api, tmp_path, monkeypatch):
    seen = {"cancelled": False}

    async def download_async(*args, **kwargs):
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            seen["cancelled"] = True
            raise

    monkeypatch.setattr(api.file, "_download_async", download_async)
    model = _serving(api, tmp_path)

    async def deploy():
        model._download_team_file(1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"))

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    main = threading.main_thread().ident
    timer = threading.Timer(0.3, signal.pthread_kill, args=(main, signal.SIGINT))
    loop = asyncio.new_event_loop()
    started = time.monotonic()
    try:
        timer.start()
        with pytest.raises(KeyboardInterrupt):
            loop.run_until_complete(deploy())
    finally:
        timer.cancel()
        loop.close()
        signal.signal(signal.SIGINT, previous)

    assert time.monotonic() - started < 1.5
    assert seen["cancelled"]


def _stream(api, **kwargs):
    async def read():
        chunks = []
        async for chunk, _ in api.stream_async("file-storage.download", "POST", {}, **kwargs):
            chunks.append(chunk)
        return b"".join(chunks)

    return asyncio.run(read())


@pytest.mark.parametrize("name", ["Range", "range"])
def test_range_passed_in_headers_yields_only_the_range(api, name):
    client = _AsyncClient([None])
    api.async_httpx_client = client

    assert _stream(api, headers={name: "bytes=100-199"}) == DATA[100:200]
    assert client.ranges == ["bytes=100-199"]


def test_range_passed_in_headers_resumes_from_its_own_offset(api):
    client = _AsyncClient([50, None])
    api.async_httpx_client = client

    assert _stream(api, headers={"Range": "bytes=100-"}) == DATA[100:]
    assert client.ranges == ["bytes=100-", "bytes=150-"]


def test_range_from_byte_zero_is_sent_as_it_is(api):
    client = _AsyncClient([None])
    api.async_httpx_client = client

    assert _stream(api, range_start=0, range_end=99) == DATA[:100]
    assert client.ranges == ["bytes=0-99"]


class _SuffixRangeClient(_AsyncClient):
    """Also answers a suffix range "bytes=-<n>" with the last n bytes, as RFC 9110 reads it."""

    def stream(self, method, url, headers=None, **kwargs):
        rng = (headers or {}).get("Range") or ""
        if not rng.startswith("bytes=-"):
            return super().stream(method, url, headers=headers, **kwargs)
        self.ranges.append(rng)
        start = len(DATA) - int(rng[len("bytes=-") :])
        response = _Response(httpx.Request(method, url), {}, None)
        response.status_code = 206
        response._body = DATA[start:]
        response.headers = {
            "content-range": f"bytes {start}-{len(DATA) - 1}/{len(DATA)}",
            "content-length": str(len(DATA) - start),
        }
        return _Ctx(response)


def test_range_end_without_range_start_starts_at_byte_zero(api):
    client = _SuffixRangeClient([None])
    api.async_httpx_client = client

    assert _stream(api, range_end=1023, retries=1) == DATA[:1024]
    assert client.ranges == ["bytes=0-1023"]


def test_closed_range_answered_from_an_earlier_offset_is_placed_by_content_range(api):
    # 206 "bytes 0-16383/16384" with the whole body to a request for bytes 1000-1999
    api.async_httpx_client = _AsyncClient([None], range_shift=-(10**9))

    assert _stream(api, range_start=1000, range_end=1999) == DATA[1000:2000]


@pytest.mark.parametrize("honour_range", [True, False])
def test_range_whose_end_falls_next_to_a_chunk_boundary_keeps_its_last_byte(api, honour_range):
    # the second chunk ends at byte 199, right before range_end
    api.async_httpx_client = _AsyncClient([None], honour_range=honour_range)

    assert _stream(api, range_start=0, range_end=200, chunk_size=100) == DATA[:201]


def test_complete_download_whose_stream_is_cut_at_the_end_is_not_resumed(api, tmp_path):
    client = _AsyncClient([len(DATA)])
    api.async_httpx_client = client
    model = _serving(api, tmp_path)

    _download_in_fresh_thread(
        lambda: model._download_team_file(
            1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"), file_info=_FileInfo()
        )
    )

    assert (tmp_path / "ckpt.pt").read_bytes() == DATA
    assert client.ranges == [None]


def test_complete_chunked_download_answered_416_to_its_resume_finishes(api, tmp_path):
    # no Content-Length, so only the 416 "bytes */<size>" tells that every byte arrived
    client = _AsyncClient([len(DATA)], content_length=False)
    api.async_httpx_client = client
    model = _serving(api, tmp_path)

    _download_in_fresh_thread(
        lambda: model._download_team_file(
            1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"), file_info=_FileInfo()
        )
    )

    assert (tmp_path / "ckpt.pt").read_bytes() == DATA
    assert client.ranges == [None, f"bytes={len(DATA)}-"]


class _Answers416(_AsyncClient):
    """Drops the first stream after ``cut`` bytes and answers every resume with a 416."""

    def __init__(self, cut, headers_416):
        super().__init__([cut], content_length=False)
        self.headers_416 = headers_416

    def stream(self, method, url, headers=None, **kwargs):
        if not self.ranges:
            return super().stream(method, url, headers=headers, **kwargs)
        self.ranges.append((headers or {}).get("Range"))
        request = httpx.Request(method, url)
        return _Ctx(httpx.Response(416, headers=self.headers_416, content=b"", request=request))


@pytest.mark.parametrize(
    "headers_416",
    [
        {},
        {"content-range": f"bytes */{len(DATA)}"},
        {"content-range": "bytes */4999"},
    ],
)
def test_416_to_the_resume_of_a_partial_download_fails_it(api, headers_416):
    # only a 416 whose size is exactly the bytes already received ends the download
    client = _Answers416(5000, headers_416)
    api.async_httpx_client = client

    with pytest.raises(httpx.HTTPStatusError, match="416"):
        _stream(api, retries=2)
    assert client.ranges == [None, "bytes=5000-"]


def test_stream_that_progresses_a_byte_at_a_time_stops_at_the_ceiling(api):
    client = _AsyncClient([1])
    api.async_httpx_client = client

    with pytest.raises(httpx.RequestError, match="Retry limit exceeded"):
        _stream(api, retries=3)
    assert len(client.ranges) == 300


def test_backoff_does_not_grow_while_the_download_progresses(api, monkeypatch):
    sleeps = []

    async def record(*args, **kwargs):
        sleeps.append(kwargs["sleep_sec"])

    # the module is shadowed by the attribute supervisely.api.api
    monkeypatch.setitem(Api.stream_async.__globals__, "process_requests_exception_async", record)
    api.retry_sleep_sec = 1
    api.async_httpx_client = _AsyncClient([1000] * 16 + [None])

    assert _stream(api) == DATA
    assert sleeps == [1] * 16


def test_upload_cut_every_time_counts_each_attempt(api):
    client = _AsyncClient([100])
    api.async_httpx_client = client

    async def upload():
        async for _ in api.stream_async("file-storage.upload", "POST", b"body", retries=4):
            pass

    with pytest.raises(httpx.RequestError, match="Retry limit exceeded"):
        asyncio.run(upload())
    assert client.ranges == [None] * 4


def test_size_mismatch_with_progress_fails_the_deploy(api, tmp_path, monkeypatch):
    class _BiggerInTeamFiles(_FileInfo):
        sizeb = len(DATA) + 1

    monkeypatch.setattr(api.file, "get_info_by_path", lambda team_id, path: _BiggerInTeamFiles())
    api.async_httpx_client = _AsyncClient([None])
    model = _serving(api, tmp_path)

    with pytest.raises(RuntimeError, match="does not match the file in Team Files"):
        _download_in_fresh_thread(
            lambda: Inference._download_custom_model(model, {"checkpoint": "/models/ckpt.pt"}, True)
        )
    assert not (tmp_path / "ckpt.pt").exists()


def _fallback_params(tmp_path):
    return {
        "model_files": {"checkpoint": str(tmp_path / "best.engine")},
        "model_info": {"artifacts_dir": "/experiments/1_model", "checkpoints": ["best.pth"]},
    }


@pytest.mark.parametrize("gui", [True, False])
def test_tensorrt_fallback_checks_the_file_against_team_files(api, tmp_path, monkeypatch, gui):
    class _BiggerInTeamFiles(_FileInfo):
        sizeb = len(DATA) + 1

    monkeypatch.setattr(api.file, "get_info_by_path", lambda team_id, path: _BiggerInTeamFiles())
    api.async_httpx_client = _AsyncClient([None])
    model = _serving(api, tmp_path, gui=gui)

    with pytest.raises(RuntimeError, match="does not match the file in Team Files"):
        _download_in_fresh_thread(
            lambda: Inference._fallback_download_custom_model_pt(model, _fallback_params(tmp_path))
        )


def test_headless_tensorrt_fallback_resumes(api, tmp_path):
    client = _AsyncClient([7000, None])
    model = _serving(api, tmp_path, gui=False)

    def deploy():
        api.async_httpx_client = client
        return Inference._fallback_download_custom_model_pt(model, _fallback_params(tmp_path))

    assert _download_in_fresh_thread(deploy) == str(tmp_path / "best.pth")
    assert (tmp_path / "best.pth").read_bytes() == DATA
    assert client.ranges == [None, "bytes=7000-"]


def test_range_in_headers_is_replaced_by_range_start(api):
    client = _AsyncClient([None])
    sent = []
    stream = client.stream

    def record(method, url, headers=None, **kwargs):
        sent.append({k: v for k, v in (headers or {}).items() if k.lower() == "range"})
        return stream(method, url, headers=headers, **kwargs)

    client.stream = record
    api.async_httpx_client = client

    assert _stream(api, headers={"range": "bytes=100-"}, range_start=50) == DATA[50:]
    assert sent == [{"Range": "bytes=50-"}]


def test_range_unit_in_headers_is_case_insensitive(api):
    client = _AsyncClient([20, None])
    api.async_httpx_client = client

    assert _stream(api, headers={"Range": "BYTES=100-199"}) == DATA[100:200]
    assert client.ranges == ["bytes=100-199", "bytes=120-199"]


def test_range_that_cannot_be_placed_is_sent_as_it_is(api):
    client = _AsyncClient([None])
    api.async_httpx_client = client

    assert _stream(api, headers={"Range": "bytes=0-9,20-29"}) == DATA
    assert client.ranges == ["bytes=0-9,20-29"]


def test_range_that_cannot_be_placed_is_not_resumed(api):
    client = _AsyncClient([20, None])
    api.async_httpx_client = client

    with pytest.raises(httpx.RequestError, match="Cannot resume Range"):
        _stream(api, headers={"Range": "bytes=0-9,20-29"})
    assert client.ranges == ["bytes=0-9,20-29"]


def test_tasks_left_on_the_download_loop_are_cancelled(api):
    # e.g. the graceful close of an HTTP client replaced after a cut
    left = {"cancelled": False}

    async def background():
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            left["cancelled"] = True
            raise

    async def download():
        asyncio.ensure_future(background())
        await asyncio.sleep(0)

    started = time.monotonic()
    _download_in_fresh_thread(lambda: Inference._run_in_another_thread(download()))

    assert time.monotonic() - started < 5
    assert left["cancelled"]


@pytest.mark.skipif(not hasattr(signal, "pthread_kill"), reason="needs POSIX signals")
@pytest.mark.skipif(not hasattr(asyncio, "Runner"), reason="asyncio.run handles SIGINT from 3.11")
def test_ctrl_c_under_asyncio_run_cancels_the_download(api, tmp_path, monkeypatch):
    # asyncio.run answers the first Ctrl+C by cancelling its main task instead of raising
    seen = {"cancelled": False}

    async def download_async(*args, **kwargs):
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            seen["cancelled"] = True
            raise

    monkeypatch.setattr(api.file, "_download_async", download_async)
    model = _serving(api, tmp_path)

    async def deploy():
        model._download_team_file(1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"))

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    main = threading.main_thread().ident
    timer = threading.Timer(0.3, signal.pthread_kill, args=(main, signal.SIGINT))
    started = time.monotonic()
    try:
        timer.start()
        with pytest.raises(KeyboardInterrupt):
            asyncio.run(deploy())
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, previous)

    assert time.monotonic() - started < 1.5
    assert seen["cancelled"]


@pytest.mark.skipif(not hasattr(signal, "pthread_kill"), reason="needs POSIX signals")
def test_ctrl_c_before_the_download_task_exists_does_not_start_it(monkeypatch):
    started = {"download": False}

    async def download():
        started["download"] = True
        await asyncio.sleep(5)

    new_event_loop = asyncio.new_event_loop

    def slow_new_event_loop():
        # Ctrl+C arrives while the worker thread is still creating its loop
        time.sleep(0.6)
        return new_event_loop()

    monkeypatch.setattr(asyncio, "new_event_loop", slow_new_event_loop)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    main = threading.main_thread().ident
    timer = threading.Timer(0.2, signal.pthread_kill, args=(main, signal.SIGINT))
    started_at = time.monotonic()
    try:
        timer.start()
        with pytest.raises(KeyboardInterrupt):
            Inference._run_in_another_thread(download())
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, previous)

    assert time.monotonic() - started_at < 2
    assert not started["download"]


def test_download_in_another_thread_without_a_running_loop_completes():
    async def download():
        await asyncio.sleep(0.5)
        return "done"

    _download_in_fresh_thread(lambda: Inference._run_in_another_thread(download()))


@pytest.mark.skipif(not hasattr(asyncio, "Runner"), reason="Task.cancelling is 3.11+")
def test_cancellation_the_caller_already_handled_does_not_cancel_the_download():
    async def download():
        await asyncio.sleep(0.5)

    async def caller():
        me = asyncio.current_task()
        asyncio.get_running_loop().call_soon(me.cancel)
        try:
            await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass  # swallowed without uncancel(), as older code does
        Inference._run_in_another_thread(download())

    _download_in_fresh_thread(lambda: asyncio.run(caller()))


def test_failed_cleanup_of_the_download_loop_does_not_hide_the_download_error():
    async def stops_the_loop():
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            asyncio.get_running_loop().stop()
            raise

    async def download():
        asyncio.ensure_future(stops_the_loop())
        await asyncio.sleep(0)
        raise ValueError("download failed")

    with pytest.raises(ValueError, match="download failed"):
        _download_in_fresh_thread(lambda: Inference._run_in_another_thread(download()))


def _agent_copy(api, monkeypatch, data):
    def download(team_id, remote_path, local_path, progress_cb=None):
        with open(local_path, "wb") as f:
            f.write(data)

    monkeypatch.setattr(api.file, "download", download)


@pytest.mark.parametrize(
    "agent_hash", [None, "d41d8cd98f00b204e9800998ecf8427e", _sha256(b"hashed by the agent")]
)
def test_agent_file_is_checked_by_its_size_only(api, tmp_path, monkeypatch, agent_hash):
    # an agent reports its own hash, which a valid file need not match
    class _AgentFile(_FileInfo):
        hash = agent_hash

    _agent_copy(api, monkeypatch, DATA)
    model = _serving(api, tmp_path)

    model._download_team_file(
        1, "agent://5/models/ckpt.pt", str(tmp_path / "ckpt.pt"), file_info=_AgentFile()
    )

    assert (tmp_path / "ckpt.pt").read_bytes() == DATA


def test_agent_file_of_another_size_fails_the_deploy(api, tmp_path, monkeypatch):
    _agent_copy(api, monkeypatch, DATA[:-1])
    model = _serving(api, tmp_path)

    with pytest.raises(RuntimeError, match="size"):
        model._download_team_file(
            1, "agent://5/models/ckpt.pt", str(tmp_path / "ckpt.pt"), file_info=_FileInfo()
        )
    assert not (tmp_path / "ckpt.pt").exists()


@pytest.mark.parametrize(
    "storage_hash",
    [
        "d41d8cd98f00b204e9800998ecf8427e",  # an S3 ETag
        base64.b64encode(hashlib.md5(DATA).digest()).decode("utf-8"),  # Content-MD5
        "not a hash at all, but 44 characters long!!!",
    ],
)
def test_hash_in_another_format_does_not_fail_the_deploy(api, tmp_path, storage_hash):
    class _StorageFile(_FileInfo):
        hash = storage_hash

    api.async_httpx_client = _AsyncClient([5000, None])
    model = _serving(api, tmp_path)

    _download_in_fresh_thread(
        lambda: model._download_team_file(
            1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"), file_info=_StorageFile()
        )
    )

    assert (tmp_path / "ckpt.pt").read_bytes() == DATA


def test_checkpoint_is_hashed_once(api, tmp_path, monkeypatch):
    import supervisely.api.file_api as file_api_module
    import supervisely.io.fs as sly_fs

    hashed = []
    get_file_hash, get_file_hash_async = sly_fs.get_file_hash, file_api_module.get_file_hash_async

    def counted_hash(path):
        hashed.append(path)
        return get_file_hash(path)

    async def counted_hash_async(path):
        hashed.append(path)
        return await get_file_hash_async(path)

    monkeypatch.setattr(sly_fs, "get_file_hash", counted_hash)
    monkeypatch.setattr(file_api_module, "get_file_hash_async", counted_hash_async)
    # the server sends its checksum with the whole file
    api.async_httpx_client = _AsyncClient([None], checksum=_sha256(DATA))
    model = _serving(api, tmp_path)

    _download_in_fresh_thread(
        lambda: Inference._download_custom_model(model, {"checkpoint": "/models/ckpt.pt"}, True)
    )

    assert (tmp_path / "ckpt.pt").read_bytes() == DATA
    assert len(hashed) == 1


def test_server_checksum_is_checked_without_a_usable_team_files_hash(api, tmp_path):
    class _NoHash(_FileInfo):
        hash = None

    api.async_httpx_client = _AsyncClient([None], checksum=_sha256(b"other content"))
    model = _serving(api, tmp_path)

    with pytest.raises(RuntimeError, match="does not match the expected hash"):
        _download_in_fresh_thread(
            lambda: model._download_team_file(
                1, "/models/ckpt.pt", str(tmp_path / "ckpt.pt"), file_info=_NoHash()
            )
        )
    assert not (tmp_path / "ckpt.pt").exists()
