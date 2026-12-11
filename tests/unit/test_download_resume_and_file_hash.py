"""Resumed downloads and file hashes.

A download that failed mid-stream resumed one byte too far (``Range: bytes=<streamed + 1>-``), so
a file resumed once came out one byte short. After a second failure the offset was counted from
the latest attempt only, so the file came out with bytes repeated. And ``get_file_hash`` /
``get_file_hash_async``, which check every downloaded file, read the whole file into memory, so
a multi-gigabyte download was killed for memory right after it finished.
"""

import asyncio
import base64
import builtins
import hashlib
import time

import httpx
import pytest

import supervisely.io.fs as sly_fs
from supervisely.api.api import Api

DATA = bytes(range(256)) * 4  # 1024 bytes


def _sha256_b64(data):
    return base64.b64encode(hashlib.sha256(data).digest()).decode("utf-8")


def _range(headers):
    rng = headers.get("Range")
    if rng is None:
        return 0, None
    start, end = rng.split("=", 1)[1].split("-", 1)
    return int(start), int(end) if end else None


class _Response:
    """Serves DATA from the requested Range, failing after ``fail_after`` bytes if set."""

    def __init__(self, request, headers, fail_after):
        start, end = _range(headers)
        self.request = request
        self.status_code = 206 if "Range" in headers else 200
        self._body = DATA[start:] if end is None else DATA[start : end + 1]
        self.headers = {"content-length": str(len(self._body))}
        self._fail_after = fail_after

    def _chunks(self, chunk_size):
        body = self._body if self._fail_after is None else self._body[: self._fail_after]
        for i in range(0, len(body), chunk_size):
            yield body[i : i + chunk_size]
        if self._fail_after is not None:
            raise httpx.ReadError("connection reset")

    def iter_raw(self, chunk_size):
        yield from self._chunks(chunk_size)

    async def aiter_raw(self, chunk_size):
        for chunk in self._chunks(chunk_size):
            yield chunk


class _Client:
    """Each attempt streams ``fail_after[i]`` bytes and drops; ``None`` streams to the end."""

    def __init__(self, fail_after):
        self.fail_after = fail_after
        self.ranges = []

    def _response(self, method, url, headers):
        headers = dict(headers or {})
        self.ranges.append(headers.get("Range"))
        attempt = len(self.ranges) - 1
        fail_after = self.fail_after[min(attempt, len(self.fail_after) - 1)]
        return _Response(httpx.Request(method, url), headers, fail_after)

    def stream(self, method, url, headers=None, **kwargs):
        return _SyncCtx(self._response(method, url, headers))


class _AsyncClient(_Client):
    def stream(self, method, url, headers=None, **kwargs):
        return _AsyncCtx(self._response(method, url, headers))


class _SyncCtx:
    def __init__(self, resp):
        self.resp = resp

    def __enter__(self):
        return self.resp

    def __exit__(self, *exc):
        return False


class _AsyncCtx(_SyncCtx):
    async def __aenter__(self):
        return self.resp

    async def __aexit__(self, *exc):
        return False


@pytest.fixture
def api():
    api = Api("https://example.com", "fake-token")
    api.retry_sleep_sec = 0
    api._version_check_completed = True
    # keep the fake client: the cooldown stops _recreate_client_if_needed from replacing it
    api._last_client_recreation_time = time.time()
    api._client_recreation_cooldown = 10**9
    return api


def _stream_async(api, client, **kwargs):
    api.async_httpx_client = client

    async def consume():
        out = bytearray()
        async for chunk, _ in api.stream_async(
            "file-storage.download", "POST", data={}, chunk_size=16, **kwargs
        ):
            out.extend(chunk)
        return bytes(out)

    return asyncio.run(consume())


def _stream_sync(api, client, **kwargs):
    api.httpx_client = client
    out = bytearray()
    for chunk, _ in api.stream("file-storage.download", "POST", data={}, chunk_size=16, **kwargs):
        out.extend(chunk)
    return bytes(out)


@pytest.mark.parametrize("stream", [_stream_async, _stream_sync], ids=["async", "sync"])
def test_resume_after_one_failure_continues_at_next_byte(api, stream):
    client = (_AsyncClient if stream is _stream_async else _Client)([400, None])

    assert stream(api, client) == DATA
    assert client.ranges == [None, "bytes=400-"]


@pytest.mark.parametrize("stream", [_stream_async, _stream_sync], ids=["async", "sync"])
def test_resume_after_several_failures_counts_every_attempt(api, stream):
    client = (_AsyncClient if stream is _stream_async else _Client)([400, 300, 0, None])

    assert stream(api, client) == DATA
    assert client.ranges == [None, "bytes=400-", "bytes=700-", "bytes=700-"]


@pytest.mark.parametrize("stream", [_stream_async, _stream_sync], ids=["async", "sync"])
def test_resume_of_a_range_request_starts_from_its_offset(api, stream):
    client = (_AsyncClient if stream is _stream_async else _Client)([100, 50, None])

    assert stream(api, client, range_start=200) == DATA[200:]
    assert client.ranges == ["bytes=200-", "bytes=300-", "bytes=350-"]


@pytest.mark.parametrize("stream", [_stream_async, _stream_sync], ids=["async", "sync"])
def test_resume_of_a_closed_range_keeps_its_end(api, stream):
    client = (_AsyncClient if stream is _stream_async else _Client)([100, None])

    assert stream(api, client, range_start=200, range_end=799) == DATA[200:800]
    assert client.ranges == ["bytes=200-799", "bytes=300-799"]


@pytest.mark.parametrize("size", [0, 1, 1024 * 1024 - 1, 1024 * 1024, 3 * 1024 * 1024 + 7])
def test_file_hash_matches_whole_file_digest(tmp_path, size):
    data = (bytes(range(256)) * (size // 256 + 1))[:size]
    path = tmp_path / "f.bin"
    path.write_bytes(data)

    assert sly_fs.get_file_hash(str(path)) == _sha256_b64(data)
    assert asyncio.run(sly_fs.get_file_hash_async(str(path))) == _sha256_b64(data)


def _forbid_unbounded_read(read):
    def bounded(size=-1, *args, **kwargs):
        assert size is not None and size > 0, "file read whole into memory"
        return read(size, *args, **kwargs)

    return bounded


def test_get_file_hash_reads_in_chunks(tmp_path, monkeypatch):
    path = tmp_path / "f.bin"
    path.write_bytes(DATA * 3000)

    def guarded_open(*args, **kwargs):
        f = builtins.open(*args, **kwargs)
        f.read = _forbid_unbounded_read(f.read)
        return f

    monkeypatch.setattr(sly_fs, "open", guarded_open, raising=False)

    assert sly_fs.get_file_hash(str(path)) == _sha256_b64(DATA * 3000)


def test_get_file_hash_async_reads_in_chunks(tmp_path, monkeypatch):
    path = tmp_path / "f.bin"
    path.write_bytes(DATA * 3000)
    real_open = sly_fs.aiofiles.open

    class _Guarded:
        def __init__(self, *args, **kwargs):
            self._ctx = real_open(*args, **kwargs)

        async def __aenter__(self):
            f = await self._ctx.__aenter__()
            read = f.read

            async def bounded(size=-1):
                assert size is not None and size > 0, "file read whole into memory"
                return await read(size)

            f.read = bounded
            return f

        async def __aexit__(self, *exc):
            return await self._ctx.__aexit__(*exc)

    monkeypatch.setattr(sly_fs.aiofiles, "open", _Guarded)

    assert asyncio.run(sly_fs.get_file_hash_async(str(path))) == _sha256_b64(DATA * 3000)
