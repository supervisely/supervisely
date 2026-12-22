"""VideoApi.upload_paths waits for video metadata the server computes in the background.

Offline tests: no server, import storage and the upload calls are mocked.
"""

from unittest import mock

import pytest

from supervisely.api.video import video_api
from supervisely.api.video.video_api import VideoApi

PENDING = {"awaitsBackgroundProcessing": True, "mime": "video/mp4", "size": 10}
READY = {"mime": "video/mp4", "size": 10, "streams": [{"index": 0, "codecType": "video"}]}
NO_VIDEO = {"mime": "audio/mp4", "size": 10}
SKIPPED = {"metadataSkipped": "the file has no video or audio track", "mime": "video/mp4"}
FAILED = {"mime": "video/mp4", "size": 10, "metadataFailed": "api answered 503"}


class _Clock:
    """Fake monotonic clock that only moves when the code sleeps."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock():
    c = _Clock()
    with mock.patch("time.monotonic", c.monotonic), mock.patch("time.sleep", c.sleep):
        yield c


def _video_api(meta_sequences):
    """VideoApi whose import storage returns, per hash, the next meta of its sequence.

    The last meta of a sequence repeats once the sequence is exhausted.
    """
    calls = []
    seqs = {h: list(seq) for h, seq in meta_sequences.items()}

    def get_meta_by_hashes(hashes):
        calls.append(list(hashes))
        res = []
        for h in hashes:
            meta = seqs[h].pop(0) if len(seqs[h]) > 1 else seqs[h][0]
            res.append({"hash": h, "meta": meta})
        return res

    api = mock.MagicMock()
    api.import_storage.get_meta_by_hashes.side_effect = get_meta_by_hashes
    vapi = VideoApi.__new__(VideoApi)
    vapi._api = api
    return vapi, calls


def _upload(vapi, names, hashes):
    by_path = dict(zip(names, hashes))
    with mock.patch.object(
        video_api, "get_file_hash_chunked", side_effect=lambda p: by_path[p]
    ), mock.patch.object(vapi, "_upload_data_bulk"), mock.patch.object(
        vapi, "get_free_names", side_effect=lambda ds, n: n
    ), mock.patch.object(
        vapi, "upload_hash", side_effect=lambda ds, name, h, idx, meta: name
    ), mock.patch.object(
        video_api.logger, "warning"
    ) as warning:
        res = vapi.upload_paths(1, names, names)
    return res, [c.args[0] for c in warning.call_args_list]


def test_ready_meta_is_not_polled(clock):
    vapi, calls = _video_api({"h1": [READY]})
    res, warnings = _upload(vapi, ["a.mp4"], ["h1"])
    assert res == ["a.mp4"]
    assert warnings == []
    assert calls == [["h1"]]
    assert clock.sleeps == []


def test_waits_for_pending_meta_and_polls_only_pending_hashes(clock):
    vapi, calls = _video_api({"h1": [READY], "h2": [PENDING, PENDING, READY]})
    res, warnings = _upload(vapi, ["a.mp4", "b.mp4"], ["h1", "h2"])
    assert sorted(res) == ["a.mp4", "b.mp4"]
    assert warnings == []
    assert sorted(calls[0]) == ["h1", "h2"]
    assert calls[1:] == [["h2"], ["h2"]]
    assert clock.sleeps == [0.5, 1.0]


def test_same_file_twice_is_uploaded_twice_after_wait(clock):
    vapi, _ = _video_api({"h1": [PENDING, READY]})
    res, warnings = _upload(vapi, ["a.mp4", "b.mp4"], ["h1", "h1"])
    assert res == ["a.mp4", "b.mp4"]
    assert warnings == []


def test_backoff_is_capped_and_wait_is_bounded(clock):
    vapi, calls = _video_api({"h1": [READY], "h2": [PENDING]})
    res, warnings = _upload(vapi, ["a.mp4", "b.mp4"], ["h1", "h2"])
    assert res == ["a.mp4"]
    assert max(clock.sleeps) == 5
    assert clock.now == pytest.approx(120)
    assert len(warnings) == 1
    assert "File skipped b.mp4" in warnings[0]
    assert "was not ready on the server" in warnings[0]
    assert "KeyError" not in warnings[0]


@pytest.mark.parametrize(
    "meta, expected",
    [
        (SKIPPED, "the file has no video or audio track"),
        (FAILED, "api answered 503"),
        (NO_VIDEO, "the server returned no video streams (mime: audio/mp4)"),
    ],
)
def test_meta_without_streams_that_is_not_pending_fails_at_once(clock, meta, expected):
    vapi, calls = _video_api({"h1": [meta]})
    res, warnings = _upload(vapi, ["a.mp4"], ["h1"])
    assert res == []
    assert calls == [["h1"]]
    assert clock.sleeps == []
    assert len(warnings) == 1
    assert expected in warnings[0]
    assert "KeyError" not in warnings[0]


def test_pending_meta_that_ends_without_streams_reports_server_reason(clock):
    vapi, calls = _video_api({"h1": [READY], "h2": [PENDING, SKIPPED]})
    res, warnings = _upload(vapi, ["a.mp4", "b.mp4"], ["h1", "h2"])
    assert res == ["a.mp4"]
    assert calls[1:] == [["h2"]]
    assert clock.sleeps == [0.5]
    assert len(warnings) == 1
    assert "File skipped b.mp4" in warnings[0]
    assert "the file has no video or audio track" in warnings[0]


def test_poll_error_stops_wait_and_keeps_ready_videos(clock):
    vapi, calls = _video_api({"h1": [READY], "h2": [PENDING]})
    first_poll = vapi._api.import_storage.get_meta_by_hashes.side_effect

    def fail_on_repoll(hashes):
        if len(calls) > 0:
            raise RuntimeError("server down")
        return first_poll(hashes)

    vapi._api.import_storage.get_meta_by_hashes.side_effect = fail_on_repoll
    res, warnings = _upload(vapi, ["a.mp4", "b.mp4"], ["h1", "h2"])
    assert res == ["a.mp4"]
    assert len(clock.sleeps) == 1
    assert "Stopped waiting for video metadata" in warnings[0]
    assert "server down" in warnings[0]
    assert "File skipped b.mp4" in warnings[1]
    assert "was not ready on the server" in warnings[1]


def test_file_without_video_streams_is_reported(clock):
    audio = {"mime": "audio/mp4", "size": 10, "streams": [{"index": 0, "codecType": "audio"}]}
    vapi, _ = _video_api({"h1": [audio]})
    res, warnings = _upload(vapi, ["a.mp4"], ["h1"])
    assert res == []
    assert len(warnings) == 1
    assert "File skipped a.mp4" in warnings[0]
    assert "no video streams in the file (mime: audio/mp4)" in warnings[0]


def test_flag_with_streams_is_ready(clock):
    vapi, calls = _video_api({"h1": [dict(READY, awaitsBackgroundProcessing=True)]})
    res, warnings = _upload(vapi, ["a.mp4"], ["h1"])
    assert res == ["a.mp4"]
    assert calls == [["h1"]]
    assert clock.sleeps == []


def test_upload_path_raises_clear_error_when_video_is_skipped(clock):
    vapi, _ = _video_api({"h1": [NO_VIDEO]})
    with mock.patch.object(
        video_api, "get_file_hash_chunked", return_value="h1"
    ), mock.patch.object(vapi, "_upload_data_bulk"), mock.patch.object(
        vapi, "get_free_names", side_effect=lambda ds, n: n
    ), mock.patch.object(
        video_api.logger, "warning"
    ):
        with pytest.raises(RuntimeError, match="'a.mp4' was not uploaded"):
            vapi.upload_path(1, "a.mp4", "a.mp4")
