"""ImportManager downloads a remote input folder one request per file, not as one archive."""

import asyncio
import os
import signal
import threading
import time
from types import SimpleNamespace

import pytest

from supervisely._utils import run_coroutine
from supervisely.convert.converter import ImportManager


class FakeStorage:
    """Team Files / cloud storage with a fixed listing; downloads write each file's path as its content.

    Listed as the server lists recursively: every entry as a file, a cloud folder marker as a
    key ending in "/", and no folder entries for Team Files.
    """

    def __init__(self, entries, fail=None, slow=0, short=None, slow_cancel=0):
        # remote path -> size; a file's size is that of the content it is downloaded with
        pairs = entries.items() if isinstance(entries, dict) else ((p, None) for p in entries)
        self.entries = {p: len(p.encode()) if size is None else size for p, size in pairs}
        self.fail = fail  # remote path whose download fails at once
        self.slow = slow  # seconds every other download takes
        self.short = short  # remote path written one byte short, as a resumed stream can be
        self.slow_cancel = slow_cancel  # seconds a cancelled download takes to stop
        self.archive_downloads = []
        self.downloads = []
        self.list_calls = 0
        self.size_calls = 0

    def is_on_agent(self, path):
        return path.startswith("agent://")

    def get_directory_size(self, team_id, path):
        self.size_calls += 1
        return sum(self.entries.values())

    def list(self, team_id, path, **kwargs):
        assert path.endswith("/")
        self.list_calls += 1
        return [
            SimpleNamespace(path=p, is_dir=False, sizeb=size) for p, size in self.entries.items()
        ]

    def download_directory(self, team_id, remote_path, local_save_path, progress_cb=None):
        self.archive_downloads.append(remote_path)
        os.makedirs(local_save_path, exist_ok=True)

    async def download_async(self, team_id, remote_path, local_save_path, progress_cb=None, **kw):
        self.downloads.append(remote_path)
        if remote_path == self.fail:
            raise ConnectionError(f"download of {remote_path} failed")
        try:
            await asyncio.sleep(self.slow)
        except asyncio.CancelledError:
            await asyncio.sleep(self.slow_cancel)
            raise
        os.makedirs(os.path.dirname(local_save_path), exist_ok=True)
        with open(local_save_path, "w") as f:
            f.write(remote_path[:-1] if remote_path == self.short else remote_path)
        if progress_cb is not None:
            progress_cb(self.entries[remote_path])


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setenv("SLY_APP_DATA_DIR", str(tmp_path / "app_data"))

    def make(entries, **kwargs):
        im = ImportManager.__new__(ImportManager)
        im._team_id = 1
        im._api = SimpleNamespace(storage=FakeStorage(entries, **kwargs))
        return im

    return make


def _tree(root):
    found = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames:
            found[os.path.relpath(os.path.join(dirpath, name), root) + "/"] = None
        for name in filenames:
            with open(os.path.join(dirpath, name)) as f:
                found[os.path.relpath(os.path.join(dirpath, name), root)] = f.read()
    return found


TEAM_FILES = [
    "/import/photos/a.jpg",
    "/import/photos/batch 1/b.jpg",
    "/import/photos/batch 2/ünïcode/c.jpg",
]


@pytest.mark.parametrize("remote", ["/import/photos/", "/import/photos"])
def test_team_files_folder_is_downloaded_file_by_file(manager, remote):
    im = manager(TEAM_FILES)
    local = im._download_input_data(remote, is_dir=True)

    storage = im._api.storage
    assert storage.archive_downloads == []
    assert sorted(storage.downloads) == sorted(TEAM_FILES)
    assert os.path.basename(local) == "photos"
    assert _tree(local) == {
        "a.jpg": "/import/photos/a.jpg",
        "batch 1/": None,
        "batch 1/b.jpg": "/import/photos/batch 1/b.jpg",
        "batch 2/": None,
        "batch 2/ünïcode/": None,
        "batch 2/ünïcode/c.jpg": "/import/photos/batch 2/ünïcode/c.jpg",
    }


def test_folder_is_listed_once_for_its_files_and_progress_total(manager, monkeypatch):
    im = manager(TEAM_FILES + ["/import/photos/marker/"])
    totals, done = [], []
    fake_progress = (SimpleNamespace(close=lambda: None), done.append)
    monkeypatch.setattr(
        ImportManager, "_get_progress", lambda self, total, *a, **k: totals.append(total) or fake_progress
    )
    im._download_input_data("/import/photos/", is_dir=True)

    storage = im._api.storage
    assert (storage.list_calls, storage.size_calls) == (1, 0)
    assert totals == [sum(len(p.encode()) for p in TEAM_FILES)] == [sum(done)]


def test_cloud_storage_folder_is_downloaded_file_by_file(manager):
    im = manager(["s3://bucket/data/x.png", "s3://bucket/data/sub/y.png"])
    local = im._download_input_data("s3://bucket/data/", is_dir=True)

    assert im._api.storage.archive_downloads == []
    assert _tree(local) == {
        "x.png": "s3://bucket/data/x.png",
        "sub/": None,
        "sub/y.png": "s3://bucket/data/sub/y.png",
    }


def test_agent_folder_keeps_the_directory_download(manager):
    im = manager(["agent://7/data/x.png"])
    im._download_input_data("agent://7/data/", is_dir=True)

    assert im._api.storage.archive_downloads == ["agent://7/data/"]
    assert im._api.storage.downloads == []


def test_empty_folder_gives_an_empty_local_folder(manager):
    im = manager([])
    local = im._download_input_data("/import/nothing/", is_dir=True)

    assert os.path.isdir(local)
    assert _tree(local) == {}


def test_cloud_folder_markers_are_folders(manager):
    """Markers of the folder itself, of an empty folder and of one with content (it may have
    bytes of its own) become folders, never files."""
    im = manager(
        {
            "s3://bucket/data/": 0,
            "s3://bucket/data/ann/": 0,
            "s3://bucket/data/ann/x.json": None,
            "s3://bucket/data/empty/": 0,
            "s3://bucket/data/tmp/": 3165837,
        }
    )
    local = im._download_input_data("s3://bucket/data", is_dir=True)

    assert im._api.storage.downloads == ["s3://bucket/data/ann/x.json"]
    assert _tree(local) == {
        "ann/": None,
        "ann/x.json": "s3://bucket/data/ann/x.json",
        "empty/": None,
        "tmp/": None,
    }


def test_cloud_key_with_doubled_slash_stays_in_the_folder(manager):
    im = manager(["s3://bucket/data//x.png", "s3://bucket/data/sub//y.png"])
    local = im._download_input_data("s3://bucket/data/", is_dir=True)

    assert _tree(local) == {
        "x.png": "s3://bucket/data//x.png",
        "sub/": None,
        "sub/y.png": "s3://bucket/data/sub//y.png",
    }


def test_two_keys_for_one_local_path_download_once(manager):
    im = manager(["s3://bucket/data/x.png", "s3://bucket/data//x.png"])
    local = im._download_input_data("s3://bucket/data/", is_dir=True)

    assert im._api.storage.downloads == ["s3://bucket/data/x.png"]
    assert _tree(local) == {"x.png": "s3://bucket/data/x.png"}


@pytest.mark.parametrize(
    "path", ["/import/photos-2/a.jpg", "/import/photos/../escape.jpg", "/import/photos/a/../../b.jpg"]
)
def test_listing_outside_the_folder_is_refused(manager, tmp_path, path):
    im = manager([path])

    with pytest.raises(RuntimeError, match="outside of it"):
        im._download_input_data("/import/photos/", is_dir=True)
    assert not (tmp_path / "app_data" / "escape.jpg").exists()
    assert not (tmp_path / "app_data" / "b.jpg").exists()


def test_download_from_inside_a_running_event_loop(manager):
    """As from a notebook cell or an async handler: a loop is running in the calling thread."""
    im = manager(TEAM_FILES)
    found = []

    async def handler():
        found.append(_tree(im._download_input_data("/import/photos/", is_dir=True)))

    thread = threading.Thread(target=asyncio.run, args=(handler(),), daemon=True)
    thread.start()
    thread.join(timeout=10)

    assert not thread.is_alive(), "the download waits for the loop of its own thread"
    assert [path for path, content in found[0].items() if content] == [
        "a.jpg",
        "batch 1/b.jpg",
        "batch 2/ünïcode/c.jpg",
    ]


def test_a_file_that_comes_back_short_fails_the_download(manager):
    im = manager(TEAM_FILES, short=TEAM_FILES[2])

    with pytest.raises(RuntimeError, match="ünïcode/c.jpg' has 37 bytes of 38: the connection broke"):
        im._download_input_data("/import/photos/", is_dir=True)


@pytest.mark.parametrize("inside_a_loop", [False, True])
def test_an_interrupt_stops_the_downloads(manager, tmp_path, inside_a_loop):
    """Ctrl-C reaches the caller at once, and no file is written after it."""
    im = manager(TEAM_FILES, slow=2)

    def download():
        im._download_input_data("/import/photos/", is_dir=True)

    async def handler():
        download()

    timer = threading.Timer(0.3, os.kill, args=(os.getpid(), signal.SIGINT))
    started = time.monotonic()
    timer.start()
    with pytest.raises(KeyboardInterrupt):
        if inside_a_loop:  # as a notebook kernel runs a cell
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(handler())
            finally:
                loop.close()
        else:
            download()
    assert time.monotonic() - started < 1.5
    time.sleep(2.5)
    run_coroutine(asyncio.sleep(0.1))
    assert [name for _, _, names in os.walk(tmp_path / "app_data") for name in names] == []


def test_a_second_interrupt_while_cancelling_is_still_an_interrupt(manager):
    im = manager(TEAM_FILES, slow=5, slow_cancel=1)
    for delay in (0.3, 0.6):
        threading.Timer(delay, os.kill, args=(os.getpid(), signal.SIGINT)).start()

    with pytest.raises(KeyboardInterrupt):
        im._download_input_data("/import/photos/", is_dir=True)
    time.sleep(1.5)


def test_a_failure_cancels_the_downloads_still_running(manager, tmp_path):
    """The import fails, and no other file is written after it, even when the loop runs again."""
    im = manager(TEAM_FILES, fail=TEAM_FILES[1], slow=0.3)

    with pytest.raises(ConnectionError, match="batch 1/b.jpg"):
        im._download_input_data("/import/photos/", is_dir=True)
    run_coroutine(asyncio.sleep(0.6))
    assert [name for _, _, names in os.walk(tmp_path / "app_data") for name in names] == []
