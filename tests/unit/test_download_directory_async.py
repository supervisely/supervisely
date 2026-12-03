"""FileApi.download_directory_async downloads a folder one request per file, and ImportManager
uses it for a Team Files or cloud storage input folder instead of one archive."""

import asyncio
import os
import signal
import threading
import time
from types import SimpleNamespace

import pytest

import supervisely.api.file_api as file_api
from supervisely._utils import CrossLoopSemaphore, run_coroutine
from supervisely.api.storage_api import StorageApi
from supervisely.convert.converter import ImportManager


class FakeStorage(StorageApi):
    """Team Files / cloud storage with a fixed listing; downloads write each file's path as its content.

    Listed as the server lists recursively: every entry as a file, a cloud folder marker as a
    key ending in "/", and no folder entries for Team Files. download_directory_async is the real one.
    """

    def __init__(
        self, entries, fail=None, slow=0, short=None, slow_cancel=0, list_error=None, on_write=None
    ):
        # pylint: disable=super-init-not-called
        self._api = SimpleNamespace(storage=self, get_default_semaphore=lambda: CrossLoopSemaphore(10))
        # remote path -> size; a file's size is that of the content it is downloaded with
        pairs = entries.items() if isinstance(entries, dict) else ((p, None) for p in entries)
        self.entries = {p: len(p.encode()) if size is None else size for p, size in pairs}
        self.fail = fail  # remote path whose download fails at once
        self.slow = slow  # seconds every other download takes
        self.short = short  # remote path written one byte short, as a resumed stream can be
        self.slow_cancel = slow_cancel  # seconds a cancelled download takes to stop
        self.list_error = list_error  # exception the listing raises
        self.on_write = on_write  # called with each local path before it is written
        self.archive_downloads = []
        self.directory_downloads = []
        self.downloads = []

    def is_on_agent(self, remote_path):
        return remote_path.startswith("agent://")

    def get_directory_size(self, team_id, path):
        return sum(self.entries.values())

    def list(self, team_id, path, **kwargs):
        assert path.endswith("/")
        if self.list_error is not None:
            raise self.list_error
        return [
            SimpleNamespace(path=p, is_dir=False, sizeb=size) for p, size in self.entries.items()
        ]

    def download_directory(self, team_id, remote_path, local_save_path, progress_cb=None):
        self.archive_downloads.append(remote_path)
        os.makedirs(local_save_path, exist_ok=True)

    async def download_directory_async(self, team_id, remote_path, local_save_path, **kwargs):
        self.directory_downloads.append((remote_path, kwargs))
        await super().download_directory_async(team_id, remote_path, local_save_path, **kwargs)

    async def download_async(self, team_id, remote_path, local_save_path, progress_cb=None, **kw):
        self.downloads.append(remote_path)
        if remote_path == self.fail:
            raise ConnectionError(f"download of {remote_path} failed")
        try:
            await asyncio.sleep(self.slow)
        except asyncio.CancelledError:
            # a cancelled download stops after a while, with what it had received on disk
            await asyncio.sleep(self.slow_cancel)
            os.makedirs(os.path.dirname(local_save_path), exist_ok=True)
            with open(local_save_path, "w") as f:
                f.write("partial")
            raise
        if self.on_write is not None:
            self.on_write(local_save_path)
        os.makedirs(os.path.dirname(local_save_path), exist_ok=True)
        with open(local_save_path, "w") as f:
            f.write(remote_path[:-1] if remote_path == self.short else remote_path)
        if progress_cb is not None:
            progress_cb(self.entries[remote_path])


def _download(storage, remote, local, **kwargs):
    kwargs.setdefault("show_progress", False)
    asyncio.run(storage.download_directory_async(1, remote, str(local), **kwargs))
    return str(local)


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


def _written(root):
    return [name for _, _, names in os.walk(root) for name in names]


TEAM_FILES = [
    "/import/photos/a.jpg",
    "/import/photos/batch 1/b.jpg",
    "/import/photos/batch 2/ünïcode/c.jpg",
]
TEAM_FILES_TREE = {
    "a.jpg": "/import/photos/a.jpg",
    "batch 1/": None,
    "batch 1/b.jpg": "/import/photos/batch 1/b.jpg",
    "batch 2/": None,
    "batch 2/ünïcode/": None,
    "batch 2/ünïcode/c.jpg": "/import/photos/batch 2/ünïcode/c.jpg",
}


# --- FileApi.download_directory_async -----------------------------------------------------------


@pytest.mark.parametrize("remote", ["/import/photos/", "/import/photos", "/import/photos//"])
def test_folder_is_downloaded_file_by_file(tmp_path, remote):
    storage = FakeStorage(TEAM_FILES)
    local = _download(storage, remote, tmp_path / "photos")

    assert sorted(storage.downloads) == sorted(TEAM_FILES)
    assert _tree(local) == TEAM_FILES_TREE


def test_empty_listing_creates_nothing(tmp_path):
    """An agent that cannot be reached lists as empty too: a folder left behind would look done."""
    local = _download(FakeStorage([]), "/import/nothing/", tmp_path / "nothing")

    assert not os.path.exists(local)


def test_a_failed_listing_leaves_nothing(tmp_path):
    storage = FakeStorage(TEAM_FILES, list_error=ConnectionError("listing failed"))

    with pytest.raises(ConnectionError, match="listing failed"):
        _download(storage, "/import/photos/", tmp_path / "photos")
    assert not os.path.exists(tmp_path / "photos")


def test_cloud_folder_markers_are_folders(tmp_path):
    """Markers of the folder itself, of an empty folder and of one with content (it may have
    bytes of its own) become folders, never files."""
    storage = FakeStorage(
        {
            "s3://bucket/data/": 0,
            "s3://bucket/data/ann/": 0,
            "s3://bucket/data/ann/x.json": None,
            "s3://bucket/data/empty/": 0,
            "s3://bucket/data/tmp/": 3165837,
        }
    )
    local = _download(storage, "s3://bucket/data", tmp_path / "data")

    assert storage.downloads == ["s3://bucket/data/ann/x.json"]
    assert _tree(local) == {
        "ann/": None,
        "ann/x.json": "s3://bucket/data/ann/x.json",
        "empty/": None,
        "tmp/": None,
    }


def test_cloud_key_with_doubled_slash_stays_in_the_folder(tmp_path):
    storage = FakeStorage(["s3://bucket/data//x.png", "s3://bucket/data/sub//y.png"])
    local = _download(storage, "s3://bucket/data/", tmp_path / "data")

    assert _tree(local) == {
        "x.png": "s3://bucket/data//x.png",
        "sub/": None,
        "sub/y.png": "s3://bucket/data/sub//y.png",
    }


def test_two_keys_for_one_local_path_download_once(tmp_path):
    storage = FakeStorage(["s3://bucket/data/x.png", "s3://bucket/data//x.png"])
    local = _download(storage, "s3://bucket/data/", tmp_path / "data")

    assert storage.downloads == ["s3://bucket/data/x.png"]
    assert _tree(local) == {"x.png": "s3://bucket/data/x.png"}


@pytest.mark.parametrize(
    "path", ["/import/photos-2/a.jpg", "/import/photos/../escape.jpg", "/import/photos/a/../../b.jpg"]
)
def test_listing_outside_the_folder_is_refused(tmp_path, path):
    storage = FakeStorage([path])

    with pytest.raises(RuntimeError, match="outside of it"):
        _download(storage, "/import/photos/", tmp_path / "out" / "photos")
    assert storage.downloads == []
    assert _written(tmp_path) == []
    assert not os.path.exists(tmp_path / "out" / "photos")


def test_a_file_that_comes_back_short_fails_the_download(tmp_path):
    storage = FakeStorage(TEAM_FILES, short=TEAM_FILES[2])

    with pytest.raises(RuntimeError, match="ünïcode/c.jpg' has 37 bytes, but 38 were listed"):
        _download(storage, "/import/photos/", tmp_path / "photos")
    assert not os.path.exists(tmp_path / "photos")


def test_a_failure_cancels_the_downloads_still_running(tmp_path):
    """The download fails once the others have stopped, and nothing is left after it."""
    storage = FakeStorage(TEAM_FILES, fail=TEAM_FILES[1], slow=0.3, slow_cancel=0.2)

    async def run():
        with pytest.raises(ConnectionError, match="batch 1/b.jpg"):
            await storage.download_directory_async(
                1, "/import/photos/", str(tmp_path / "photos"), show_progress=False
            )
        assert [task for task in asyncio.all_tasks() if task is not asyncio.current_task()] == []
        await asyncio.sleep(0.6)

    asyncio.run(run())
    assert _written(tmp_path) == []
    assert not os.path.exists(tmp_path / "photos")


def test_a_failure_keeps_a_folder_that_was_already_there(tmp_path):
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "keep.txt").write_text("kept")
    storage = FakeStorage(TEAM_FILES, short=TEAM_FILES[0])

    with pytest.raises(RuntimeError, match="were listed"):
        _download(storage, "/import/photos/", tmp_path / "photos")
    assert _tree(tmp_path / "photos") == {"keep.txt": "kept"}


def test_a_failure_keeps_a_file_that_was_already_there(tmp_path):
    """Kept, though a download that had started on it has overwritten it in part."""
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "a.jpg").write_text("old")
    storage = FakeStorage(TEAM_FILES, fail=TEAM_FILES[1], slow=0.3)

    with pytest.raises(ConnectionError):
        _download(storage, "/import/photos/", tmp_path / "photos")
    assert list(_tree(tmp_path / "photos")) == ["a.jpg"]


def test_a_failure_keeps_what_another_writer_put_in_the_new_folder(tmp_path):
    root = tmp_path / "photos"

    def another_writer(local):
        if local.endswith("a.jpg"):
            root.mkdir(exist_ok=True)
            (root / "theirs.txt").write_text("theirs")

    storage = FakeStorage(TEAM_FILES, short=TEAM_FILES[2], on_write=another_writer)

    with pytest.raises(RuntimeError, match="were listed"):
        _download(storage, "/import/photos/", root)
    assert _tree(root) == {"theirs.txt": "theirs"}


def test_a_failure_removes_the_parent_folders_it_created(tmp_path):
    storage = FakeStorage(TEAM_FILES, short=TEAM_FILES[0])

    with pytest.raises(RuntimeError, match="were listed"):
        _download(storage, "/import/photos/", tmp_path / "new" / "deeper" / "photos")
    assert os.listdir(tmp_path) == []


def test_a_failure_removes_the_marker_folders_it_created(tmp_path):
    """The folder's own marker is in its listing: the folder is still this call's to remove."""
    storage = FakeStorage(
        {"s3://bucket/data/": 0, "s3://bucket/data/empty/": 0, "s3://bucket/data/x.png": None},
        short="s3://bucket/data/x.png",
    )

    with pytest.raises(RuntimeError, match="were listed"):
        _download(storage, "s3://bucket/data/", tmp_path / "data")
    assert os.listdir(tmp_path) == []


def test_a_failure_in_the_cleanup_does_not_hide_the_first_one(tmp_path):
    """A plain file where the download needs a folder: the cleanup cannot remove a file under it,
    and goes on to remove the rest."""
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "batch 1").write_text("a file")
    storage = FakeStorage(TEAM_FILES)

    with pytest.raises(FileExistsError):
        _download(storage, "/import/photos/", tmp_path / "photos")
    assert _tree(tmp_path / "photos") == {"batch 1": "a file"}


def test_a_failure_removes_a_key_that_is_both_a_file_and_a_folder(tmp_path):
    storage = FakeStorage(
        {"s3://bucket/data/x": 5, "s3://bucket/data/x/": 0, "s3://bucket/data/z.png": None}
    )

    with pytest.raises(IsADirectoryError):
        _download(storage, "s3://bucket/data/", tmp_path / "data")
    assert os.listdir(tmp_path) == []


def test_a_failed_marker_folder_removes_the_ones_created_before_it(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "x").write_text("a file")
    storage = FakeStorage({"s3://bucket/data/new/": 0, "s3://bucket/data/x/": 0})

    with pytest.raises(FileExistsError):
        _download(storage, "s3://bucket/data/", tmp_path / "data")
    assert _tree(tmp_path / "data") == {"x": "a file"}


def test_download_input_async_downloads_again_after_a_failure(tmp_path, monkeypatch):
    """The retry finds no folder left over, so it does not skip the download."""
    monkeypatch.setenv("FOLDER", "/import/photos/")
    monkeypatch.setenv("TEAM_ID", "1")
    for key in (
        "FILE",
        "CONTEXT_SLYFILE",
        "context.slyFile",
        "modal.state.slyFile",
        "CONTEXT_SLYFOLDER",
        "context.slyFolder",
        "modal.state.slyFolder",
    ):
        monkeypatch.delenv(key, raising=False)
    storage = FakeStorage(TEAM_FILES, short=TEAM_FILES[2])

    with pytest.raises(RuntimeError, match="were listed"):
        asyncio.run(storage.download_input_async(str(tmp_path)))
    storage.short = None
    asyncio.run(storage.download_input_async(str(tmp_path)))

    assert _tree(tmp_path / "photos") == TEAM_FILES_TREE


def test_progress_cb_gets_the_bytes_of_every_file(tmp_path, monkeypatch):
    monkeypatch.setattr(file_api, "tqdm_sly", lambda *a, **k: pytest.fail("show_progress was used"))
    done = []
    storage = FakeStorage({**dict.fromkeys(TEAM_FILES), "/import/photos/marker/": 7})
    _download(storage, "/import/photos/", tmp_path / "photos", show_progress=True, progress_cb=done.append)

    assert sum(done) == sum(len(p.encode()) for p in TEAM_FILES)


def test_show_progress_totals_the_files_without_markers(tmp_path, monkeypatch):
    bars = []

    def tqdm_sly(total, **kwargs):
        bars.append(SimpleNamespace(total=total, done=[]))
        return bars[-1].done.append

    monkeypatch.setattr(file_api, "tqdm_sly", tqdm_sly)
    storage = FakeStorage({**dict.fromkeys(TEAM_FILES), "/import/photos/marker/": 7})
    _download(storage, "/import/photos/", tmp_path / "photos", show_progress=True)

    assert [(bar.total, sum(bar.done)) for bar in bars] == [(sum(len(p.encode()) for p in TEAM_FILES),) * 2]


# --- ImportManager --------------------------------------------------------------------------------


@pytest.mark.parametrize("remote", ["/import/photos/", "s3://bucket/photos"])
def test_import_downloads_a_folder_file_by_file(manager, monkeypatch, remote):
    prefix = remote.rstrip("/")
    im = manager([prefix + p[len("/import/photos") :] for p in TEAM_FILES])
    totals, done = [], []
    fake_progress = (SimpleNamespace(close=lambda: None), done.append)
    monkeypatch.setattr(
        ImportManager, "_get_progress", lambda self, total, *a, **k: totals.append(total) or fake_progress
    )
    local = im._download_input_data(remote, is_dir=True)

    storage = im._api.storage
    assert storage.archive_downloads == []
    assert [(path, kwargs) for path, kwargs in storage.directory_downloads] == [
        (remote, {"progress_cb": done.append})
    ]
    assert os.path.basename(local) == "photos"
    assert [path for path, content in _tree(local).items() if content] == [
        "a.jpg",
        "batch 1/b.jpg",
        "batch 2/ünïcode/c.jpg",
    ]
    assert totals == [sum(storage.entries.values())] == [sum(done)]


def test_import_of_an_empty_folder_gives_an_empty_local_folder(manager):
    im = manager([])
    local = im._download_input_data("/import/nothing/", is_dir=True)

    assert os.path.isdir(local)
    assert _tree(local) == {}


def test_import_keeps_the_directory_download_for_an_agent_folder(manager):
    im = manager(["agent://7/data/x.png"])
    im._download_input_data("agent://7/data/", is_dir=True)

    assert im._api.storage.archive_downloads == ["agent://7/data/"]
    assert im._api.storage.downloads == []


def test_import_download_from_inside_a_running_event_loop(manager):
    """As from a notebook cell or an async handler: a loop is running in the calling thread."""
    im = manager(TEAM_FILES)
    found = []

    async def handler():
        found.append(_tree(im._download_input_data("/import/photos/", is_dir=True)))

    thread = threading.Thread(target=asyncio.run, args=(handler(),), daemon=True)
    thread.start()
    thread.join(timeout=10)

    assert not thread.is_alive(), "the download waits for the loop of its own thread"
    assert found == [TEAM_FILES_TREE]


def test_import_failure_cancels_the_downloads_still_running(manager, tmp_path):
    """The import fails, and no other file is written after it, even when the loop runs again."""
    im = manager(TEAM_FILES, fail=TEAM_FILES[1], slow=0.3)

    with pytest.raises(ConnectionError, match="batch 1/b.jpg"):
        im._download_input_data("/import/photos/", is_dir=True)
    run_coroutine(asyncio.sleep(0.6))
    assert _written(tmp_path / "app_data") == []
    assert not os.path.exists(tmp_path / "app_data" / "photos")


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
    assert _written(tmp_path / "app_data") == []


def test_a_second_interrupt_while_cancelling_is_still_an_interrupt(manager):
    im = manager(TEAM_FILES, slow=5, slow_cancel=1)
    for delay in (0.3, 0.6):
        threading.Timer(delay, os.kill, args=(os.getpid(), signal.SIGINT)).start()

    with pytest.raises(KeyboardInterrupt):
        im._download_input_data("/import/photos/", is_dir=True)
    time.sleep(1.5)
