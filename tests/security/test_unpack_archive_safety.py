"""Security tests for F3: tar path-traversal in ``sly.fs.unpack_archive`` /
``unpack_archive_async``.

The SDK unpacks user-uploaded import archives.  Before the fix both functions
called ``shutil.unpack_archive`` with no extraction filter, so a tar member named
``../evil`` / ``/abs/evil`` / a symlink or hardlink pointing outside the target
directory escaped it and let an attacker write (as root, in the deployment
containers) anywhere on disk.  The fix routes extraction through
``_unpack_archive_safely`` which uses tarfile's ``data`` filter (or a manual
member-validation fallback on Pythons without extraction filters).  An unsafe
member is SKIPPED with a warning ("Skipping unsafe archive member ...") logged
through the supervisely logger, and extraction continues with the remaining
safe members; no exception is raised for unsafe members.

The vulnerability tests below build the malicious archive programmatically with
``tarfile.TarInfo`` (no OS symlink privilege needed to *create* one), put safe
members before and after the unsafe one, run the real public functions, and
assert: no exception, nothing written outside the target dir, the safe members
extracted, and the skip warning logged.  They FAIL on the pre-fix tree (the
escaping member is written) and PASS on the fixed tree.  Everything is
self-contained and lives under ``tmp_path`` (an escaping member lands at a
sibling *inside* ``tmp_path``, never a real system path).

The error-behaviour regression tests check that non-archives (a tar saved under
a ``.zip`` name, missing paths, directories) still raise exactly what
``shutil.unpack_archive`` raises, as on the pre-fix tree.

Style follows tests/inference_cache (plain functions, pytest fixtures, tmp_path).
"""

import asyncio
import io
import logging
import os
import shutil
import tarfile
import zipfile
from pathlib import Path

import pytest

import supervisely as sly

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

skip_on_windows = pytest.mark.skipif(
    os.name == "nt",
    reason="extracting real symlinks/hardlinks needs privileges on Windows; "
    "the malicious archive is still built here, extraction is validated on POSIX",
)

# (extension, tarfile write mode) for the tar archive formats we cover
TAR_FORMATS = [
    pytest.param(".tar", "w", id="tar"),
    pytest.param(".tar.gz", "w:gz", id="targz"),
    pytest.param(".tgz", "w:gz", id="tgz"),
]


def _drop_extraction_filters(monkeypatch) -> None:
    """Make tarfile behave like a Python that has no extraction filters.

    ``tarfile.data_filter`` disappears (this is what the SDK looks at) and extraction
    without an explicit filter is fully trusted again: on Python 3.14 the default filter
    is the module's ``data_filter``, which would otherwise be gone.
    """
    monkeypatch.delattr(tarfile, "data_filter", raising=False)
    if hasattr(tarfile, "fully_trusted_filter"):
        monkeypatch.setattr(
            tarfile.TarFile,
            "extraction_filter",
            staticmethod(tarfile.fully_trusted_filter),
            raising=False,
        )


def _run_sync(archive, target, **kwargs):
    return sly.fs.unpack_archive(str(archive), str(target), **kwargs)


def _run_async(archive, target, **kwargs):
    return asyncio.run(sly.fs.unpack_archive_async(str(archive), str(target), **kwargs))


# Both real public entry points must enforce the same safety.
UNPACKERS = [
    pytest.param(_run_sync, id="unpack_archive"),
    pytest.param(_run_async, id="unpack_archive_async"),
]


def _reg_member(name, data=b"owned"):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.type = tarfile.REGTYPE
    return info, io.BytesIO(data)


def _sym_member(name, linkname):
    info = tarfile.TarInfo(name)
    info.type = tarfile.SYMTYPE
    info.linkname = linkname
    return info, None


def _hardlink_member(name, linkname):
    info = tarfile.TarInfo(name)
    info.type = tarfile.LNKTYPE
    info.linkname = linkname
    return info, None


def _write_tar(path, mode, members):
    """``members`` is a list of ``(TarInfo, fileobj_or_None)`` tuples."""
    with tarfile.open(str(path), mode) as tar:
        for info, fileobj in members:
            if fileobj is None:
                tar.addfile(info)
            else:
                tar.addfile(info, fileobj)


def _write_zip(path, entries):
    """``entries`` is a list of ``(arcname, data)`` tuples."""
    with zipfile.ZipFile(str(path), "w") as zf:
        for arcname, data in entries:
            zf.writestr(arcname, data)


def _unpack_collecting_error(unpacker, archive, target, **kwargs):
    """Run an unpacker; return the exception it raised, or None."""
    try:
        unpacker(archive, target, **kwargs)
    except Exception as e:  # noqa: BLE001 - the test asserts there is none
        return e
    return None


# Safe members placed before and after the unsafe one: an unsafe member is
# skipped and the extraction must carry on with the rest of the archive.
_SAFE_BEFORE = ("good.txt", b"good")
_SAFE_AFTER = ("after/ok.txt", b"ok")


def _with_safe_members(*unsafe_members):
    return [_reg_member(*_SAFE_BEFORE), *unsafe_members, _reg_member(*_SAFE_AFTER)]


def _assert_safe_members_extracted(target: Path):
    assert (target / "good.txt").read_bytes() == b"good", "safe member before the unsafe one"
    assert (target / "after" / "ok.txt").read_bytes() == b"ok", "safe member after the unsafe one"


SKIP_WARNING_PREFIX = "Skipping unsafe archive member"


class _RecordList(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def sly_log():
    """Records of the supervisely logger (it does not propagate, so caplog's
    root handler would not see them)."""
    handler = _RecordList()
    old_level = sly.logger.level
    sly.logger.addHandler(handler)
    if not sly.logger.isEnabledFor(logging.WARNING):
        sly.logger.setLevel(logging.WARNING)
    try:
        yield handler.records
    finally:
        sly.logger.removeHandler(handler)
        sly.logger.setLevel(old_level)


def _skip_warnings(records, member_hint):
    return [
        r
        for r in records
        if r.levelno == logging.WARNING
        and r.getMessage().startswith(SKIP_WARNING_PREFIX)
        and member_hint in r.getMessage()
    ]


# ---------------------------------------------------------------------------
# vulnerability tests  (FAIL on base, PASS on fixed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("ext, mode", TAR_FORMATS)
def test_parent_traversal_member_blocked(tmp_path: Path, unpacker, ext, mode, sly_log):
    """A ``../evil`` tar member must not escape the extraction directory; it is
    skipped with a warning and the safe members are still extracted."""
    target = tmp_path / "extract"
    target.mkdir()
    escaped = tmp_path / "PWNED_parent.txt"
    archive = tmp_path / f"evil{ext}"
    _write_tar(archive, mode, _with_safe_members(_reg_member("../PWNED_parent.txt")))

    error = _unpack_collecting_error(unpacker, archive, target)

    assert not escaped.exists(), "tar member escaped target_dir via '..'"
    assert error is None, f"unsafe member aborted the extraction: {error!r}"
    _assert_safe_members_extracted(target)
    assert _skip_warnings(sly_log, "PWNED_parent.txt"), "no skip warning was logged"


@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("ext, mode", TAR_FORMATS)
def test_deep_parent_traversal_member_blocked(tmp_path: Path, unpacker, ext, mode, sly_log):
    """A deeper ``../../evil`` member must not escape either."""
    target = tmp_path / "nested" / "extract"
    target.mkdir(parents=True)
    escaped = tmp_path / "PWNED_deep.txt"  # two levels up from target
    archive = tmp_path / f"evil_deep{ext}"
    _write_tar(archive, mode, _with_safe_members(_reg_member("../../PWNED_deep.txt")))

    error = _unpack_collecting_error(unpacker, archive, target)

    assert not escaped.exists(), "tar member escaped target_dir via '../../'"
    assert error is None, f"unsafe member aborted the extraction: {error!r}"
    _assert_safe_members_extracted(target)
    assert _skip_warnings(sly_log, "PWNED_deep.txt"), "no skip warning was logged"


@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("ext, mode", TAR_FORMATS)
def test_absolute_path_member_skipped(tmp_path: Path, unpacker, ext, mode, sly_log):
    """An absolute-path member is skipped with a warning, on every platform.

    tarfile's ``data`` filter would strip the leading separator and extract the
    member inside the target; the SDK skips it instead, as the fallback branch
    does, so an archive gives the same result on every Python.  We aim the
    absolute path at a sibling inside ``tmp_path`` so nothing touches a real
    system location.
    """
    target = tmp_path / "extract"
    target.mkdir()
    escaped = tmp_path / "PWNED_abs.txt"
    abs_name = str(escaped).replace(os.sep, "/")  # tar uses forward slashes
    archive = tmp_path / f"evil_abs{ext}"
    _write_tar(archive, mode, _with_safe_members(_reg_member(abs_name)))

    error = _unpack_collecting_error(unpacker, archive, target)

    assert not escaped.exists(), "absolute-path member was written outside target_dir"
    assert error is None, f"unsafe member aborted the extraction: {error!r}"
    _assert_safe_members_extracted(target)
    assert _skip_warnings(sly_log, "PWNED_abs.txt"), "no skip warning was logged"
    assert not (target / abs_name.lstrip("/")).exists(), "absolute member kept inside target"


@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize(
    "name",
    [
        pytest.param("/PWNED_root.txt", id="posix-root"),
        pytest.param("\\PWNED_backslash.txt", id="backslash-root"),
        pytest.param("C:/PWNED_drive.txt", id="windows-drive"),
    ],
)
@pytest.mark.parametrize("filters", [True, False], ids=["data_filter", "fallback"])
def test_absolute_member_forms_skipped(tmp_path: Path, unpacker, name, filters, monkeypatch, sly_log):
    """POSIX, backslash and drive-letter absolute names are skipped with a warning on
    both extraction branches, and the rest of the archive is still extracted."""
    if not filters:
        _drop_extraction_filters(monkeypatch)
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "evil_abs_forms.tar"
    _write_tar(archive, "w", _with_safe_members(_reg_member(name)))

    error = _unpack_collecting_error(unpacker, archive, target)

    assert error is None, f"unsafe member aborted the extraction: {error!r}"
    _assert_safe_members_extracted(target)
    assert _skip_warnings(sly_log, "PWNED_"), "no skip warning was logged"
    extracted = {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()}
    assert extracted == {"good.txt", "after/ok.txt"}, f"absolute member extracted: {extracted}"


@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("ext, mode", TAR_FORMATS)
def test_fallback_branch_parent_traversal_blocked(
    tmp_path: Path, unpacker, ext, mode, monkeypatch, sly_log
):
    """Same ``../`` attack with tarfile's extraction filters removed.

    This exercises ``_unpack_archive_safely``'s manual member-validation
    fallback (used on Python builds without ``tarfile.data_filter``) by deleting
    that attribute.  On the pre-fix tree the fallback does not exist, so the
    member still escapes.
    """
    _drop_extraction_filters(monkeypatch)

    target = tmp_path / "extract"
    target.mkdir()
    escaped = tmp_path / "PWNED_fallback.txt"
    archive = tmp_path / f"evil_fb{ext}"
    _write_tar(archive, mode, _with_safe_members(_reg_member("../PWNED_fallback.txt")))

    error = _unpack_collecting_error(unpacker, archive, target)

    assert not escaped.exists(), "fallback branch let a '..' member escape target_dir"
    assert error is None, f"fallback branch aborted the extraction: {error!r}"
    _assert_safe_members_extracted(target)
    assert _skip_warnings(sly_log, "PWNED_fallback.txt"), "no skip warning was logged"


@skip_on_windows
@pytest.mark.parametrize("unpacker", UNPACKERS)
def test_symlink_escape_blocked(tmp_path: Path, unpacker, sly_log):
    """A symlink pointing outside the target, followed by a file written through
    it, must not land outside the target directory (classic symlink escape).
    The link is skipped; the same-named regular file then lands inside target."""
    target = tmp_path / "extract"
    target.mkdir()
    escaped = tmp_path / "PWNED_symlink.txt"
    archive = tmp_path / "evil_symlink.tar"
    # "link" -> tmp_path (outside target); then write through it.
    _write_tar(
        archive,
        "w",
        _with_safe_members(
            _sym_member("link", str(tmp_path)),
            _reg_member("link/PWNED_symlink.txt"),
        ),
    )

    error = _unpack_collecting_error(unpacker, archive, target)

    assert not escaped.exists(), "symlink member allowed a write outside target_dir"
    assert not (target / "link").is_symlink(), "symlink to outside target_dir was created"
    assert error is None, f"unsafe member aborted the extraction: {error!r}"
    _assert_safe_members_extracted(target)
    assert _skip_warnings(sly_log, "link"), "no skip warning was logged"


@skip_on_windows
@pytest.mark.parametrize("unpacker", UNPACKERS)
def test_hardlink_outside_blocked(tmp_path: Path, unpacker, sly_log):
    """A hardlink member pointing at a file outside the target must be skipped;
    the dangerous link must not be created inside the target."""
    outside = tmp_path / "secret.txt"
    outside.write_bytes(b"top-secret")
    target = tmp_path / "extract"
    target.mkdir()
    link_inside = target / "hl"
    archive = tmp_path / "evil_hardlink.tar"
    _write_tar(archive, "w", _with_safe_members(_hardlink_member("hl", "../secret.txt")))

    error = _unpack_collecting_error(unpacker, archive, target)

    assert not link_inside.exists(), "hardlink to a file outside target_dir was created"
    assert error is None, f"unsafe member aborted the extraction: {error!r}"
    _assert_safe_members_extracted(target)
    assert _skip_warnings(sly_log, "hl"), "no skip warning was logged"


def _extract_with_helper(archive, target, **kwargs):
    with tarfile.open(str(archive)) as tar:
        sly.fs._extractall_safely(tar, str(target))


# the archive's own entry point and the helper the other extraction sites call
# (Team Files download, snapshot restore, GitHub tarballs)
EXTRACTORS = UNPACKERS + [pytest.param(_extract_with_helper, id="_extractall_safely")]


@skip_on_windows
@pytest.mark.parametrize("unpacker", EXTRACTORS)
@pytest.mark.parametrize("filters", [True, False], ids=["data_filter", "fallback"])
def test_dotdot_through_earlier_symlink_stays_inside(
    tmp_path: Path, unpacker, filters, monkeypatch
):
    """``x -> p/q`` then ``x/../../escaped.txt``: through the symlink the name resolves
    inside the target, but tarfile writes it under its normalized name ``../escaped.txt``.
    The member must be checked under the name it is written under."""
    if not filters:
        _drop_extraction_filters(monkeypatch)
    target = tmp_path / "extract"
    (target / "p" / "q").mkdir(parents=True)
    archive = tmp_path / "evil_symlink_dotdot.tar"
    _write_tar(
        archive,
        "w",
        _with_safe_members(_sym_member("x", "p/q"), _reg_member("x/../../escaped.txt")),
    )

    error = _unpack_collecting_error(unpacker, archive, target)

    assert not (tmp_path / "escaped.txt").exists(), "member written next to the target"
    assert error is None, f"unsafe member aborted the extraction: {error!r}"
    _assert_safe_members_extracted(target)


@skip_on_windows
@pytest.mark.parametrize("unpacker", EXTRACTORS)
@pytest.mark.parametrize("filters", [True, False], ids=["data_filter", "fallback"])
def test_hard_link_to_skipped_member_not_restored(
    tmp_path: Path, unpacker, filters, monkeypatch, sly_log
):
    """``evil -> /etc`` is skipped; a hard link ``h -> evil`` must not bring it back
    (tarfile extracts the archived member under the link's name when the target is not
    on disk)."""
    if not filters:
        _drop_extraction_filters(monkeypatch)
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "evil_hardlink_to_skipped.tar"
    _write_tar(
        archive,
        "w",
        _with_safe_members(_sym_member("evil", "/etc"), _hardlink_member("h", "evil")),
    )

    error = _unpack_collecting_error(unpacker, archive, target)

    assert error is None, f"unsafe member aborted the extraction: {error!r}"
    assert not os.path.lexists(str(target / "evil"))
    assert not os.path.lexists(str(target / "h")), "hard link restored the skipped symlink"
    _assert_safe_members_extracted(target)
    assert _skip_warnings(sly_log, "'h'"), "no skip warning was logged for the hard link"


_DEEP = "/".join("abcdefghij")  # 10 levels: "../" * 10 from inside it is the target


@skip_on_windows
@pytest.mark.parametrize("unpacker", EXTRACTORS)
@pytest.mark.parametrize("filters", [True, False], ids=["data_filter", "fallback"])
@pytest.mark.parametrize(
    "make_members",
    [
        pytest.param(
            lambda: [
                _reg_member(_DEEP + "/f"),
                _sym_member(_DEEP + "/f", "../" * 10 + "etc"),
                _hardlink_member("h", _DEEP + "/f"),
            ],
            id="file-replaced-by-symlink",
        ),
        pytest.param(
            lambda: [
                _reg_member("f"),
                _sym_member("f", "missing"),
                _sym_member("f", "/etc"),
                _hardlink_member("h", "f"),
            ],
            id="file-replaced-then-skipped",
        ),
        pytest.param(
            lambda: [
                _reg_member("etc/passwd"),
                _reg_member(_DEEP + "/f"),
                _sym_member(_DEEP + "/f", "../" * 10 + "etc/passwd"),
                _hardlink_member("h", _DEEP + "/f"),
            ],
            id="symlink-to-existing-file",
        ),
    ],
)
def test_hard_link_to_replaced_file_not_restored(
    tmp_path: Path, unpacker, filters, make_members, monkeypatch
):
    """A file extracted earlier and then replaced by a symlink of the same name is no longer a
    hard link target: os.link would link the symlink itself, and tarfile's fallback would
    recreate it under the link's name, where its relative target points outside."""
    if not filters:
        _drop_extraction_filters(monkeypatch)
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "evil_hardlink_to_replaced.tar"
    _write_tar(archive, "w", _with_safe_members(*make_members()))

    error = _unpack_collecting_error(unpacker, archive, target)

    assert error is None, f"unsafe member aborted the extraction: {error!r}"
    assert not os.path.lexists(str(target / "h")), "hard link to a replaced file was extracted"
    _assert_safe_members_extracted(target)


@skip_on_windows
@pytest.mark.parametrize("unpacker", EXTRACTORS)
@pytest.mark.parametrize("filters", [True, False], ids=["data_filter", "fallback"])
def test_hard_link_to_symlink_checked_where_it_lands(tmp_path: Path, unpacker, filters, monkeypatch):
    """A hard link to an extracted symlink becomes that symlink under the link's name; its
    relative target counts from there, so ``a/b/s -> ../t.txt`` linked as ``h`` would point
    next to the target and is skipped."""
    if not filters:
        _drop_extraction_filters(monkeypatch)
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "evil_hardlink_to_symlink.tar"
    _write_tar(
        archive,
        "w",
        _with_safe_members(
            _reg_member("a/t.txt"), _sym_member("a/b/s", "../t.txt"), _hardlink_member("h", "a/b/s")
        ),
    )

    error = _unpack_collecting_error(unpacker, archive, target)

    assert error is None, f"unsafe member aborted the extraction: {error!r}"
    assert os.path.islink(str(target / "a" / "b" / "s"))
    assert not os.path.lexists(str(target / "h")), "hard link to a symlink points outside"
    _assert_safe_members_extracted(target)


@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("filters", [True, False], ids=["data_filter", "fallback"])
@pytest.mark.parametrize("name", ["a/../C:/PWNED_drive.txt", "a/../\\PWNED_backslash.txt"])
def test_absolute_name_behind_dotdot_skipped(tmp_path: Path, unpacker, filters, name, monkeypatch):
    """A name that is absolute once normalized is skipped on both branches alike."""
    if not filters:
        _drop_extraction_filters(monkeypatch)
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "evil_abs_behind_dotdot.tar"
    _write_tar(archive, "w", _with_safe_members(_reg_member(name)))

    error = _unpack_collecting_error(unpacker, archive, target)

    assert error is None, f"unsafe member aborted the extraction: {error!r}"
    extracted = {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()}
    assert extracted == {"good.txt", "after/ok.txt"}, f"absolute member extracted: {extracted}"


# ---------------------------------------------------------------------------
# regression tests  (PASS on both trees)
# ---------------------------------------------------------------------------


def _build_legit_tar(path, mode):
    _write_tar(
        path,
        mode,
        [
            _reg_member("top.txt", b"top-level"),
            _reg_member("folder/a.txt", b"nested-a"),
            _reg_member("folder/sub/b.txt", b"nested-b"),
        ],
    )


def _assert_legit_extracted(target: Path):
    assert (target / "top.txt").read_bytes() == b"top-level"
    assert (target / "folder" / "a.txt").read_bytes() == b"nested-a"
    assert (target / "folder" / "sub" / "b.txt").read_bytes() == b"nested-b"


@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("ext, mode", TAR_FORMATS)
def test_legit_tar_roundtrip(tmp_path: Path, unpacker, ext, mode):
    """Ordinary tar / tar.gz / tgz archives with nested folders still extract."""
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / f"legit{ext}"
    _build_legit_tar(archive, mode)

    unpacker(archive, target)

    _assert_legit_extracted(target)


@pytest.mark.parametrize("unpacker", UNPACKERS)
def test_legit_tar_roundtrip_fallback_branch(tmp_path: Path, unpacker, monkeypatch):
    """A legit tar still extracts correctly through the manual-validation fallback."""
    _drop_extraction_filters(monkeypatch)
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "legit_fb.tar"
    _build_legit_tar(archive, "w")

    unpacker(archive, target)

    _assert_legit_extracted(target)


@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("filters", [True, False], ids=["data_filter", "fallback"])
def test_names_with_colons_extract(tmp_path: Path, unpacker, filters, monkeypatch):
    """A colon is an ordinary character outside Windows: "9:41.png" and "1:1 crops/x.png"
    are relative names, not drive letters, and are extracted."""
    if not filters:
        _drop_extraction_filters(monkeypatch)
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "colons.tar"
    _write_tar(archive, "w", [_reg_member("9:41.png", b"a"), _reg_member("1:1 crops/x.png", b"b")])

    unpacker(archive, target)

    if os.name == "nt":  # "9:" is a drive there
        assert list(target.iterdir()) == []
    else:
        assert (target / "9:41.png").read_bytes() == b"a"
        assert (target / "1:1 crops" / "x.png").read_bytes() == b"b"


@skip_on_windows
@pytest.mark.parametrize("unpacker", EXTRACTORS)
@pytest.mark.parametrize("filters", [True, False], ids=["data_filter", "fallback"])
def test_hard_link_to_extracted_file_kept(tmp_path: Path, unpacker, filters, monkeypatch):
    """A hard link to a file extracted earlier, by plain or by non-normalized name, is
    still extracted."""
    if not filters:
        _drop_extraction_filters(monkeypatch)
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "hardlinks.tar"
    _write_tar(
        archive,
        "w",
        [
            _reg_member("a/t.txt", b"data"),
            _hardlink_member("h", "a/t.txt"),
            _hardlink_member("h2", "a/../a/t.txt"),
        ],
    )

    unpacker(archive, target)

    assert (target / "h").read_bytes() == b"data"
    assert (target / "h2").read_bytes() == b"data"


@skip_on_windows
@pytest.mark.parametrize("unpacker", EXTRACTORS)
@pytest.mark.parametrize("filters", [True, False], ids=["data_filter", "fallback"])
def test_hard_link_to_symlink_restored_as_symlink(tmp_path: Path, unpacker, filters, monkeypatch):
    """GNU tar archives a hard link to a symlink (cp -al, rsync --link-dest trees) as a link
    member; it is restored as the same symlink under the link's name."""
    if not filters:
        _drop_extraction_filters(monkeypatch)
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "hardlink_to_symlink.tar"
    _write_tar(
        archive,
        "w",
        [
            _reg_member("sym/target.txt", b"data"),
            _sym_member("sym/link_hl", "target.txt"),
            _hardlink_member("sym/link", "sym/link_hl"),
        ],
    )

    unpacker(archive, target)

    assert os.readlink(str(target / "sym" / "link")) == "target.txt"
    assert (target / "sym" / "link").read_bytes() == b"data"


@pytest.mark.parametrize("unpacker", UNPACKERS)
def test_legit_zip_roundtrip(tmp_path: Path, unpacker):
    """Ordinary zip archives with nested folders still extract (zip is delegated
    to shutil, whose zip extraction already sanitizes members)."""
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "legit.zip"
    _write_zip(
        archive,
        [
            ("top.txt", b"top-level"),
            ("folder/a.txt", b"nested-a"),
            ("folder/sub/b.txt", b"nested-b"),
        ],
    )

    unpacker(archive, target)

    _assert_legit_extracted(target)


@pytest.mark.parametrize("unpacker", UNPACKERS)
def test_zip_traversal_stays_contained(tmp_path: Path, unpacker):
    """A zip traversal attempt must stay contained.

    ``shutil._unpack_zipfile`` skips any member whose name contains ``..`` (or
    is absolute), so the escaping member is written nowhere outside the target.
    This already holds on both trees; it is a regression guard for zip handling.
    """
    target = tmp_path / "extract"
    target.mkdir()
    escaped = tmp_path / "PWNED_zip.txt"
    archive = tmp_path / "evil.zip"
    _write_zip(archive, [("../PWNED_zip.txt", b"owned"), ("good.txt", b"good")])

    unpacker(archive, target)

    assert not escaped.exists(), "zip member escaped target_dir"
    # a legitimate sibling member in the same archive still extracts
    assert (target / "good.txt").read_bytes() == b"good"


@pytest.mark.parametrize("unpacker", UNPACKERS)
def test_is_split_roundtrip(tmp_path: Path, unpacker):
    """The is_split option (reassemble parts, then extract) still works."""
    split_dir = tmp_path / "parts"
    split_dir.mkdir()
    target = tmp_path / "extract"
    target.mkdir()

    whole = tmp_path / "payload.tar"
    _build_legit_tar(whole, "w")
    raw = whole.read_bytes()
    half = len(raw) // 2
    (split_dir / "payload.tar.001").write_bytes(raw[:half])
    (split_dir / "payload.tar.002").write_bytes(raw[half:])

    unpacker(split_dir / "payload.tar.001", target, is_split=True)

    _assert_legit_extracted(target)


@pytest.mark.parametrize("unpacker", UNPACKERS)
def test_remove_junk_option(tmp_path: Path, unpacker):
    """remove_junk removes junk files after extraction, and keeps them when off."""
    # remove_junk=True (default): .DS_Store removed, real file kept
    target_on = tmp_path / "on"
    target_on.mkdir()
    archive_on = tmp_path / "junk_on.tar"
    _write_tar(
        archive_on,
        "w",
        [_reg_member(".DS_Store", b"junk"), _reg_member("keep.txt", b"keep")],
    )
    unpacker(archive_on, target_on, remove_junk=True)
    assert (target_on / "keep.txt").read_bytes() == b"keep"
    assert not (target_on / ".DS_Store").exists()

    # remove_junk=False: junk stays
    target_off = tmp_path / "off"
    target_off.mkdir()
    archive_off = tmp_path / "junk_off.tar"
    _write_tar(
        archive_off,
        "w",
        [_reg_member(".DS_Store", b"junk"), _reg_member("keep.txt", b"keep")],
    )
    unpacker(archive_off, target_off, remove_junk=False)
    assert (target_off / "keep.txt").read_bytes() == b"keep"
    assert (target_off / ".DS_Store").exists()


def _make_bad_archive_path(kind: str, tmp_path: Path) -> Path:
    if kind == "tar_saved_as_zip":
        path = tmp_path / "really_a_tar.zip"
        _build_legit_tar(path, "w")
    elif kind == "missing_zip":
        path = tmp_path / "missing.zip"
    elif kind == "missing_tar":
        path = tmp_path / "missing.tar"
    elif kind == "directory":
        path = tmp_path / "some_dir"
        path.mkdir()
    elif kind == "directory_named_tar":
        path = tmp_path / "some_dir.tar"
        path.mkdir()
    else:
        raise AssertionError(kind)
    return path


# (case, exception type shutil.unpack_archive raises for it on every platform;
# a directory named *.tar raises PermissionError on Windows, IsADirectoryError on
# POSIX, so only the common OSError base is pinned there)
BAD_ARCHIVES = [
    pytest.param("tar_saved_as_zip", shutil.ReadError, id="tar-saved-as-zip"),
    pytest.param("missing_zip", shutil.ReadError, id="missing-zip"),
    pytest.param("missing_tar", FileNotFoundError, id="missing-tar"),
    pytest.param("directory", shutil.ReadError, id="directory"),
    pytest.param("directory_named_tar", OSError, id="directory-named-tar"),
]


@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("kind, expected", BAD_ARCHIVES)
def test_non_archive_errors_unchanged(tmp_path: Path, unpacker, kind, expected):
    """Non-archives raise exactly what ``shutil.unpack_archive`` raises (the
    pre-fix behaviour), never a TypeError from the safe-extraction path."""
    target = tmp_path / "extract"
    target.mkdir()
    path = _make_bad_archive_path(kind, tmp_path)

    with pytest.raises(Exception) as reference:
        shutil.unpack_archive(str(path), str(target))
    with pytest.raises(expected) as raised:
        unpacker(path, target)

    assert not isinstance(raised.value, TypeError)
    assert type(raised.value) is type(reference.value), (
        f"{type(raised.value).__name__} raised, shutil raises "
        f"{type(reference.value).__name__}"
    )
    assert list(target.iterdir()) == [], "something was extracted from a non-archive"


# ---------------------------------------------------------------------------
# both extraction branches: symlink chains, other drives, read-only folders, paths
# ---------------------------------------------------------------------------

FILTER_BRANCHES = [
    pytest.param(True, id="data_filter"),
    pytest.param(False, id="fallback"),
]


def _use_branch(monkeypatch, filters):
    if filters and not hasattr(tarfile, "data_filter"):
        pytest.skip("this Python has no tarfile.data_filter")
    if not filters:
        _drop_extraction_filters(monkeypatch)


@pytest.mark.parametrize("filters", FILTER_BRANCHES)
def test_path_objects_accepted(tmp_path: Path, filters, monkeypatch):
    """Both entry points accept pathlib.Path, as shutil.unpack_archive does."""
    _use_branch(monkeypatch, filters)
    archive = tmp_path / "one.tar"
    _write_tar(archive, "w", [_reg_member("one.txt", b"1")])

    sly.fs.unpack_archive(archive, tmp_path / "sync")
    asyncio.run(sly.fs.unpack_archive_async(archive, tmp_path / "async"))

    assert (tmp_path / "sync" / "one.txt").read_bytes() == b"1"
    assert (tmp_path / "async" / "one.txt").read_bytes() == b"1"


def _links_resolving_outside(target: Path):
    root = os.path.realpath(str(target))
    return [
        p.relative_to(target).as_posix()
        for p in target.rglob("*")
        if p.is_symlink()
        and os.path.commonpath([root, os.path.realpath(str(p))]) != root
    ]


@skip_on_windows
@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("filters", FILTER_BRANCHES)
@pytest.mark.parametrize(
    "links",
    [
        # d is inside while sub does not exist; once sub -> . exists, "sub/.." is the
        # parent of the target folder
        pytest.param([("d", "sub/.."), ("sub", ".")], id="later-symlink"),
        # a/l is created in the folder a resolves to (the target itself), so its
        # "../PWNED_dir" counts from there, not from a/
        pytest.param([("a", "."), ("a/l", "../PWNED_dir")], id="symlinked-parent"),
    ],
)
def test_symlink_chains_stay_inside(
    tmp_path: Path, unpacker, filters, links, monkeypatch, sly_log
):
    """No symlink left on disk resolves outside the target folder, whatever the order of
    the links that make it up."""
    _use_branch(monkeypatch, filters)
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "evil_chain.tar"
    _write_tar(archive, "w", _with_safe_members(*(_sym_member(n, l) for n, l in links)))

    error = _unpack_collecting_error(unpacker, archive, target)

    assert error is None, f"symlink chain aborted the extraction: {error!r}"
    _assert_safe_members_extracted(target)
    assert _links_resolving_outside(target) == []


@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("filters", FILTER_BRANCHES)
@pytest.mark.parametrize(
    "linkname",
    [pytest.param("D:\\Windows\\win.ini", id="drive-root"), pytest.param("D:x", id="drive-relative")],
)
def test_symlink_to_another_drive_skipped(
    tmp_path: Path, unpacker, filters, linkname, monkeypatch, sly_log
):
    """On Windows, os.path.commonpath raises ValueError for paths on different drives; a
    link to another drive is skipped with a warning instead of stopping the extraction."""
    _use_branch(monkeypatch, filters)
    commonpath = os.path.commonpath

    def commonpath_with_drives(paths):
        # as on Windows: a "D:" path is on another drive than the target folder
        if any("D:" in str(p) for p in paths):
            raise ValueError("Paths don't have the same drive")
        return commonpath(paths)

    monkeypatch.setattr(os.path, "commonpath", commonpath_with_drives)
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "evil_drive.tar"
    _write_tar(archive, "w", _with_safe_members(_sym_member("PWNED_link", linkname)))

    error = _unpack_collecting_error(unpacker, archive, target)

    assert error is None, f"a link to another drive aborted the extraction: {error!r}"
    _assert_safe_members_extracted(target)
    assert not os.path.lexists(str(target / "PWNED_link"))
    assert _skip_warnings(sly_log, "PWNED_link"), "no skip warning was logged"


@skip_on_windows
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores modes")
@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("filters", FILTER_BRANCHES)
def test_read_only_directory_extracted(tmp_path: Path, unpacker, filters, monkeypatch):
    """A read-only folder gets its mode after its contents are written, as extractall
    does, so the files inside it are extracted."""
    _use_branch(monkeypatch, filters)
    target = tmp_path / "extract"
    target.mkdir()
    folder = tarfile.TarInfo("ro")
    folder.type, folder.mode = tarfile.DIRTYPE, 0o555
    archive = tmp_path / "read_only.tar"
    _write_tar(archive, "w", [(folder, None), _reg_member("ro/a.txt", b"a")])

    try:
        error = _unpack_collecting_error(unpacker, archive, target)
        assert error is None, f"a read-only folder aborted the extraction: {error!r}"
        assert (target / "ro" / "a.txt").read_bytes() == b"a"
        if not filters:  # the data filter does not keep a folder's mode
            assert (target / "ro").stat().st_mode & 0o777 == 0o555
    finally:
        if (target / "ro").exists():
            os.chmod(str(target / "ro"), 0o755)


def _path_max_chain_members():
    """Symlinks whose resolved path passes PATH_MAX (CVE-2025-4517): os.path.realpath stops
    resolving there on Pythons without the fix and returns the rest as text that looks
    inside, while the OS follows "q" to the parent of the target folder."""
    levels, folder = 17, "d" * 254
    members, short = [], ""
    for i in range(levels):
        step = chr(ord("a") + i)
        info = tarfile.TarInfo(os.path.join(short, folder))
        info.type, info.mode = tarfile.DIRTYPE, 0o755
        members.append((info, None))
        members.append(_sym_member(os.path.join(short, step), folder))
        if short:
            members.append(_sym_member(os.path.join(short, "up"), ".."))
        short = os.path.join(short, step)
    members.append(_sym_member(os.path.join(short, "up"), ".."))
    back_to_target = os.path.join(short, *(["up"] * levels))
    members.append(_sym_member(os.path.join(back_to_target, "q"), ".."))
    members.append(_reg_member(os.path.join(back_to_target, "q", "PWNED.txt")))
    return members


@skip_on_windows
@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("filters", FILTER_BRANCHES)
def test_symlink_chain_past_path_max_blocked(tmp_path: Path, unpacker, filters, monkeypatch):
    _use_branch(monkeypatch, filters)
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "evil_path_max.tar"
    with tarfile.open(str(archive), "w", format=tarfile.PAX_FORMAT) as tar:
        for info, fileobj in _with_safe_members(*_path_max_chain_members()):
            tar.addfile(info, fileobj)

    error = _unpack_collecting_error(unpacker, archive, target)

    assert not (tmp_path / "PWNED.txt").exists(), "a member was written outside the target"
    assert error is None, f"the archive aborted the extraction: {error!r}"
    _assert_safe_members_extracted(target)


@skip_on_windows
@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("filters", FILTER_BRANCHES)
def test_symlink_already_in_target_followed_as_the_os_does(
    tmp_path: Path, unpacker, filters, monkeypatch
):
    """A symlink already in the target folder is followed as written: "s/.." is the
    parent of wherever s leads, not the folder that holds s."""
    _use_branch(monkeypatch, filters)
    target, outside = tmp_path / "extract", tmp_path / "outdir"
    target.mkdir()
    outside.mkdir()
    os.symlink(".", str(target / "s"))
    os.symlink("s/../outdir", str(target / "p"))
    archive = tmp_path / "through_existing_link.tar"
    _write_tar(archive, "w", _with_safe_members(_reg_member("p/PWNED.txt")))

    error = _unpack_collecting_error(unpacker, archive, target)

    assert error is None, f"the archive aborted the extraction: {error!r}"
    assert list(outside.iterdir()) == [], "a member was written outside the target"
    _assert_safe_members_extracted(target)


@skip_on_windows
@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("filters", FILTER_BRANCHES)
def test_absolute_symlink_into_target_through_an_alias_is_followed(
    tmp_path: Path, unpacker, filters, monkeypatch
):
    """An absolute symlink that reaches the target through another symlink (/tmp ->
    /private/tmp on macOS) still points inside, and members under it are extracted."""
    _use_branch(monkeypatch, filters)
    target = tmp_path / "extract"
    (target / "real").mkdir(parents=True)
    os.symlink(str(target), str(tmp_path / "alias"))
    os.symlink(str(tmp_path / "alias" / "real"), str(target / "p"))
    archive = tmp_path / "through_alias.tar"
    _write_tar(archive, "w", _with_safe_members(_reg_member("p/inside.txt", b"in")))

    error = _unpack_collecting_error(unpacker, archive, target)

    assert error is None, f"the archive aborted the extraction: {error!r}"
    assert (target / "real" / "inside.txt").read_bytes() == b"in"
    _assert_safe_members_extracted(target)


@skip_on_windows
@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("filters", FILTER_BRANCHES)
@pytest.mark.parametrize(
    "links",
    [
        pytest.param([("a", "b"), ("b", "..")], id="link-to-skipped-link"),
        pytest.param([("a", "b/c"), ("b", "d"), ("d/c", "../..")], id="link-chain-to-skipped-link"),
    ],
)
def test_member_inside_a_link_left_broken_is_skipped(
    tmp_path: Path, unpacker, filters, links, monkeypatch, sly_log
):
    """A link whose target was skipped is left pointing at nothing; a member inside it is
    skipped too, instead of stopping the extraction when tarfile creates its folder."""
    _use_branch(monkeypatch, filters)
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "broken_link.tar"
    members = [_sym_member(n, l) for n, l in links] + [_reg_member("a/PWNED.txt")]
    _write_tar(archive, "w", _with_safe_members(*members))

    error = _unpack_collecting_error(unpacker, archive, target)

    assert error is None, f"the archive aborted the extraction: {error!r}"
    assert not (tmp_path / "PWNED.txt").exists()
    _assert_safe_members_extracted(target)
    assert _skip_warnings(sly_log, "a/PWNED.txt"), "no skip warning was logged"


@skip_on_windows
@pytest.mark.parametrize("unpacker", UNPACKERS)
@pytest.mark.parametrize("filters", FILTER_BRANCHES)
@pytest.mark.parametrize(
    "links", [pytest.param([], id="file"), pytest.param([("a", "f.txt")], id="link-to-file")]
)
def test_member_inside_a_file_is_skipped(tmp_path: Path, unpacker, filters, links, monkeypatch):
    """A member under a file (directly or through a link) is skipped on every Python,
    instead of stopping the extraction on some of them."""
    _use_branch(monkeypatch, filters)
    target = tmp_path / "extract"
    target.mkdir()
    archive = tmp_path / "under_a_file.tar"
    under = "a/x.txt" if links else "f.txt/x.txt"
    members = [_reg_member("f.txt", b"f")] + [_sym_member(n, l) for n, l in links]
    _write_tar(archive, "w", _with_safe_members(*members, _reg_member(under)))

    error = _unpack_collecting_error(unpacker, archive, target)

    assert error is None, f"the archive aborted the extraction: {error!r}"
    assert (target / "f.txt").read_bytes() == b"f"
    _assert_safe_members_extracted(target)
