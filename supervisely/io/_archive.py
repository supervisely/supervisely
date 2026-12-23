"""Extract dataset archives without trusting their paths, links or metadata."""

import copy
import logging
import ntpath
import os
import shutil
import tarfile
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import PureWindowsPath

_LOG = logging.getLogger(__name__)
_TAR_FORMATS = {"tar", "gztar", "bztar", "xztar", "zstdtar"}


def _inside(root, path):
    resolved = os.path.realpath(path)
    if os.path.commonpath((root, resolved)) != root:
        raise shutil.ReadError(f"Archive path is outside the destination: {path!r}")
    return resolved


def _relative_path(name, *, link=False):
    parts = name.split("/")
    if not name or name.startswith("/") or (not link and ".." in parts):
        raise shutil.ReadError(f"Unsafe archive path: {name!r}")
    if os.name == "nt" and (
        "\\" in name
        or ntpath.splitdrive(name)[0]
        or any(
            part not in {"", ".", ".."}
            and (part.endswith((".", " ")) or ":" in part or PureWindowsPath(part).is_reserved())
            for part in parts
        )
    ):
        raise shutil.ReadError(f"Unsafe archive path: {name!r}")
    return name


class _DataTarFile(tarfile.TarFile):
    # Never turn a failed link into a copy of an unfiltered archive member (the
    # link emulation used by older Python versions). Hard links refer to files
    # that have already been extracted, as in archives produced by tar.
    def makelink(self, member, target):
        if member.issym():
            if os.path.lexists(target):
                os.unlink(target)
            os.symlink(member.linkname, target)
        else:
            os.link(os.path.realpath(member._link_target), target)

    def makelink_with_filter(self, member, target, filter_function, extraction_root):
        self.makelink(member, target)


def _destination(target_dir):
    target_dir = os.path.normpath(target_dir)
    if os.path.islink(target_dir):
        raise shutil.ReadError(f"Archive destination is a symbolic link: {target_dir!r}")
    return os.path.realpath(target_dir)


def _extract_tar(archive, target_dir, *, allow_links=True, isolate_top_level=False):
    root = _destination(target_dir)
    data_filter = getattr(tarfile, "data_filter", None)

    def checked(member, destination):
        try:
            return checked_member(member, destination)
        except (shutil.ReadError, OSError, ValueError) as error:
            _LOG.warning("Skipping tar member %r: %s", member.name, error)
            return None

    def checked_member(member, destination):
        relative = _relative_path(member.name.lstrip("/"))
        path = os.path.join(destination, relative)
        _inside(root, path)
        if member.name.startswith("/"):
            _LOG.warning("Extracting absolute tar member %r as a relative path", member.name)
            member = copy.copy(member)
            member.name = member.name.lstrip("/")
        if not (member.isreg() or member.isdir() or member.issym() or member.islnk()):
            raise shutil.ReadError(f"Unsupported archive member: {member.name!r}")
        if member.issym() or member.islnk():
            if not allow_links:
                raise shutil.ReadError(f"Links are not supported in this archive: {member.name!r}")
            link_root = root
            if isolate_top_level:
                top_level, _, tail = os.path.normpath(relative).partition(os.sep)
                if not tail:
                    raise shutil.ReadError(f"Links must be within a top-level directory: {relative!r}")
                link_root = _inside(root, os.path.join(root, top_level))
            name = _relative_path(member.linkname, link=True)
            parent = os.path.dirname(path) if member.issym() else root
            _inside(link_root, os.path.join(parent, name))
            normalized = os.path.normpath(name)
            link_target = _inside(link_root, os.path.join(parent, normalized))
            if member.islnk() and not os.path.isfile(link_target):
                raise shutil.ReadError(f"Hard link target is not an extracted file: {name!r}")
            if normalized != name:
                member = copy.copy(member)
                member.linkname = normalized
        if data_filter is not None:
            try:
                return data_filter(member, destination)
            except tarfile.FilterError as error:
                raise shutil.ReadError(str(error)) from error
        # Python builds before PEP 706 was backported still need per-member
        # validation and must not apply archive-controlled modes or ownership.
        member = copy.copy(member)
        member.uid = member.gid = -1
        member.uname = member.gname = ""
        member.mode = 0o755 if member.isdir() else 0o600 | (member.mode & 0o100)
        return member

    if data_filter is not None:
        archive.extractall(root, filter=checked)
    else:
        def safe_members():
            for member in archive:
                member = checked(member, root)
                if member is not None:
                    yield member

        archive.extractall(root, members=safe_members())


def extract_tar(
    archive_path,
    target_dir,
    *,
    fileobj=None,
    mode="r:*",
    allow_links=True,
    isolate_top_level=False,
):
    """Extract a tar from disk or a stream."""
    with _DataTarFile.open(name=archive_path, mode=mode, fileobj=fileobj) as archive:
        _extract_tar(
            archive, target_dir, allow_links=allow_links, isolate_top_level=isolate_top_level
        )


def extract_archive(archive_path, target_dir, *, format=None):
    """Extract supported ZIP and tar formats, skipping unsafe members."""
    archive_path = os.fspath(archive_path)
    if format is None:
        format = next(
            (name for name, extensions, _ in shutil.get_unpack_formats()
             if archive_path.lower().endswith(tuple(extensions))),
            None,
        )
    if format == "zip":
        root = _destination(target_dir)
        try:
            archive = zipfile.ZipFile(archive_path)
        except zipfile.BadZipFile as error:
            raise shutil.ReadError(f"{archive_path} is not a zip file") from error
        with archive:
            for member in archive.infolist():
                try:
                    path = _relative_path(member.filename)
                    _inside(root, os.path.join(root, path))
                except (shutil.ReadError, OSError, ValueError) as error:
                    _LOG.warning("Skipping ZIP member %r: %s", member.filename, error)
                    continue
                archive.extract(member, root)
    elif format in _TAR_FORMATS:
        # Only a failure to open is reported as shutil does; a truncated archive
        # keeps the error raised while its members are read.
        try:
            archive = _DataTarFile.open(archive_path)
        except tarfile.TarError as error:
            raise shutil.ReadError(
                f"{archive_path} is not a compressed or uncompressed tar file"
            ) from error
        with archive:
            _extract_tar(archive, target_dir)
    else:
        raise shutil.ReadError(f"Unknown archive format '{archive_path}'")


@contextmanager
def combined_parts(archive_path, chunk_size_mb):
    """Join archive parts in a private temporary directory, retaining the format suffix."""
    first = os.path.basename(archive_path)
    source_dir = os.path.dirname(os.path.abspath(archive_path))
    base, _ = os.path.splitext(first)
    prefix = f"{base}."
    parts = sorted(
        name for name in os.listdir(source_dir)
        if name.startswith(prefix) and name[len(prefix):].isdigit()
    )
    with tempfile.TemporaryDirectory() as workdir:
        combined = os.path.join(workdir, base)
        with open(combined, "wb") as output:
            for name in parts:
                with open(os.path.join(source_dir, name), "rb") as part:
                    shutil.copyfileobj(part, output, length=chunk_size_mb * 1024 * 1024)
        yield combined
