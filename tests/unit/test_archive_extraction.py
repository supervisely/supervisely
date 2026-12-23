import asyncio
import io
import os
import shutil
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from supervisely.io import github_utils
from supervisely.io.fs import unpack_archive, unpack_archive_async


class ArchiveExtractionTests(unittest.TestCase):
    def test_normal_archives_match_previous_extraction(self):
        with tempfile.TemporaryDirectory() as workdir:
            root = Path(workdir)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "annotation.json").write_bytes(b'{"objects": []}')
            (dataset / "annotation-link.json").symlink_to("annotation.json")

            archive = root / "dataset.tar.gz"
            with tarfile.open(archive, "w:gz") as output:
                output.add(dataset, arcname="dataset")
            shutil.unpack_archive(archive, root / "previous")
            unpack_archive(archive, root / "current")
            for name in ("annotation.json", "annotation-link.json"):
                self.assertEqual(
                    (root / "current" / "dataset" / name).read_bytes(),
                    (root / "previous" / "dataset" / name).read_bytes(),
                )
            self.assertTrue((root / "current/dataset/annotation-link.json").is_symlink())

            archive = root / "dataset.zip"
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("dataset/annotation.json", b'{"objects": []}')
            shutil.unpack_archive(archive, root / "previous-zip")
            unpack_archive(archive, root / "current-zip")
            self.assertEqual(
                (root / "current-zip/dataset/annotation.json").read_bytes(),
                (root / "previous-zip/dataset/annotation.json").read_bytes(),
            )

    @unittest.skipUnless(os.name == "posix", "requires POSIX path and FIFO semantics")
    def test_preserves_other_members_when_tar_contains_fifo(self):
        with tempfile.TemporaryDirectory() as workdir:
            root = Path(workdir)
            archive = root / "dataset.tar"
            names = (r"./dataset/ds\img\a.jpg", "./dataset/1:a.jpg")
            with tarfile.open(archive, "w") as output:
                for name in names:
                    entry = tarfile.TarInfo(name)
                    entry.size = 2
                    output.addfile(entry, io.BytesIO(b"{}"))
                entry = tarfile.TarInfo("./dataset/non-data")
                entry.type = tarfile.FIFOTYPE
                output.addfile(entry)
            with tarfile.open(archive) as original:
                original.extractall(root / "previous", members=(m for m in original if m.isreg()))
            for data_filter in (None, getattr(tarfile, "data_filter", None)):
                with self.subTest(data_filter=data_filter):
                    # Match the older interpreter's default as well as hiding
                    # its missing filter API; Python 3.14 otherwise defaults to data_filter.
                    with patch.object(tarfile, "data_filter", data_filter, create=True):
                        with patch.object(
                            tarfile.TarFile,
                            "extraction_filter",
                            staticmethod(lambda member, _: member),
                            create=True,
                        ), self.assertLogs(level="WARNING") as records:
                            unpack_archive(archive, root / "out")
                    self.assertIn("non-data", records.output[0])
                    self.assertFalse((root / "out/dataset/non-data").exists())
                    for name in names:
                        self.assertEqual((root / "out" / name).read_bytes(),
                                         (root / "previous" / name).read_bytes())

    def test_absolute_tar_name_is_extracted_relative_to_destination(self):
        with tempfile.TemporaryDirectory() as workdir:
            root = Path(workdir)
            absolute = root / "dataset/annotation.json"
            archive = root / "dataset.tar"
            with tarfile.open(archive, "w") as output:
                entry = tarfile.TarInfo(absolute.as_posix())
                entry.size = 2
                output.addfile(entry, io.BytesIO(b"{}"))
            with self.assertLogs(level="WARNING"):
                unpack_archive(archive, root / "target")
            self.assertEqual((root / "target" / absolute.relative_to(absolute.anchor)).read_bytes(), b"{}")
            self.assertFalse(absolute.exists())

    @unittest.skipUnless(os.name == "posix", "requires POSIX path semantics")
    def test_zip_skips_unsafe_entries_but_keeps_linux_filenames(self):
        with tempfile.TemporaryDirectory() as workdir:
            root = Path(workdir)
            archive = root / "dataset.zip"
            valid_names = (r"ds\img\a.jpg", "ds/1:a.jpg", "ds/ok.jpg")
            with zipfile.ZipFile(archive, "w") as output:
                for name in valid_names + ("../skipped.jpg", "/skipped.jpg"):
                    output.writestr(name, name.encode())
            shutil.unpack_archive(archive, root / "previous")
            with self.assertLogs(level="WARNING") as records:
                unpack_archive(archive, root / "current")
            self.assertEqual(len(records.output), 2)
            self.assertEqual(
                sorted(path.relative_to(root / "current").as_posix()
                       for path in (root / "current").rglob("*.jpg")), sorted(valid_names)
            )
            for name in valid_names:
                self.assertEqual((root / "current" / name).read_bytes(),
                                 (root / "previous" / name).read_bytes())

    def test_tar_keeps_hard_link_to_file_and_skips_missing_target(self):
        with tempfile.TemporaryDirectory() as workdir:
            root = Path(workdir)
            archive = root / "dataset.tar"
            with tarfile.open(archive, "w") as output:
                entry = tarfile.TarInfo("annotation.json")
                entry.size = 2
                output.addfile(entry, io.BytesIO(b"{}"))
                for name, target in (("hard.json", "annotation.json"), ("ignore", "missing")):
                    link = tarfile.TarInfo(name)
                    link.type = tarfile.LNKTYPE
                    link.linkname = target
                    output.addfile(link)
            with self.assertLogs(level="WARNING") as records:
                unpack_archive(archive, root / "target")
            self.assertIn("missing", records.output[0])
            self.assertTrue((root / "target/hard.json").samefile(root / "target/annotation.json"))
            self.assertFalse((root / "target/ignore").exists())

    def test_split_uppercase_zip_loads_without_overwriting_other_files(self):
        with tempfile.TemporaryDirectory() as workdir:
            root = Path(workdir)
            blob = io.BytesIO()
            with zipfile.ZipFile(blob, "w") as output:
                output.writestr("annotation.json", b"{}")
            data = blob.getvalue()
            (root / "dataset.ZIP.001").write_bytes(data[:50])
            (root / "dataset.ZIP.002").write_bytes(data[50:])
            (root / "combined.ZIP").write_bytes(b"not a part")
            unpack_archive(root / "dataset.ZIP.001", root / "target", False, True, 1)
            asyncio.run(unpack_archive_async(root / "dataset.ZIP.001", root / "async", False, True, 1))
            self.assertEqual((root / "async/annotation.json").read_bytes(), b"{}")
            self.assertEqual((root / "target/annotation.json").read_bytes(), b"{}")
            self.assertEqual((root / "combined.ZIP").read_bytes(), b"not a part")

    def test_zip_does_not_follow_links_in_the_destination(self):
        with tempfile.TemporaryDirectory() as workdir:
            root = Path(workdir)
            archive = root / "dataset.zip"
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("dataset/annotation.json", b"{}")
            (root / "target").mkdir()
            (root / "outside").mkdir()
            (root / "target/dataset").symlink_to(root / "outside", target_is_directory=True)
            with self.assertLogs(level="WARNING"):
                unpack_archive(archive, root / "target")
            self.assertFalse((root / "outside/annotation.json").exists())


    def test_github_download_keeps_links_within_the_repository(self):
        with tempfile.TemporaryDirectory() as workdir:
            root = Path(workdir)
            repo = root / "example-master"
            (repo / "subdir").mkdir(parents=True)
            (repo / "README").write_bytes(b"documentation")
            (repo / "subdir/doc").symlink_to("../README")
            archive_path = root / "source.tar.gz"
            with tarfile.open(archive_path, "w:gz") as archive:
                archive.add(repo, arcname=repo.name)
            dest = root / "out"
            dest.mkdir()

            def download_fixture(_url, tar_path, *_args):
                shutil.copyfile(archive_path, tar_path)

            with patch.object(github_utils, "download_tar", download_fixture):
                github_utils.download("https://example.test/repo", dest)
            self.assertTrue((dest / "subdir/doc").is_symlink())
            self.assertEqual((dest / "subdir/doc").read_bytes(), b"documentation")

    def test_tar_links_and_names_stay_inside_the_destination(self):
        for kind, name, target, written in (
            (tarfile.SYMTYPE, "folder", "../outside", "folder/new.json"),
            (tarfile.SYMTYPE, "file.json", "../outside/keep.json", "file.json"),
            (tarfile.LNKTYPE, "file.json", "../outside/keep.json", "file.json"),
            (None, None, None, "../outside/new.json"),
        ):
            with self.subTest(kind=kind, written=written), tempfile.TemporaryDirectory() as workdir:
                root = Path(workdir)
                (root / "outside").mkdir()
                (root / "outside/keep.json").write_bytes(b"original")
                archive = root / "dataset.tar"
                with tarfile.open(archive, "w") as output:
                    if kind is not None:
                        link = tarfile.TarInfo(name)
                        link.type, link.linkname = kind, target
                        output.addfile(link)
                    for path in (written, "ok.json"):
                        entry = tarfile.TarInfo(path)
                        entry.size = 2
                        output.addfile(entry, io.BytesIO(b"{}"))
                unpack_archive(archive, root / "target")
                self.assertEqual([p.name for p in (root / "outside").iterdir()], ["keep.json"])
                self.assertEqual((root / "outside/keep.json").read_bytes(), b"original")
                self.assertEqual((root / "target/ok.json").read_bytes(), b"{}")


    def test_unreadable_archives_raise_the_errors_of_shutil(self):
        with tempfile.TemporaryDirectory() as workdir:
            root = Path(workdir)
            for name in ("bad.zip", "bad.tar", "bad.tar.gz", "bad.xyz"):
                with self.subTest(name=name):
                    (root / name).write_bytes(b"not an archive" * 100)
                    with self.assertRaises(shutil.ReadError) as previous:
                        shutil.unpack_archive(str(root / name), str(root / "previous"))
                    with self.assertRaises(shutil.ReadError) as current:
                        unpack_archive(str(root / name), str(root / "current"))
                    self.assertEqual(str(current.exception), str(previous.exception))


if __name__ == "__main__":
    unittest.main()
