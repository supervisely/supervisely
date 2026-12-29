import asyncio
import gzip
import lzma
import os
import shutil
import tarfile
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple, Union

from tqdm import tqdm

from supervisely import fs
from supervisely._utils import is_production
from supervisely.api.api import Api
from supervisely.app import get_data_dir
from supervisely.convert.audio.audio_converter import AudioConverter
from supervisely.convert.image.csv.csv_converter import CSVConverter
from supervisely.convert.image.high_color.high_color_depth import (
    HighColorDepthImageConverter,
)
from supervisely.convert.image.image_converter import ImageConverter
from supervisely.convert.mesh.mesh_converter import MeshConverter
from supervisely.convert.pointcloud.pointcloud_converter import PointcloudConverter
from supervisely.convert.pointcloud_episodes.pointcloud_episodes_converter import (
    PointcloudEpisodeConverter,
)
from supervisely.convert.video.video_converter import VideoConverter
from supervisely.convert.volume.dicom.dicom_converter import DICOMConverter
from supervisely.convert.volume.volume_converter import VolumeConverter
from supervisely.io.env import team_id as env_team_id
from supervisely.io.fs import (
    JUNK_FILES,
    _ArchiveUnpackError,
    dir_exists,
    file_exists,
    get_file_name,
    is_archive,
    list_files_recursively,
    mkdir,
    remove_dir,
    remove_junk_from_dir,
    silent_remove,
    touch,
    unpack_archive,
)
from supervisely.project.project import Project
from supervisely.project.project_settings import LabelingInterface
from supervisely.project.project_type import ProjectType
from supervisely.sly_logger import logger
from supervisely.task.progress import Progress


def _lazy_attribute(name: str, factory):
    """An instance attribute created on first use, so that an ImportManager built without
    __init__ (ImportManager.__new__ in tests, a subclass with its own __init__) has it too."""

    def get(self):
        if name not in self.__dict__:
            self.__dict__[name] = factory()
        return self.__dict__[name]

    def set_(self, value):
        self.__dict__[name] = value

    return property(get, set_)


class ImportManager:
    """Manages import of external data (archives, folders) into Supervisely projects via modality-specific converters."""

    # input bookkeeping, see __init__
    _input_roots = _lazy_attribute("_input_roots", list)
    _staged_paths = _lazy_attribute("_staged_paths", set)
    _remote_dirs = _lazy_attribute("_remote_dirs", dict)
    _unpacked_dirs = _lazy_attribute("_unpacked_dirs", dict)
    _input_root_names = _lazy_attribute("_input_root_names", dict)
    _input_save_paths = _lazy_attribute("_input_save_paths", dict)
    _input_sources = _lazy_attribute("_input_sources", dict)  # local path -> input as given

    def __init__(
        self,
        input_data: Union[str, List[str]],
        project_type: ProjectType,
        team_id: Optional[int] = None,
        labeling_interface: LabelingInterface = LabelingInterface.DEFAULT,
        upload_as_links: bool = False,
        anonymize_dicom: Optional[bool] = None,
        folders_as_datasets: Optional[bool] = None,
    ):
        """:param input_data: Path(s) to input data (archives or directories).
        :type input_data: Union[str, List[str]]
        :param project_type: Project modality (IMAGES, VIDEOS, etc.).
        :type project_type: ProjectType
        :param team_id: Team ID for upload. Defaults to env.
        :type team_id: int, optional
        :param labeling_interface: Labeling interface preset.
        :type labeling_interface: LabelingInterface
        :param upload_as_links: If True, upload as links.
        :type upload_as_links: bool
        :param anonymize_dicom: Replace PatientID and PatientName of DICOM volumes with
            "anonymized". None keeps the converter default (on).
        :type anonymize_dicom: bool, optional
        :param folders_as_datasets: Images without annotations only: if True, every input folder
            becomes a (nested) dataset and images keep their names within it; if False, all images
            go into the target dataset. None uses
            :data:`~supervisely.convert.image.image_converter.DEFAULT_FOLDERS_AS_DATASETS`.
            Ignored for other modalities and for detected annotation formats.
        :type folders_as_datasets: bool, optional

        :raises ValueError: If team_id invalid or project type unsupported.
        """
        self._api = Api.from_env()
        if team_id is not None:
            team_info = self._api.team.get_info_by_id(team_id)
            if team_info is None:
                raise ValueError(
                    f"Team with id {team_id} does not exist or you do not have access to it."
                )
        else:
            self._team_id = env_team_id()
        self._labeling_interface = labeling_interface
        self._upload_as_links = upload_as_links
        self._remote_files_map = {}
        self._team_files_id_map: dict = {}
        self._modality = project_type

        if isinstance(input_data, str):
            input_data = [input_data]
        # the same input given twice is imported once ("/a/" and "/a" are one folder)
        unique = {}
        for data in input_data:
            if os.path.exists(data):
                key = os.path.normpath(os.path.abspath(data))
            else:
                key = data.rstrip("/") or data
            unique.setdefault(key, data)
        input_data = list(unique.values())

        self._input_data = os.path.abspath(get_data_dir())
        self._input_roots = []  # local path of each input, filled by _prepare_input_data
        self._staged_paths = set()  # local paths given to inputs, see _free_input_path
        self._remote_dirs = {}  # Team Files / cloud folder -> its local folder
        self._unpacked_dirs = {}  # archive -> the folder it was unpacked into
        self._input_save_paths = {}  # remote file -> where _download_input_data saved it
        for data in input_data:
            self._prepare_input_data(data)
        only_archives = {root: self._only_archive_in(root) for root in self._input_roots}
        skipped_archives = self._unpack_archives(self._input_data)
        remove_junk_from_dir(self._input_data)
        self._report_skipped_archives(skipped_archives)
        # a folder rooted at the archive it held is still named after itself
        roots = [self._unpacked_input_root(r, only_archives.get(r)) for r in self._input_roots]
        self._input_root_names = {
            new: os.path.basename(old)
            for old, new in zip(self._input_roots, roots)
            if only_archives.get(old) is not None and new != old
        }
        self._input_roots = roots

        self._converter = self.get_converter()
        if isinstance(self._converter, (HighColorDepthImageConverter, CSVConverter)):
            self._converter.team_id = self._team_id
        if anonymize_dicom is not None and isinstance(self._converter, DICOMConverter):
            self._converter.anonymize = anonymize_dicom
        if folders_as_datasets is not None and isinstance(self._converter, ImageConverter):
            self._converter.folders_as_datasets = folders_as_datasets
        if isinstance(self._converter, ImageConverter):
            self._converter._input_roots = self._input_roots
            self._converter._input_root_names = self._input_root_names

    @property
    def modality(self):
        return self._modality

    @property
    def converter(self):
        return self._converter

    def get_items(self):
        return self._converter.get_items()

    def get_converter(self):
        """Return correct converter"""
        modality_converter_map = {
            ProjectType.IMAGES.value: ImageConverter,
            ProjectType.VIDEOS.value: VideoConverter,
            ProjectType.POINT_CLOUDS.value: PointcloudConverter,
            ProjectType.VOLUMES.value: VolumeConverter,
            ProjectType.POINT_CLOUD_EPISODES.value: PointcloudEpisodeConverter,
            ProjectType.MESHES.value: MeshConverter,
            ProjectType.AUDIO.value: AudioConverter,
        }
        if str(self._modality) not in modality_converter_map:
            raise ValueError(f"Unsupported project type selected: {self._modality}")

        modality_converter = modality_converter_map[str(self._modality)](
            self._input_data,
            self._labeling_interface,
            self._upload_as_links,
            self._remote_files_map,
            self._team_files_id_map,
        )
        return modality_converter.detect_format()

    def upload_dataset(self, dataset_id) -> Optional[int]:
        """Upload converted data to Supervisely"""
        return self.converter.upload_dataset(self._api, dataset_id)

    # def validate_format(self):
    #     raise NotImplementedError

    def _prepare_input_data(self, input_data):
        logger.debug(f"Preparing input data: {input_data}")
        if dir_exists(input_data):
            logger.info(f"Input data is a local directory: {input_data}")
            # return input_data
            dst_dir = self._free_input_path(
                os.path.join(get_data_dir(), os.path.basename(os.path.normpath(input_data)))
            )
            fs.copy_dir_recursively(input_data, dst_dir)
            self._input_sources[dst_dir] = input_data
            self._input_roots.append(dst_dir)
        elif file_exists(input_data):
            logger.info(f"Input data is a local file: {input_data}. Will use its directory")
            # return os.path.dirname(input_data)
            dst_file = self._free_input_path(
                os.path.join(get_data_dir(), os.path.basename(input_data))
            )
            fs.copy_file(input_data, dst_file)
            self._input_sources[dst_file] = input_data
            self._input_roots.append(dst_file)
        elif self._api.storage.exists(self._team_id, input_data):
            if self._upload_as_links and (
                str(self._modality)
                in [
                    ProjectType.IMAGES.value,
                    ProjectType.VIDEOS.value,
                    ProjectType.MESHES.value,
                ]
                or (
                    not self._is_team_files_path(input_data)
                    and self._is_pcap_links_input([input_data])
                )
            ):
                logger.info(f"Input data is a remote file: {input_data}. Scanning...")
                local_path = self._reproduce_remote_files(input_data)
                self._input_roots.append(
                    self._remote_files_path(local_path, os.path.dirname(input_data), input_data)
                )
                return local_path
            else:
                if self._upload_as_links and str(self._modality) == ProjectType.VOLUMES.value:
                    self._scan_remote_files(input_data)
                logger.info(f"Input data is a remote file: {input_data}. Downloading...")
                local_path = self._download_input_data(input_data)
                self._input_roots.append(self._input_save_paths.get(input_data, local_path))
                if self._is_team_files_path(input_data) and str(self._modality) in [
                    ProjectType.POINT_CLOUDS.value,
                    ProjectType.POINT_CLOUD_EPISODES.value,
                ]:
                    self._build_team_files_id_map(input_data, local_path, is_dir=False)
                return local_path
        elif self._api.storage.dir_exists(self._team_id, input_data):
            if self._upload_as_links and (
                str(self._modality)
                in [
                    ProjectType.IMAGES.value,
                    ProjectType.VIDEOS.value,
                    ProjectType.POINT_CLOUDS.value,
                    ProjectType.MESHES.value,
                ]
                or (
                    not self._is_team_files_path(input_data)
                    and self._is_pcap_links_input(
                        [
                            f.path
                            for f in self._api.storage.list(
                                self._team_id, input_data, include_folders=False
                            )
                        ]
                    )
                )
            ):
                logger.info(f"Input data is a remote directory: {input_data}. Scanning...")
                local_path = self._reproduce_remote_files(input_data, is_dir=True)
                self._input_roots.append(local_path)
                return local_path
            else:
                if self._upload_as_links and str(self._modality) == ProjectType.VOLUMES.value:
                    self._scan_remote_files(input_data, is_dir=True)
                logger.info(f"Input data is a remote directory: {input_data}. Downloading...")
                local_path = self._download_input_data(input_data, is_dir=True)
                self._input_roots.append(local_path)
                if self._is_team_files_path(input_data) and str(self._modality) in [
                    ProjectType.POINT_CLOUDS.value,
                    ProjectType.POINT_CLOUD_EPISODES.value,
                ]:
                    self._build_team_files_id_map(input_data, local_path, is_dir=True)
                return local_path
        else:
            raise RuntimeError(f"Input data not found: {input_data}")

    _CLOUD_STORAGE_PREFIXES = ("s3://", "azure://", "google://", "agent://", "fs://")

    # point cloud files whose presence keeps a remote folder on the download path
    _NOT_PCAP_POINTCLOUD_EXTS = (".pcd", ".ply", ".las", ".laz", ".bin", ".bag")

    def _is_pcap_links_input(self, remote_paths: List[str]) -> bool:
        """Point clouds or episodes from lidar pcap captures, to be linked rather than downloaded.

        A capture is one file with many frames, so its items can reference it where it is. A folder
        that also holds other point cloud files keeps the usual path, which downloads it.
        """
        if str(self._modality) not in [
            ProjectType.POINT_CLOUDS.value,
            ProjectType.POINT_CLOUD_EPISODES.value,
        ]:
            return False
        exts = [os.path.splitext(path)[1].lower() for path in remote_paths]
        return ".pcap" in exts and not any(ext in self._NOT_PCAP_POINTCLOUD_EXTS for ext in exts)

    def _is_team_files_path(self, path: str) -> bool:
        return not any(path.startswith(prefix) for prefix in self._CLOUD_STORAGE_PREFIXES)

    def _build_team_files_id_map(self, remote_path: str, local_path: str, is_dir: bool = False):
        """Build {local_abs_path: (file_id, remote_path)} for all files from Team Files."""
        if is_dir:
            files = self._api.storage.list(self._team_id, remote_path, include_folders=False)
            dir_path = remote_path.rstrip("/")
            for file in files:
                if not hasattr(file, "id") or file.id is None:
                    continue
                new_local = os.path.abspath(file.path.replace(dir_path, local_path))
                self._team_files_id_map[new_local] = (file.id, file.path)
        else:
            file_info = self._api.storage.get_info_by_path(self._team_id, remote_path)
            if file_info and hasattr(file_info, "id") and file_info.id is not None:
                self._team_files_id_map[os.path.abspath(local_path)] = (
                    file_info.id,
                    remote_path,
                )

    def _download_input_data(self, remote_path, is_dir=False):
        """Download input data from Supervisely"""

        if not is_dir:
            local_path = self._files_dir()
            mkdir(local_path, remove_content_if_exists=False)
            save_path = self._free_input_path(
                os.path.join(local_path, os.path.basename(remote_path))
            )
            mkdir(os.path.dirname(save_path), remove_content_if_exists=False)
            self._input_save_paths[remote_path] = save_path
            self._input_sources[save_path] = remote_path
        else:
            local_path = save_path = self._local_dir_of_remote(remote_path)
            self._input_sources[local_path] = remote_path
            mkdir(os.path.dirname(local_path), remove_content_if_exists=False)

        if not is_dir:
            files_size = self._api.storage.get_info_by_path(self._team_id, remote_path).sizeb
            progress, progress_cb = self._get_progress(files_size)
            self._api.storage.download(
                self._team_id, remote_path, save_path, progress_cb=progress_cb
            )
            if not is_production():
                progress.close()
        else:
            directory_size = self._api.storage.get_directory_size(self._team_id, remote_path)
            progress, progress_cb = self._get_progress(directory_size)
            if self._api.storage.is_on_agent(remote_path):
                self._api.storage.download_directory(
                    self._team_id, remote_path, local_path, progress_cb=progress_cb
                )
            else:
                self._download_directory(remote_path, local_path, progress_cb)
            if not is_production():
                progress.close()

        return local_path

    def _inside_staged(self, path: str) -> bool:
        return any(path == p or path.startswith(p + os.sep) for p in self._staged_paths)

    def _files_dir(self) -> str:
        """Local folder for single remote files: <data>/Import data, or <data>/input_<n>/Import
        data when a folder input of this import already is (or holds) that folder."""
        path = os.path.abspath(os.path.join(get_data_dir(), "Import data"))
        n = 2
        while self._inside_staged(path):
            path = os.path.abspath(os.path.join(get_data_dir(), f"input_{n}", "Import data"))
            n += 1
        return path

    def _free_input_path(self, path: str) -> str:
        """Local path for an input: path itself, or <parent>/input_<n>/<name> when another
        input of this import already has it, so that inputs of the same name never merge and
        each is still named after itself. A path that is not inside the data folder is moved
        into it first. What is left on disk from an earlier import is overwritten as before."""

        def _taken(candidate: str) -> bool:
            # an input folder named input_2 holds the input moved to input_2/<name>, too
            return any(
                p == candidate or p.startswith(candidate + os.sep) for p in self._staged_paths
            )

        data_dir = os.path.abspath(get_data_dir())
        path = os.path.abspath(path)
        if not path.startswith(data_dir + os.sep):
            # never the data folder itself, which holds every input, nor a path next to it
            name = os.path.basename(path) if path != data_dir else ""
            path = os.path.join(data_dir, name or self._ROOT_DIR_NAME)
        if _taken(path):
            parent, name = os.path.split(path)
            n = 2
            while _taken(os.path.join(parent, f"input_{n}")):
                n += 1
            path = os.path.join(parent, f"input_{n}", name)
        self._staged_paths.add(path)
        return path

    # local folder name of the Team Files root, which has no name of its own
    _ROOT_DIR_NAME = "root"

    def _local_dir_of_remote(self, remote_dir: str) -> str:
        """Local folder of a Team Files or cloud folder; the same one for the same remote folder."""
        remote_dir = remote_dir.rstrip("/")
        if remote_dir not in self._remote_dirs:
            name = os.path.basename(remote_dir) or self._ROOT_DIR_NAME
            local_dir = os.path.join(get_data_dir(), name)
            self._remote_dirs[remote_dir] = self._free_input_path(local_dir)
        return self._remote_dirs[remote_dir]

    @staticmethod
    def _remote_files_path(local_dir: str, remote_dir: str, remote_path: str) -> str:
        """Local path of a remote file under the local folder of remote_dir."""
        remote_dir = remote_dir.rstrip("/")
        if not remote_path.startswith(remote_dir + "/"):
            return remote_path.replace(remote_dir, local_dir)
        return os.path.join(local_dir, remote_path[len(remote_dir) + 1 :])

    def _download_directory(self, remote_path: str, local_path: str, progress_cb) -> None:
        """Download a Team Files or cloud storage folder with one request per file.

        Downloading a folder as one archive is a single request for all of it, which a gateway
        timeout cuts once the folder is large enough.
        """
        # On a loop of its own in a thread of its own: a loop may already be running in this one
        # (a notebook cell, an async handler), and run_coroutine would wait for it forever.
        loop = asyncio.new_event_loop()
        task = loop.create_task(
            self._api.storage.download_directory_async(
                self._team_id, remote_path, local_path, progress_cb=progress_cb
            )
        )
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(loop.run_until_complete, task)
                try:
                    future.result()
                except BaseException:
                    # an interrupt lands here with the downloads still running: stop them first
                    loop.call_soon_threadsafe(task.cancel)
                    raise
        finally:
            if not loop.is_running():  # a second interrupt can leave the worker still cancelling
                loop.close()
        mkdir(local_path)  # an empty folder downloads nothing, and the import still needs one

    def _scan_remote_files(self, remote_path, is_dir=False):
        """
        Scan remote directory. Collect local-remote paths mapping
        Will be used to save relations between uploaded files and remote files (for volumes).
        """

        dir_path = remote_path.rstrip("/") if is_dir else os.path.dirname(remote_path)
        local_path = self._local_dir_of_remote(dir_path)

        if is_dir:
            files = self._api.storage.list(self._team_id, remote_path, include_folders=False)
        else:
            files = [self._api.storage.get_info_by_path(self._team_id, remote_path)]

        unique_directories = set()
        for file in files:
            new_path = self._remote_files_path(local_path, dir_path, file.path)
            self._remote_files_map[new_path] = file.path
            unique_directories.add(str(Path(file.path).parent))

        logger.info(f"Scanned remote directories:\n   - " + "\n   - ".join(unique_directories))
        return local_path

    def _reproduce_remote_files(self, remote_path, is_dir=False):
        """
        Scan remote directory and create dummy structure locally.
        Will be used to detect annotation format (by dataset structure) remotely.
        """

        dir_path = remote_path.rstrip("/") if is_dir else os.path.dirname(remote_path)
        local_path = self._local_dir_of_remote(dir_path)
        mkdir(local_path, remove_content_if_exists=False)

        if is_dir:
            files = self._api.storage.list(self._team_id, remote_path, include_folders=False)
        else:
            files = [self._api.storage.get_info_by_path(self._team_id, remote_path)]

        unique_directories = set()
        for file in files:
            new_path = self._remote_files_path(local_path, dir_path, file.path)
            self._remote_files_map[new_path] = file.path
            Path(new_path).parent.mkdir(parents=True, exist_ok=True)
            unique_directories.add(str(Path(file.path).parent))
            touch(new_path)

        logger.info(f"Scanned remote directories:\n   - " + "\n   - ".join(unique_directories))
        return local_path

    # what reading a damaged zip or tar raises, directly or wrapped by shutil
    _CORRUPT_ARCHIVE_ERRORS = (
        shutil.ReadError,
        tarfile.TarError,
        zipfile.BadZipFile,
        EOFError,
        zlib.error,
        gzip.BadGzipFile,
        lzma.LZMAError,
    )

    # archives that cannot be unpacked; is_archive knows them only when the system has
    # /etc/mime.types, which the import images do not
    _UNSUPPORTED_ARCHIVE_EXTS = (".7z", ".rar")

    def _unpack_archives(self, local_path) -> List[Tuple[str, Exception]]:
        """Unpack if input data contains an archive.

        An archive that cannot be unpacked is left in place and skipped, and whatever
        it extracted before failing is removed.

        :returns: (path, error) of each skipped archive.
        """

        skipped = []
        if self._upload_as_links:
            return skipped
        new_paths_to_scan = [local_path]
        while len(new_paths_to_scan) > 0:
            archives = []
            path = new_paths_to_scan.pop()
            for root, _, files in os.walk(path):
                if Path(root).name == Project.blob_dir_name:
                    logger.info(f"Skip unpacking archive in blob dir: {root}")
                    continue
                for file in files:
                    file_path = os.path.join(root, file)
                    if self._is_archive_name(file):
                        new_path = self._archive_unpack_dir(file_path)
                        new_path_existed = os.path.exists(new_path)
                        try:
                            unpack_archive(file_path, new_path)
                            archives.append(file_path)
                            new_paths_to_scan.append(new_path)
                            self._unpacked_dirs[file_path] = new_path
                            self._input_sources[new_path] = self._shown_path(file_path)
                        except Exception as e:
                            logger.error(f"Error while unpacking '{file}': {repr(e)}")
                            skipped.append((file_path, e))
                            # a broken archive is skipped whole, not imported in part; a folder
                            # that was already there holds other input and is kept
                            if not new_path_existed:
                                remove_dir(new_path)

            for archive in archives:
                silent_remove(archive)
        return skipped

    # longest first, so that ".tar.gz" wins over ".gz"
    _ARCHIVE_SUFFIXES = tuple(
        sorted(
            {ext for _, exts, _ in shutil.get_unpack_formats() for ext in exts}
            | {".tar.zst", ".tzst", *_UNSUPPORTED_ARCHIVE_EXTS},
            key=len,
            reverse=True,
        )
    )

    def _archive_unpack_dir(self, archive_path: str) -> str:
        """Folder an archive is unpacked into: its path without the archive suffix
        ("2024.01.05.zip" -> "2024.01.05"). An input archive gets a folder of its own when
        another input has that path (see _free_input_path); an archive inside an input folder
        is unpacked into a folder of the same name next to it, as before, or into
        "<name>_<n>" when that name is a file ("photo.jpg.zip" next to "photo.jpg")."""
        name = os.path.basename(archive_path)
        suffix = next(
            (s for s in self._ARCHIVE_SUFFIXES if name.lower().endswith(s) and len(s) < len(name)),
            os.path.splitext(name)[1],
        )
        path = archive_path[: len(archive_path) - len(suffix)]
        if archive_path in self._input_roots:
            return self._free_input_path(path)
        if os.path.isfile(path):
            n = 2
            while os.path.exists(f"{path}_{n}"):
                n += 1
            path = f"{path}_{n}"
        return path

    def _is_archive_name(self, name: str) -> bool:
        """Whether _unpack_archives treats a file of this name as an archive."""
        # lowercase: mimetypes misses an upper-case compression suffix (DATA.TAR.GZ)
        return is_archive(file_path=name.lower()) or name.lower().endswith(
            self._UNSUPPORTED_ARCHIVE_EXTS
        )

    def _only_archive_in(self, root: str) -> Optional[str]:
        """The archive that is the only file in an input folder (junk aside), else None."""
        if not os.path.isdir(root):
            return None
        # junk as remove_junk_from_dir sees it, which removes it right after unpacking
        files = [
            path
            for path in list_files_recursively(root)
            if not any(
                get_file_name(part) in JUNK_FILES
                for part in Path(os.path.relpath(path, root)).parts
            )
        ]
        if len(files) == 1 and self._is_archive_name(os.path.basename(files[0])):
            return files[0]
        return None

    def _unpacked_input_root(self, root: str, only_archive: Optional[str] = None) -> str:
        """An input archive that was unpacked (and removed) is the folder it was unpacked into.
        So is an input folder whose only file was an archive (only_archive), as Import Images
        takes the contents of the one archive in a selected folder as the root."""
        if not os.path.exists(root) and os.path.isdir(self._unpacked_dirs.get(root, "")):
            return self._unpacked_dirs[root]
        if only_archive is not None and os.path.isdir(self._unpacked_dirs.get(only_archive, "")):
            return self._unpacked_dirs[only_archive]
        return root

    def _shown_path(self, path: str) -> str:
        """A local path as the user knows it: the input it came from, and where in it."""
        for local in sorted(self._input_sources, key=len, reverse=True):
            source = self._input_sources[local]
            if path == local:
                return source
            if path.startswith(local + os.sep):
                inner = os.path.relpath(path, local).replace(os.sep, "/")
                return source.rstrip("/\\") + "/" + inner
        return os.path.relpath(path, self._input_data).replace(os.sep, "/")

    def _report_skipped_archives(self, skipped: List[Tuple[str, Exception]]) -> None:
        """Fail if only archives that could not be unpacked were given, warn otherwise."""

        if not skipped:
            return
        unpack_exts = [ext for _, exts, _ in shutil.get_unpack_formats() for ext in exts]
        reasons = []
        archives = [path for path, _ in skipped] + list(self._unpacked_dirs)
        names = [os.path.basename(path) for path in archives]
        for path, error in skipped:
            name = os.path.basename(path)
            if names.count(name) > 1:  # say which one
                name = self._shown_path(path)
            details = str(error).replace(path, name).replace(self._input_data + os.sep, "")
            if not name.lower().endswith(tuple(unpack_exts)):
                reasons.append(
                    f"'{name}' is not a supported archive format. Use a zip or tar archive instead."
                )
            elif isinstance(error, self._CORRUPT_ARCHIVE_ERRORS):
                reasons.append(
                    f"'{name}' is corrupt or incomplete ({details}). Upload the archive again."
                )
            else:
                reasons.append(f"'{name}' could not be unpacked ({details}).")

        skipped_paths = {path for path, _ in skipped}
        if all(f in skipped_paths for f in list_files_recursively(self._input_data)):
            what = "the archive" if len(skipped) == 1 else "the archives"
            raise _ArchiveUnpackError(
                f"Nothing to import: {what} could not be unpacked. " + " ".join(reasons)
            )
        logger.warning(
            f"Skipped {len(skipped)} archive(s) that could not be unpacked, "
            "importing the rest of the data. " + " ".join(reasons)
        )

    def _get_progress(
        self,
        total: int,
        message: str = "Downloading...",
        is_size: bool = True,
    ) -> tuple:
        if is_production():
            progress = Progress(message, total, is_size=is_size)
            progress_cb = progress.iters_done_report
        else:
            progress = tqdm(
                total=total, desc=message, unit="B" if is_size else "it", unit_scale=is_size
            )
            progress_cb = progress.update
        return progress, progress_cb
