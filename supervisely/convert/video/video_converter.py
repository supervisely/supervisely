import math
import os
import subprocess
from typing import Dict, Optional, Tuple, Union

import cv2
import magic

from supervisely import (
    Api,
    KeyIdMap,
    Progress,
    VideoAnnotation,
    batched,
    generate_free_name,
    is_development,
    logger,
)
from supervisely.convert.base_converter import BaseConverter
from supervisely.io.fs import (
    get_file_ext,
    get_file_name,
    get_file_name_with_ext,
    get_file_size,
    silent_remove,
)
from supervisely.project.project_settings import LabelingInterface
from supervisely.video.video import ALLOWED_VIDEO_EXTENSIONS, get_info


_FFMPEG_DEFAULT_THREADS = 2
_FFMPEG_MAX_THREADS = 4
_CGROUP_V2_CPU_MAX = "/sys/fs/cgroup/cpu.max"
_CGROUP_V1_CPU_DIRS = ("/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct")


def _read_cpu_quota() -> Optional[float]:
    """CPUs allowed by the container's cgroup CPU quota, or None if there is no quota."""
    try:  # cgroup v2
        with open(_CGROUP_V2_CPU_MAX) as f:
            quota, period = f.read().split()[:2]
        if quota == "max" or int(period) <= 0:
            return None
        return int(quota) / int(period)
    except (OSError, ValueError):
        pass
    for cgroup_dir in _CGROUP_V1_CPU_DIRS:  # cgroup v1
        try:
            with open(os.path.join(cgroup_dir, "cpu.cfs_quota_us")) as f:
                quota = int(f.read())
            with open(os.path.join(cgroup_dir, "cpu.cfs_period_us")) as f:
                period = int(f.read())
        except (OSError, ValueError):
            continue
        if quota <= 0 or period <= 0:
            return None
        return quota / period
    return None


def _file_stamp(path: str) -> Optional[Tuple[int, int]]:
    """(mtime_ns, size) of a file, or None if it does not exist."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _get_ffmpeg_threads() -> int:
    """Thread count for ffmpeg: the container's CPU quota, capped, since ffmpeg and x264
    otherwise size their threads (and frame buffers) from the host's CPU count."""
    cpus = _read_cpu_quota()
    if cpus is None or cpus <= 0:
        return _FFMPEG_DEFAULT_THREADS
    return max(1, min(_FFMPEG_MAX_THREADS, math.ceil(cpus)))


class VideoConverter(BaseConverter):
    """Base converter for video projects (uploads videos and optional video annotations to Supervisely)."""

    allowed_exts = ALLOWED_VIDEO_EXTENSIONS + [".mpg"]
    base_video_extension = ".mp4"
    modality = "videos"

    class Item(BaseConverter.BaseItem):
        """Video item with cached shape/frame count and optional annotation/meta for upload."""

        def __init__(
            self,
            item_path,
            ann_data=None,
            shape=None,
            custom_data=None,
            frame_count=None,
            metadata=None,
        ):
            """
            :param item_path: Path to video file.
            :type item_path: str
            :param ann_data: Annotation path or data.
            :type ann_data: str, optional
            :param shape: (height, width). Inferred from video if None.
            :type shape: tuple, optional
            :param custom_data: Extra data.
            :type custom_data: dict, optional
            :param frame_count: Frame count. Inferred if None.
            :type frame_count: int, optional
            :param metadata: Optional metadata path.
            :type metadata: str, optional
            """
            self._path = item_path
            self._name: str = None
            self._ann_data = ann_data
            self._metadata = metadata
            self._type = "video"
            if shape is None:
                vcap = cv2.VideoCapture(item_path)
                if vcap.isOpened():
                    width = int(vcap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(vcap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    self._shape = (height, width)
                    self._frame_count = int(vcap.get(cv2.CAP_PROP_FRAME_COUNT))
            else:
                self._shape = shape
                self._frame_count = frame_count
            self._custom_data = custom_data if custom_data is not None else {}

        @property
        def shape(self) -> Tuple[int, int]:
            return self._shape

        @shape.setter
        def shape(self, shape: Optional[Tuple[int, int]] = None):
            self._shape = shape if shape is not None else [None, None]

        @property
        def frame_count(self) -> int:
            return self._frame_count

        @frame_count.setter
        def frame_count(self, frame_count: int):
            self._frame_count = frame_count

        @property
        def name(self) -> str:
            if self._name is not None:
                return self._name
            return get_file_name_with_ext(self._path)

        @name.setter
        def name(self, name: str):
            self._name = name

        @property
        def metadata(self) -> Optional[str]:
            return self._metadata

        @metadata.setter
        def metadata(self, metadata: Optional[str]):
            self._metadata = metadata

        def create_empty_annotation(self) -> VideoAnnotation:
            return VideoAnnotation(self._shape, self._frame_count)

    def __init__(
        self,
        input_data: str,
        labeling_interface: Optional[Union[LabelingInterface, str]],
        upload_as_links: bool,
        remote_files_map: Optional[Dict[str, str]] = None,
        team_files_id_map: Optional[Dict[str, Tuple[int, str]]] = None,
    ):
        """See :class:`~supervisely.convert.base_converter.BaseConverter` for params."""
        super().__init__(
            input_data, labeling_interface, upload_as_links, remote_files_map, team_files_id_map
        )
        self._key_id_map: KeyIdMap = None

    @property
    def format(self):
        return self._converter.format

    @property
    def ann_ext(self):
        return None

    @property
    def key_file_ext(self):
        return None

    @staticmethod
    def validate_ann_file(ann_path, meta=None):
        return False

    def upload_dataset(
        self,
        api: Api,
        dataset_id: int,
        batch_size: int = 10,
        log_progress=True,
    ):
        """Upload converted data to Supervisely"""
        meta, renamed_classes, renamed_tags = self.merge_metas_with_conflicts(api, dataset_id)
        videos_in_dataset = api.video.get_list(dataset_id, force_metadata_for_links=False)
        existing_names = {video_info.name for video_info in videos_in_dataset}

        # check video codecs, mimetypes and convert if needed
        convert_progress, convert_progress_cb = self.get_progress(
            self.items_count, "Preparing videos..."
        )
        for item in self._items:
            item_name, item_path = self.convert_to_mp4_if_needed(item.path)
            item.name = item_name
            item.path = item_path
            convert_progress_cb(1)
        if is_development():
            convert_progress.close()

        has_large_files = False
        size_progress_cb = None
        progress_cb, progress, ann_progress, ann_progress_cb = None, None, None, None
        if log_progress:
            progress, progress_cb = self.get_progress(self.items_count, "Uploading videos...")
            if not self.upload_as_links:
                file_sizes = [get_file_size(item.path) for item in self._items]
                has_large_files = any(
                    [self._check_video_file_size(file_size) for file_size in file_sizes]
                )
                if has_large_files:
                    size_progress_cb = self._get_video_upload_progress()
        batch_size = 1 if has_large_files and not self.upload_as_links else batch_size

        for batch in batched(self._items, batch_size=batch_size):
            item_names = []
            item_paths = []
            item_metas = []
            anns = []
            figures_cnt = 0
            for item in batch:
                item.name = generate_free_name(
                    existing_names, item.name, with_ext=True, extend_used_names=True
                )
                item_paths.append(item.path)
                item_names.append(item.name)

                if isinstance(item.metadata, str):  # path to file
                    from supervisely.io.json import load_json_file

                    item_metas.append(load_json_file(item.metadata))
                elif isinstance(item.metadata, dict):
                    item_metas.append(item.metadata)
                else:
                    item_metas.append({})

                ann = None
                if not self.upload_as_links or self.supports_links:
                    ann = self.to_supervisely(item, meta, renamed_classes, renamed_tags)
                    if ann is not None:
                        figures_cnt += len(ann.figures) + len(ann.static_figures)
                anns.append(ann)

            if self.upload_as_links:
                vid_infos = api.video.upload_links(
                    dataset_id,
                    item_paths,
                    item_names,
                    metas=item_metas,
                    skip_download=True,
                    progress_cb=progress_cb if log_progress else None,
                    force_metadata_for_links=False,
                )
            else:
                vid_infos = api.video.upload_paths(
                    dataset_id,
                    item_names,
                    item_paths,
                    progress_cb=progress_cb if log_progress else None,
                    item_progress=(size_progress_cb if log_progress and has_large_files else None),
                    metas=item_metas,
                )
            vid_ids = [vid_info.id for vid_info in vid_infos]

            if log_progress and has_large_files and figures_cnt > 0:
                ann_progress, ann_progress_cb = self.get_progress(
                    figures_cnt, "Uploading annotations..."
                )

            for vid, ann, item, info in zip(vid_ids, anns, batch, vid_infos):
                if ann is None:
                    ann = VideoAnnotation((info.frame_height, info.frame_width), info.frames_count)
                api.video.annotation.append(vid, ann, progress_cb=ann_progress_cb)

        if log_progress and is_development():
            if progress is not None:
                progress.close()
            if ann_progress is not None:
                ann_progress.close()
        logger.info(f"Dataset ID:{dataset_id} has been successfully uploaded.")

    def convert_to_mp4_if_needed(self, video_path):
        video_name = get_file_name_with_ext(video_path)
        if self.upload_as_links:
            video_path = self.remote_files_map.get(video_path)
            return video_name, video_path
        video_ext = get_file_ext(video_path)
        if video_ext.lower() != video_ext:
            # rename video file to make extension lowercase
            new_video_path = os.path.splitext(video_path)[0] + video_ext.lower()
            os.rename(video_path, new_video_path)
            video_path = new_video_path

        # convert
        output_video_name = f"{get_file_name(video_name)}{self.base_video_extension}"
        output_video_path = os.path.splitext(video_path)[0] + "_h264" + self.base_video_extension

        # read video meta_data
        vid_meta = None
        try:
            vid_meta = get_info(video_path)
            need_video_transc, need_audio_transc = self._check_codecs(vid_meta)
        except:
            need_video_transc, need_audio_transc = True, True

        if not need_video_transc:
            # check if video is already in mp4 format and mime type is `video/mp4`
            if video_path.lower().endswith(".mp4"):
                mime = magic.Magic(mime=True)
                mime_type = mime.from_file(video_path)
                if mime_type == "video/mp4":
                    logger.debug(
                        f'Video "{video_name}" is already in mp4 format, conversion is not required.'
                    )
                    return output_video_name, video_path
                else:
                    need_video_transc = True
            else:
                need_video_transc = True

        # convert videos
        self._convert(
            input_path=video_path,
            output_path=output_video_path,
            need_video_transc=need_video_transc,
            need_audio_transc=need_audio_transc,
            video_meta=vid_meta,
        )
        if os.path.exists(output_video_path):
            logger.info(f"Video {video_name} has been converted.")
            silent_remove(video_path)

        return output_video_name, output_video_path

    def _check_codecs(self, video_meta):
        need_video_transc, need_audio_transc = False, False
        for stream in video_meta["streams"]:
            codec_type = stream["codecType"]
            if codec_type not in ["video", "audio"]:
                continue
            codec_name = stream["codecName"]
            if codec_type == "video" and codec_name not in ["h264", "h265", "hevc", "av1"]:
                logger.info(f"Video codec is not h264/h265/hevc/av1, transcoding is required: {codec_name}")
                need_video_transc = True
            elif codec_type == "audio" and codec_name != "aac":
                logger.info(f"Audio codec is not aac, transcoding is required: {codec_name}")
                need_audio_transc = True
        return need_video_transc, need_audio_transc

    def _convert(
        self, input_path, output_path, need_video_transc, need_audio_transc, video_meta=None
    ):
        video_codec = "libx264" if need_video_transc else "copy"
        audio_codec = "aac" if need_audio_transc else "copy"
        input_args, video_args = [], []
        if need_video_transc:
            threads = str(_get_ffmpeg_threads())
            input_args = ["-threads", threads]
            video_args = ["-threads", threads, "-preset", "veryfast"]
            if self._has_even_dimensions(input_path, video_meta):
                # 8-bit 4:2:0 plays in every browser; 10-bit and 4:4:4 H.264 do not
                video_args += ["-pix_fmt", "yuv420p"]
        previous_output = _file_stamp(output_path)
        logger.info("Converting video...")
        returncode = subprocess.call(
            [
                "ffmpeg",
                "-y",
                *input_args,
                "-i",
                f"{input_path}",
                "-c:v",
                f"{video_codec}",
                *video_args,
                "-c:a",
                f"{audio_codec}",
                "-movflags",
                "+faststart",
                f"{output_path}",
            ]
        )
        if returncode != 0:
            # a failed or killed ffmpeg can leave a truncated file behind;
            # a file that was already there and that ffmpeg never opened is not ours
            if _file_stamp(output_path) != previous_output:
                silent_remove(output_path)
            raise RuntimeError(
                f"Failed to convert video {get_file_name_with_ext(input_path)}: "
                f"ffmpeg exited with code {returncode}."
            )

    @staticmethod
    def _has_even_dimensions(input_path, video_meta) -> bool:
        """4:2:0 needs even width and height; False when the size cannot be read."""
        width = height = None
        for stream in (video_meta or {}).get("streams", []):
            if stream.get("codecType") == "video":
                width = stream.get("originalWidth", stream.get("width"))
                height = stream.get("originalHeight", stream.get("height"))
                break
        if not (isinstance(width, int) and isinstance(height, int)):
            # metadata is missing: read the size from the header, without decoding
            try:
                result = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=width,height",
                        "-of",
                        "csv=p=0",
                        f"{input_path}",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                width, height = (int(v) for v in result.stdout.split()[0].split(",")[:2])
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                return False
        return width % 2 == 0 and height % 2 == 0

    def _check_video_file_size(self, file_size):
        return file_size > 20 * 1024 * 1024  # 20 MB

    def _get_video_upload_progress(self):
        """Byte progress bar shared by every video of the upload, for large files."""
        upload_progress = []

        def _print_progress(delta, upload_progress):
            if len(upload_progress) == 0:
                upload_progress.append(
                    Progress(
                        message="Upload videos...",
                        ext_logger=logger,
                        is_size=True,
                    )
                )
            # increments add up across videos; a large upload sends one video per request,
            # and every request brings its own monitor whose bytes_read starts at zero
            upload_progress[0].iters_done_report(int(delta))

        return lambda m: _print_progress(m, upload_progress)
