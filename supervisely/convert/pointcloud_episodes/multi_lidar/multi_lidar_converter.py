import os
import shutil
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from supervisely._utils import generate_free_name, is_development
from supervisely.io.fs import get_file_ext
from supervisely.api.api import Api
from supervisely.api.module_api import ApiField
from supervisely.convert.base_converter import (
    AvailablePointcloudEpisodesConverters,
    BaseConverter,
)
from supervisely.convert.pointcloud_episodes.multi_lidar.multi_lidar_fusion import (
    CameraView,
    colorize,
    fit_mounts,
    format_report,
    fuse_frame,
    keep_in_range,
    match_frames,
    reference_lidar,
    seen_at,
    spin_in_vehicle,
)
from supervisely.convert.pointcloud_episodes.multi_lidar.multi_lidar_helper import (
    MultiLidarFormatError,
    PointTimesError,
    Recording,
    SpinPoints,
    find_recordings,
    read_recording,
    write_pcd,
)
from supervisely.convert.pointcloud_episodes.pointcloud_episodes_converter import (
    PointcloudEpisodeConverter,
)
from supervisely.pointcloud_annotation.pointcloud_episode_annotation import (
    PointcloudEpisodeAnnotation,
)
from supervisely.project.project_meta import ProjectMeta
from supervisely.sly_logger import logger
from supervisely.video_annotation.key_id_map import KeyIdMap

UPLOAD_BATCH = 10
POINT_CLOUD_EXTENSIONS = (".pcd", ".ply", ".las", ".laz", ".bin")
TIME_CHECK_SPINS = 3  # per lidar, the spins whose per-point times are checked before any upload


@dataclass
class _Shot:
    """A camera's photo for a frame."""

    frame: int  # the camera's frame index
    image: np.ndarray  # undistorted, BGR
    extrinsic: np.ndarray  # 4x4: vehicle frame at the frame's time → camera at ``camera_time``
    K: np.ndarray
    points_time: float  # when the points the camera sees were captured
    camera_time: float


class MultiLidarEpisodesConverter(PointcloudEpisodeConverter):
    """Imports multi-lidar recordings described by a ``calibration.json`` as point cloud episodes.

    A recording is a vehicle's lidars, and optionally cameras and ego motion, over one stretch of
    time. Its ``calibration.json`` lists each lidar (``extrinsics_lidar_to_vehicle`` and where its
    spins are: a parquet of Draco point clouds or a folder of PCD files) and each camera (OpenCV
    intrinsics, ``extrinsics_camera_to_vehicle``, and a video with frame times or a folder of
    images).

    What the import does is set by ``import_options`` in the same file, every step off by default:

    - ``merge_lidars``: one episode per recording, every frame the lidars merged into one point
      cloud in the vehicle frame. Off: one episode per lidar, the points as recorded.
    - ``refine_calibration``: fit each lidar's mount from the overlaps with the other lidars, use
      the fitted mounts, and report the corrections (:attr:`calibration_reports`).
    - ``colorize_from_cameras``: give every point the colour of a camera that sees it.

    Cameras are attached to every frame as related images, undistorted when they have lens
    distortion. Each episode is a dataset; one episode goes to the target dataset.
    """

    class Item(BaseConverter.BaseItem):
        """One recording, by its ``calibration.json``."""

        def __init__(self, recording: Recording):
            super().__init__(recording.calibration_path)
            self.recording = recording
            self._type = "point_cloud_episode"

        def create_empty_annotation(self) -> PointcloudEpisodeAnnotation:
            return PointcloudEpisodeAnnotation()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._is_pcd_episode = True
        self.calibration_reports: Dict[str, List[dict]] = {}
        self._frame_times: Dict[int, float] = {}
        self._camera_misses: Dict[str, int] = {}
        self._unreadable: Dict[str, Tuple[int, str]] = {}  # source → (count, first error)
        self._unreadable_now: set = set()

    def __str__(self) -> str:
        return AvailablePointcloudEpisodesConverters.MULTI_LIDAR

    @property
    def key_file_ext(self) -> str:
        return ".json"

    def validate_format(self) -> bool:
        paths = find_recordings(self._input_data)
        if not paths:
            return False
        self._items = []
        for path in paths:
            recording = read_recording(path)
            # opening the sources checks every path, column and time now, before any upload
            lidars = recording.lidars
            cameras = recording.cameras
            ego = recording.ego
            logger.info(
                f"Multi-lidar recording '{recording.name}': {len(lidars)} lidars, "
                f"{len(cameras)} cameras, {'with' if ego is not None else 'no'} ego motion; "
                f"merge_lidars={recording.options.merge_lidars}, "
                f"refine_calibration={recording.options.refine_calibration}, "
                f"colorize_from_cameras={recording.options.colorize_from_cameras}."
            )
            self._check_times(recording)
            self._check_point_times(recording)
            recording.close()
            self._items.append(self.Item(recording))
        self._warn_unused_files()
        self._meta = ProjectMeta()
        return True

    @staticmethod
    def _check_times(recording: Recording) -> None:
        """Refuse a time unit that gives impossible spin periods; say what the motion data and
        the cameras do not cover."""
        options = recording.options
        reference = reference_lidar(recording)
        lidar = recording.lidars[reference]
        period_ms = lidar.period / 1e3
        # no lidar spins faster than 1 kHz: closer spins mean the times are in a smaller unit
        if len(lidar.spins) > 1 and period_ms < 1.0:
            raise MultiLidarFormatError(
                f"'{recording.name}': lidar '{reference}' spins {period_ms:g} ms apart with "
                f"import_options.time_unit '{options.time_unit}'. Set time_unit to the unit of "
                "the recording's times (s, ms, us or ns)."
            )
        if period_ms > 60000.0:
            raise MultiLidarFormatError(
                f"'{recording.name}': lidar '{reference}' spins {period_ms / 1e3:g} s apart with "
                f"import_options.time_unit '{options.time_unit}'. Set time_unit to the unit of "
                "the recording's times (s, ms, us or ns)."
            )
        if period_ms > 2000.0:
            logger.warning(
                f"'{recording.name}': lidar '{reference}' spins {period_ms / 1e3:g} s apart; if "
                f"that is not so, set import_options.time_unit (now '{options.time_unit}')."
            )
        times = lidar.times
        ego = recording.ego
        if ego is not None:
            step_ms = float(np.median(np.diff(ego.t))) / 1e3
            if not 0.1 <= step_ms <= 60000.0:
                raise MultiLidarFormatError(
                    f"'{recording.name}': the ego motion's poses are {step_ms:g} ms apart. Its "
                    "timestamps must be on the lidars' clock, in import_options.time_unit."
                )
            inside = (times >= ego.t[0]) & (times <= ego.t[-1])
            if not inside.any():
                raise MultiLidarFormatError(
                    f"'{recording.name}': the ego motion's times do not overlap the lidars' times. "
                    "Its timestamps must be on the lidars' clock, in import_options.time_unit."
                )
            if not inside.all():
                logger.warning(
                    f"'{recording.name}': {int((~inside).sum())} of {len(times)} spins of "
                    f"'{reference}' fall outside the ego motion's times; the vehicle's motion "
                    "is not corrected for them."
                )
        for name, camera in recording.cameras.items():
            if np.nanmax(camera.times) < times[0] or np.nanmin(camera.times) > times[-1]:
                logger.warning(
                    f"'{recording.name}': camera '{name}' has no frame within the lidars' times "
                    "and will not be attached. Check its clock and import_options.time_unit."
                )

    @staticmethod
    def _check_point_times(recording: Recording) -> None:
        """Refuse per-point times outside their spins (a unit that is not
        ``import_options.time_unit``) before anything is uploaded: the first spins of each lidar
        are checked, and the import is refused when none that can be read passes. Spins that
        cannot be read are left out later, one by one."""
        for lidar in recording.lidars.values():
            time_error, unreadable = None, None
            for spin in lidar.spins[:TIME_CHECK_SPINS]:
                try:
                    lidar.read(spin)
                    time_error = unreadable = None
                    break
                except PointTimesError as e:
                    time_error = time_error or e
                except MultiLidarFormatError as e:
                    unreadable = unreadable or e
            lidar.close()
            if time_error is not None:
                raise time_error
            if unreadable is not None:
                logger.warning(
                    f"'{recording.name}': the first spins of lidar '{lidar.name}' cannot be read; "
                    f"the spins that cannot be read are left out. The first: {unreadable}"
                )

    def _warn_unused_files(self) -> None:
        """Point cloud files in the upload that no recording uses."""
        used = set()
        for item in self._items:
            for lidar in item.recording.lidars.values():
                if lidar.kind == "pcd":
                    used.update(os.path.realpath(spin.path) for spin in lidar.spins)
        unused = []
        for root, _, files in os.walk(self._input_data):
            for name in files:
                path = os.path.join(root, name)
                if get_file_ext(name).lower() in POINT_CLOUD_EXTENSIONS:
                    if os.path.realpath(path) not in used:
                        unused.append(os.path.relpath(path, self._input_data))
        if unused:
            logger.warning(
                f"{len(unused)} point cloud files are used by no recording (no lidar of a "
                f"calibration.json points to them) and are not imported, e.g. {unused[:3]}."
            )

    def to_supervisely(self, item, meta: ProjectMeta, *args) -> PointcloudEpisodeAnnotation:
        """A recording brings no labels: its episodes start empty."""
        return item.create_empty_annotation()

    # ---- upload ----

    def _groups(self) -> List[Tuple[str, Recording, Optional[str]]]:
        """(dataset name, recording, lidar or None for the merged episode) per episode."""
        several = len(self._items) > 1
        groups, used = [], set()
        for item in self._items:
            recording = item.recording
            if recording.options.merge_lidars:
                names = [(recording.name, None)]
            else:
                names = [
                    (f"{recording.name} {lidar}" if several else lidar, lidar)
                    for lidar in recording.lidar_entries
                ]
            for name, lidar in names:
                groups.append(
                    (generate_free_name(used, name, extend_used_names=True), recording, lidar)
                )
        return groups

    def upload_dataset(self, api: Api, dataset_id: int, batch_size: int = 1, log_progress=True):
        self.merge_metas_with_conflicts(api, dataset_id)
        dataset_info = api.dataset.get_info_by_id(dataset_id)
        groups = self._groups()
        only_one = len(groups) == 1
        used_names = set()
        if not only_one:
            nested = api.dataset.get_list(dataset_info.project_id, parent_id=dataset_id)
            used_names = {ds.name for ds in nested}

        total = 0
        for item in self._items:
            recording = item.recording
            if recording.options.merge_lidars:
                total += len(recording.lidars[reference_lidar(recording)].spins)
            else:
                total += sum(len(lidar.spins) for lidar in recording.lidars.values())
        progress, progress_cb = (None, None)
        if log_progress:
            progress, progress_cb = self.get_progress(total, "Importing lidar frames...")

        mounts_by_recording: Dict[str, Dict[str, np.ndarray]] = {}
        imported = 0
        try:
            for name, recording, lidar in groups:
                mounts = mounts_by_recording.get(recording.calibration_path)
                if mounts is None:
                    mounts = self._mounts(recording)
                    mounts_by_recording[recording.calibration_path] = mounts
                dataset = self._target_dataset(api, dataset_info, name, used_names, only_one)
                added_ids: List[int] = []
                work_dir = tempfile.mkdtemp(prefix="multi-lidar-")
                self._frame_times, self._camera_misses, self._unreadable = {}, {}, {}
                try:
                    if lidar is None:
                        frames = self._upload_merged(
                            api, dataset.id, recording, mounts, work_dir, added_ids, progress_cb
                        )
                    else:
                        frames = self._upload_lidar(
                            api,
                            dataset.id,
                            recording,
                            lidar,
                            mounts,
                            work_dir,
                            added_ids,
                            progress_cb,
                        )
                    self._warn_unreadable(name)
                    if not frames:
                        # every spin of it is unreadable: the episode is left out, the import goes on
                        logger.warning(
                            f"'{name}': no frame of the episode can be read; it is skipped."
                        )
                        self._remove_partial(api, dataset, dataset_info, added_ids)
                        continue
                    frame_times = [time for _, time in sorted(self._frame_times.items())]
                    api.pointcloud_episode.annotation.append(
                        dataset.id,
                        PointcloudEpisodeAnnotation(frames_count=len(frames)),
                        frames,
                        KeyIdMap(),
                    )
                    self._describe(api, dataset.id, recording, lidar, frame_times)
                    self._warn_camera_misses(recording, name, len(frames))
                except Exception:
                    self._remove_partial(api, dataset, dataset_info, added_ids)
                    raise
                finally:
                    shutil.rmtree(work_dir, ignore_errors=True)
                    # the reader of each lidar holds the Parquet page it is in: free it per episode
                    for source in recording.lidars.values():
                        source.close()
                imported += 1
                logger.info(f"Dataset '{dataset.name}' (ID: {dataset.id}) has been uploaded.")
        finally:
            # whatever fails, nothing a recording read stays open or on disk
            for item in self._items:
                item.recording.close()
        if groups and not imported:
            raise MultiLidarFormatError("No episode could be imported: no lidar frame can be read.")
        if progress is not None and is_development():
            progress.close()

    def _mounts(self, recording: Recording) -> Dict[str, np.ndarray]:
        """The lidar mounts to use: as given, or fitted from the data."""
        mounts = {name: lidar.mount for name, lidar in recording.lidars.items()}
        if not recording.options.refine_calibration:
            return mounts
        _, frames, _ = match_frames(recording)
        logger.info(f"Fitting the lidar mounts of '{recording.name}' from {len(frames)} frames...")
        mounts, report = fit_mounts(recording, frames)
        self.calibration_reports[recording.name] = [c.to_json() for c in report]
        if report:
            logger.info(
                f"Lidar mount corrections for '{recording.name}' (fitted minus given, vehicle "
                f"frame; ≤5cm %: share of the lidar's points within 5 cm of the other lidars' "
                f"surfaces, before → after):\n" + format_report(report)
            )
        return mounts

    def _describe(
        self,
        api: Api,
        dataset_id: int,
        recording: Recording,
        lidar: Optional[str],
        frame_times: List[float],
    ):
        """Say what the import did in the dataset's description (when it has none) and in its
        custom data, next to what the dataset already keeps there."""
        options = recording.options
        steps = []
        if lidar is None:
            steps.append(f"{len(recording.lidar_entries)} lidars merged")
        if options.refine_calibration:
            corrections = self.calibration_reports.get(recording.name) or []
            if any(c["applied"] for c in corrections):
                steps.append("lidar mounts fitted from the data")
            else:
                steps.append("lidar mounts kept as given (see mount_corrections)")
        if options.colorize_from_cameras:
            steps.append("points coloured from the cameras")
        description = "Multi-lidar recording" + (": " + ", ".join(steps) if steps else "")
        try:
            info = api.dataset.get_info_by_id(dataset_id)
            custom = dict(getattr(info, "custom_data", None) or {})
            custom["multi_lidar"] = {
                "recording": recording.name,
                "lidar": lidar,
                "merge_lidars": options.merge_lidars,
                "refine_calibration": options.refine_calibration,
                "colorize_from_cameras": options.colorize_from_cameras,
                "mount_corrections": self.calibration_reports.get(recording.name),
                "time_unit": options.time_unit,
                "frame_times": [t / options.to_us for t in frame_times],
            }
            api.dataset.update(
                dataset_id,
                description=None if getattr(info, "description", None) else description,
                custom_data=custom,
            )
        except Exception as e:
            logger.warning(f"Could not describe dataset {dataset_id}: {e!r}")

    def _camera_views(self, recording: Recording, names=None) -> Dict[str, CameraView]:
        """The cameras to attach; one none of whose first frames can be read is left out."""
        views = {}
        for name, camera in recording.cameras.items():
            if names is not None and name not in names:
                continue
            try:
                views[name] = CameraView(camera)
            except MultiLidarFormatError as e:
                logger.warning(f"'{recording.name}': {e}; camera '{name}' is not attached.")
        return views

    def _upload_merged(self, api, dataset_id, recording, mounts, work_dir, added_ids, progress_cb):
        options = recording.options
        reference, frames, missing = match_frames(recording)
        for name, count in missing.items():
            if count:
                logger.warning(
                    f"'{recording.name}': lidar '{name}' has no spin within half a period of "
                    f"{count} of {len(frames)} frames; those frames go without it."
                )
        if recording.ego is None:
            logger.warning(
                f"'{recording.name}': no ego motion, the lidars are merged without "
                "correcting for the vehicle's movement."
            )
        views = self._camera_views(recording)
        color_views = set(options.colorize_cameras or views)
        period = recording.lidars[reference].period
        frame_to_ids: Dict[int, int] = {}
        batch = []
        for frame in frames:
            unreadable: Dict[str, MultiLidarFormatError] = {}
            xyz, intensity, _, times = fuse_frame(recording, frame, mounts, unreadable)
            for lidar, error in unreadable.items():
                self._count_unreadable(f"lidar '{lidar}'", error)
            if len(unreadable) == len(frame.spins):  # no spin of it can be read: left out
                if progress_cb is not None:
                    progress_cb(1)
                continue
            index = len(self._frame_times)
            shots = self._shots(recording, views, xyz, times, frame.time, period)
            self._count_misses(views, shots)
            self._frame_times[index] = frame.time
            rgb = None
            if options.colorize_from_cameras:
                rgb, _ = colorize(
                    xyz,
                    intensity,
                    [
                        (views[c], s.image, s.extrinsic)
                        for c, s in shots.items()
                        if c in color_views
                    ],
                )
            path = os.path.join(work_dir, f"{index:05d}.pcd")
            write_pcd(path, xyz, intensity, rgb)
            batch.append((index, frame.time, path, shots))
            if len(batch) >= UPLOAD_BATCH:
                self._upload_batch(api, dataset_id, batch, frame_to_ids, added_ids, work_dir)
                if progress_cb is not None:
                    progress_cb(len(batch))
                batch = []
        if batch:
            self._upload_batch(api, dataset_id, batch, frame_to_ids, added_ids, work_dir)
            if progress_cb is not None:
                progress_cb(len(batch))
        for view in views.values():
            view.camera.close()
        return frame_to_ids

    def _upload_lidar(
        self, api, dataset_id, recording, name, mounts, work_dir, added_ids, progress_cb
    ):
        options = recording.options
        lidar = recording.lidars[name]
        mount = mounts[name]
        views = self._camera_views(recording)
        color_views = set(options.colorize_cameras or views)
        frame_to_ids: Dict[int, int] = {}
        batch = []
        for spin in lidar.spins:
            try:
                points = lidar.read(spin)
            except MultiLidarFormatError as e:
                self._count_unreadable(f"lidar '{name}'", e)
                if progress_cb is not None:
                    progress_cb(1)
                continue  # the spin is left out of the episode
            index = len(self._frame_times)
            keep = keep_in_range(points.xyz, options.max_range_m)
            points = SpinPoints(
                points.xyz[keep],
                points.intensity[keep],
                None if points.time is None else points.time[keep],
            )
            # points stay in the lidar's frame; cameras and colours see them in the vehicle frame
            in_vehicle = spin_in_vehicle(lidar, spin, points, spin.time, recording.ego, mount)
            shots = self._shots(recording, views, in_vehicle, points.time, spin.time, lidar.period)
            self._count_misses(views, shots)
            self._frame_times[index] = spin.time
            rgb = None
            if options.colorize_from_cameras:
                rgb, _ = colorize(
                    in_vehicle,
                    points.intensity,
                    [
                        (views[c], s.image, s.extrinsic)
                        for c, s in shots.items()
                        if c in color_views
                    ],
                )
            # the uploaded points are as recorded, each where the lidar was when it caught it,
            # not moved to the spin's time: the camera sees them from when the points in its
            # view were caught, through the lidar's mount
            for camera, shot in shots.items():
                shot.extrinsic = (
                    views[camera].extrinsic(shot.points_time, shot.camera_time, recording.ego)
                    @ mount
                )
            unchanged = lidar.kind == "pcd" and rgb is None and options.max_range_m is None
            if unchanged:
                path = spin.path
            else:
                path = os.path.join(work_dir, f"{index:05d}.pcd")
                write_pcd(path, points.xyz, points.intensity, rgb)
            batch.append((index, spin.time, path, shots))
            if len(batch) >= UPLOAD_BATCH:
                self._upload_batch(
                    api, dataset_id, batch, frame_to_ids, added_ids, work_dir, prefix=name
                )
                if progress_cb is not None:
                    progress_cb(len(batch))
                batch = []
        if batch:
            self._upload_batch(
                api, dataset_id, batch, frame_to_ids, added_ids, work_dir, prefix=name
            )
            if progress_cb is not None:
                progress_cb(len(batch))
        for view in views.values():
            view.camera.close()
        return frame_to_ids

    def _count_unreadable(self, source: str, error: Exception) -> None:
        count, first = self._unreadable.get(source, (0, str(error)))
        self._unreadable[source] = (count + 1, first)

    def _warn_unreadable(self, episode: str) -> None:
        for source, (count, first) in self._unreadable.items():
            what = "photos" if source.startswith("camera") else "spins"
            logger.warning(
                f"'{episode}': {count} {what} of {source} cannot be used and are left out. "
                f"The first: {first}"
            )

    def _count_misses(self, views, shots) -> None:
        """Cameras with no photo near the frame (an unreadable photo is counted on its own)."""
        for name in views:
            if name not in shots and name not in self._unreadable_now:
                self._camera_misses[name] = self._camera_misses.get(name, 0) + 1

    def _warn_camera_misses(self, recording: Recording, episode: str, frames: int) -> None:
        for camera, missed in self._camera_misses.items():
            logger.warning(
                f"'{episode}': camera '{camera}' has no frame near {missed} of {frames} frames "
                "of the episode; those frames go without its photo"
                + (" and its colours." if recording.options.colorize_from_cameras else ".")
            )

    def _shots(self, recording, views, xyz, times, t_ref, lidar_period) -> Dict[str, _Shot]:
        """Per camera: the photo nearest to when the points it sees were captured, with the
        extrinsic from the vehicle frame at ``t_ref``. A photo that cannot be read is left out."""
        shots = {}
        self._unreadable_now = set()  # cameras whose photo for this frame cannot be read
        for name, view in views.items():
            camera_period = (
                float(np.nanmedian(np.diff(view.camera.times)))
                if np.count_nonzero(np.isfinite(np.diff(view.camera.times)))
                else 0.0
            )
            max_gap = max(0.5 * lidar_period, 0.5 * camera_period)
            if max_gap <= 0:
                max_gap = np.inf
            t_points = seen_at(view, xyz, times, t_ref)
            try:
                k = view.camera.nearest(t_points, max_gap)
                image = None if k is None else view.image(k)
                if k is not None and image is None:
                    # the video ended before this frame: its time table is cut there
                    k = view.camera.nearest(t_points, max_gap)
                    image = None if k is None else view.image(k)
            except MultiLidarFormatError as e:
                self._count_unreadable(f"camera '{name}'", e)
                self._unreadable_now.add(name)
                continue
            if image is None:
                continue
            t_camera = float(view.camera.times[k])
            E = view.extrinsic(t_ref, t_camera, recording.ego)
            shots[name] = _Shot(k, image, E, view.K, t_points, t_camera)
        return shots

    @staticmethod
    def _upload_batch(api, dataset_id, batch, frame_to_ids, added_ids, work_dir, prefix=None):
        """Add a batch of frames and attach each frame's camera images. The point clouds written
        for the batch (in ``work_dir``) are deleted once uploaded; the recording's own files are
        never touched."""
        import cv2

        names = [
            f"{prefix}_{index:05d}.pcd" if prefix else f"{index:05d}.pcd" for index, *_ in batch
        ]
        paths = [path for _, _, path, _ in batch]
        # the frame index only: the platform keeps no other key here, and its "timestamp" must be
        # an ISO date, which a recording's clock (seconds from the clip start) is not
        metas = [{"frame": index} for index, *_ in batch]
        try:
            infos = api.pointcloud_episode.upload_paths(dataset_id, names, paths, metas=metas)
        finally:
            work_dir = os.path.realpath(work_dir)
            for path in paths:
                if os.path.dirname(os.path.realpath(path)) == work_dir:
                    os.remove(path)
        added_ids.extend(info.id for info in infos)

        image_dir = tempfile.mkdtemp(prefix="multi-lidar-images-")
        try:
            image_paths, image_infos, cameras = [], [], []
            for (index, _, _, shots), info in zip(batch, infos):
                frame_to_ids[index] = info.id
                for camera, shot in shots.items():
                    image, E, K = shot.image, shot.extrinsic, shot.K
                    image_name = f"{index:05d}_{camera}.jpg"
                    image_path = os.path.join(image_dir, f"{info.id}_{image_name}")
                    if not cv2.imwrite(image_path, image, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                        raise RuntimeError(f"Could not write the image of camera '{camera}'")
                    image_paths.append(image_path)
                    cameras.append(camera)
                    image_infos.append(
                        {
                            ApiField.ENTITY_ID: info.id,
                            ApiField.NAME: image_name,
                            ApiField.META: {
                                "deviceId": camera,
                                "sensorsData": {
                                    "extrinsicMatrix": [float(v) for v in E[:3].ravel()],
                                    "intrinsicMatrix": [float(v) for v in K.ravel()],
                                },
                            },
                        }
                    )
            if image_paths:
                hashes = api.pointcloud_episode.upload_related_images(image_paths)
                for image_info, image_hash in zip(image_infos, hashes):
                    image_info[ApiField.HASH] = image_hash
                api.pointcloud_episode.add_related_images(image_infos, cameras)
        finally:
            shutil.rmtree(image_dir, ignore_errors=True)

    @staticmethod
    def _target_dataset(api: Api, dataset_info, name: str, used_names: set, only_one: bool):
        if only_one:
            return dataset_info
        ds_name = generate_free_name(used_names, name, extend_used_names=True)
        return api.dataset.create(
            dataset_info.project_id,
            ds_name,
            change_name_if_conflict=True,
            parent_id=dataset_info.id,
        )

    @staticmethod
    def _remove_partial(api: Api, dataset, dataset_info, added_ids: List[int]) -> None:
        try:
            if dataset.id != dataset_info.id:
                api.dataset.remove(dataset.id)
            elif added_ids:
                api.image.remove_batch(added_ids)
        except Exception as e:
            logger.warning(f"Could not remove the partly imported dataset '{dataset.name}': {e}")
