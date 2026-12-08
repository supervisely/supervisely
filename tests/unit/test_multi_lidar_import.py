"""Multi-lidar recordings: reading them, merging the lidars, fitting their mounts, colouring from
cameras, and the import into point cloud episodes, each step with its flag off and on.

Every recording here is synthetic: a small scene (ground, four walls, two boxes) ray-cast by three
lidars on a vehicle driving an arc, each point captured at its own time, and a camera whose image
paints every pixel with the colour of the surface it sees. So the truth is known exactly: where
every point is, which surface it belongs to, and what colour a camera can honestly give it.
"""

import json
import os
import types

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from supervisely.convert.pointcloud_episodes.multi_lidar.multi_lidar_converter import (
    MultiLidarEpisodesConverter,
)
from supervisely.convert.pointcloud_episodes.multi_lidar.multi_lidar_fusion import (
    CameraView,
    colorize,
    fit_mounts,
    fuse_frame,
    match_frames,
)
from supervisely.convert.pointcloud_episodes.multi_lidar.multi_lidar_helper import (
    ImportOptions,
    MultiLidarFormatError,
    _lzf_decompress,
    find_recordings,
    read_pcd,
    read_recording,
    write_pcd,
)
from supervisely.convert.pointcloud_episodes.pointcloud_episodes_converter import (
    PointcloudEpisodeConverter,
)
from supervisely.project.project_meta import ProjectMeta

# ---------------------------------------------------------------------------------------------
# the synthetic world

SPEED = 8.0  # m/s
YAW_RATE = 0.1  # rad/s
SPIN_S = 0.1
SPINS = 12
CAMERA_FPS = 20.0
CAMERA_SIZE = (640, 480)
CAMERA_F = 400.0

PLANES = [  # normal, offset (n·p = d), surface id
    ((0, 0, 1), 0.0, 1),  # ground
    ((0, 1, 0), 9.0, 2),  # wall left
    ((0, 1, 0), -9.0, 3),  # wall right
    ((1, 0, 0), 45.0, 4),  # wall ahead
    ((1, 0, 0), -30.0, 5),  # wall behind
]
BOXES = [
    ((12, -1.2, 0), (14, 1.2, 2.5), 6),
    ((-12, 2, 0), (-10, 5, 3), 7),
    ((22, -6, 0), (24, -3, 4), 8),
]
SURFACE_COLOURS = {  # RGB
    1: (90, 140, 60),
    2: (40, 70, 200),
    3: (200, 200, 40),
    4: (150, 40, 150),
    5: (40, 180, 180),
    6: (230, 30, 30),
    7: (250, 140, 0),
    8: (120, 120, 250),
}

LIDARS = {  # name: (translation, yaw deg, azimuth range deg, elevation range deg, phase s)
    "roof": ((0.5, 0.0, 1.9), 0.0, (-180, 180), (-25, 5), 0.0),
    "front": ((2.2, 0.0, 0.7), 0.0, (-70, 70), (-25, 15), 0.03),
    "rear": ((-1.0, 0.1, 0.8), 180.0, (-70, 70), (-25, 15), -0.02),
}
CAMERA_MOUNT = ((1.6, 0.0, 1.6), 0.0)  # translation, yaw deg; looks forward


def vehicle_pose(t):
    """Vehicle to world at times ``t`` (s): an arc on flat ground."""
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    yaw = YAW_RATE * t
    x = SPEED / YAW_RATE * np.sin(yaw)
    y = SPEED / YAW_RATE * (1 - np.cos(yaw))
    rot = Rotation.from_euler("z", yaw[:, None])
    return rot, np.stack([x, y, np.zeros_like(x)], 1)


def mount(translation, yaw_deg, pitch_deg=0.0, roll_deg=0.0):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [roll_deg, pitch_deg, yaw_deg], degrees=True).as_matrix()
    T[:3, 3] = translation
    return T


def camera_mount():
    # optical frame (x right, y down, z forward) to vehicle (x forward, y left, z up)
    optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
    T = mount(*CAMERA_MOUNT)
    T[:3, :3] = T[:3, :3] @ optical
    return T


def ray_cast(origins, dirs, max_range=60.0):
    """Nearest surface hit per ray: distance (inf when none) and surface id."""
    n = len(origins)
    best = np.full(n, np.inf)
    ids = np.zeros(n, int)
    with np.errstate(divide="ignore", invalid="ignore"):
        for normal, d, sid in PLANES:
            normal = np.asarray(normal, float)
            t = (d - origins @ normal) / (dirs @ normal)
            ok = (t > 1e-6) & (t < best)
            best[ok], ids[ok] = t[ok], sid
        for lo, hi, sid in BOXES:
            lo, hi = np.asarray(lo, float), np.asarray(hi, float)
            t1, t2 = (lo - origins) / dirs, (hi - origins) / dirs
            near = np.nanmax(np.minimum(t1, t2), axis=1)
            far = np.nanmin(np.maximum(t1, t2), axis=1)
            ok = (near <= far) & (near > 1e-6) & (near < best)
            best[ok], ids[ok] = near[ok], sid
    best[best > max_range] = np.inf
    return best, ids


def sweep(name, k, true_mount):
    """One spin of a lidar: raw points in its frame, intensity, per-point time (s), surface ids."""
    _, _, az_range, el_range, phase = LIDARS[name]
    az = np.radians(np.linspace(*az_range, 540, endpoint=False))
    el = np.radians(np.linspace(*el_range, 24))
    A, E = np.meshgrid(az, el, indexing="ij")
    dirs = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    start = k * SPIN_S + phase
    times = start + (np.repeat(np.arange(len(az)), len(el)) / len(az)) * SPIN_S * 0.95
    rot, pos = vehicle_pose(times)
    world_rot = rot * Rotation.from_matrix(true_mount[:3, :3])
    origins = rot.apply(true_mount[:3, 3]) + pos
    world_dirs = world_rot.apply(dirs)
    dist, ids = ray_cast(origins, world_dirs)
    hit = np.isfinite(dist) & (dist > 1.0)
    local = dirs[hit] * dist[hit, None]
    return local, (ids[hit] * 25.0).astype(np.float32), times[hit], ids[hit], start


def camera_image(t):
    """The camera's picture at time ``t``: every pixel the colour of the surface it sees (BGR)."""
    w, h = CAMERA_SIZE
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rays = np.stack([(u - w / 2) / CAMERA_F, (v - h / 2) / CAMERA_F, np.ones_like(u)], -1).reshape(
        -1, 3
    )
    rot, pos = vehicle_pose(t)
    M = camera_mount()
    world_dirs = rot.apply(rays @ M[:3, :3].T)
    origins = np.repeat(rot.apply(M[:3, 3]) + pos, len(rays), 0)
    _, ids = ray_cast(origins, world_dirs, max_range=1e9)
    image = np.zeros((h * w, 3), np.uint8)
    for sid, rgb in SURFACE_COLOURS.items():
        image[ids == sid] = rgb[::-1]
    return image.reshape(h, w, 3)


def make_recording(
    root,
    options=None,
    layout="pcd",
    perturb=None,
    ego=True,
    camera=True,
    spins=SPINS,
    tick_us=True,
):
    """A recording folder; ``perturb`` maps lidar → (pitch deg, z m) added to its given mount."""
    os.makedirs(root, exist_ok=True)
    calibration = {"lidars": {}, "cameras": {}}
    if layout == "pcd":  # PCD and image file names are seconds here
        options = {"time_unit": "s", **(options or {})}
    if options is not None:
        calibration["import_options"] = options
    truth = {}
    for name, (translation, yaw, *_rest) in LIDARS.items():
        true_mount = mount(translation, yaw)
        given = true_mount.copy()
        if perturb and name in perturb:
            pitch, dz = perturb[name]
            given = mount(np.add(translation, (0, 0, dz)), yaw, pitch_deg=pitch)
        rows = []
        folder = os.path.join(root, "lidar", name)
        os.makedirs(folder, exist_ok=True)
        for k in range(spins):
            local, intensity, times, ids, start = sweep(name, k, true_mount)
            truth[(name, k)] = (local, times, ids)
            if layout == "pcd":
                # named by the middle of the spin, as a parquet spin's time is
                middle = start + 0.5 * SPIN_S * 0.95
                _write_pcd_with_time(
                    os.path.join(folder, f"{middle:.6f}.pcd"), local, intensity, times
                )
            else:
                rows.append(_draco_row(local, intensity, times, start))
        if layout == "parquet":
            import pandas as pd

            path = os.path.join(root, "lidar", f"{name}.parquet")
            pd.DataFrame(rows).to_parquet(path)
            points = f"lidar/{name}.parquet"
        else:
            points = f"lidar/{name}"
        q = Rotation.from_matrix(given[:3, :3]).as_quat()
        calibration["lidars"][name] = {
            "points": points,
            **({"point_time_tick_us": TICK_US} if layout == "parquet" and tick_us else {}),
            "extrinsics_lidar_to_vehicle": {
                "quaternion_xyzw": q.tolist(),
                "translation_m": given[:3, 3].tolist(),
            },
        }
    if camera:
        M = camera_mount()
        calibration["cameras"]["front_cam"] = {
            "intrinsics": {
                "fx": CAMERA_F,
                "fy": CAMERA_F,
                "cx": CAMERA_SIZE[0] / 2,
                "cy": CAMERA_SIZE[1] / 2,
                "width": CAMERA_SIZE[0],
                "height": CAMERA_SIZE[1],
            },
            "extrinsics_camera_to_vehicle": {
                "quaternion_xyzw": Rotation.from_matrix(M[:3, :3]).as_quat().tolist(),
                "translation_m": M[:3, 3].tolist(),
            },
        }
        times = np.arange(-0.1, spins * SPIN_S + 0.1, 1 / CAMERA_FPS) + 0.007
        if layout == "pcd":
            folder = os.path.join(root, "camera", "front_cam")
            os.makedirs(folder, exist_ok=True)
            for t in times:
                cv2.imwrite(os.path.join(folder, f"{t:.6f}.png"), camera_image(t))
            calibration["cameras"]["front_cam"]["images"] = "camera/front_cam"
        else:
            import pandas as pd

            folder = os.path.join(root, "camera", "front_cam")
            os.makedirs(folder, exist_ok=True)
            video = cv2.VideoWriter(
                os.path.join(folder, "front_cam.avi"),
                cv2.VideoWriter_fourcc(*"FFV1"),
                CAMERA_FPS,
                CAMERA_SIZE,
            )
            for t in times:
                video.write(camera_image(t))
            video.release()
            pd.DataFrame({"timestamp": (times * 1e6).astype(np.int64)}).to_parquet(
                os.path.join(folder, "front_cam.timestamps.parquet")
            )
            calibration["cameras"]["front_cam"]["video"] = "camera/front_cam/front_cam.avi"
            calibration["cameras"]["front_cam"][
                "frame_timestamps"
            ] = "camera/front_cam/front_cam.timestamps.parquet"
    if ego:
        t = np.arange(-0.5, spins * SPIN_S + 0.5, 0.01)
        rot, pos = vehicle_pose(t)
        q = rot.as_quat()
        os.makedirs(os.path.join(root, "ego_motion"), exist_ok=True)
        scale = 1.0 if layout == "pcd" else 1e6
        with open(os.path.join(root, "ego_motion", "poses.csv"), "w") as f:
            f.write("timestamp,x,y,z,qx,qy,qz,qw\n")
            for k in range(len(t)):
                f.write(",".join(str(v) for v in [t[k] * scale, *pos[k], *q[k]]) + "\n")
    os.makedirs(os.path.join(root, "calibration"), exist_ok=True)
    with open(os.path.join(root, "calibration", "calibration.json"), "w") as f:
        json.dump(calibration, f, indent=1)
    return truth


def _write_pcd_with_time(path, xyz, intensity, times):
    rec = np.zeros(
        len(xyz),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("intensity", "<f4"),
            ("timestamp", "<f8"),
        ],
    )
    rec["x"], rec["y"], rec["z"] = xyz.T
    rec["intensity"], rec["timestamp"] = intensity, times
    header = (
        "VERSION 0.7\nFIELDS x y z intensity timestamp\nSIZE 4 4 4 4 8\nTYPE F F F F F\n"
        f"COUNT 1 1 1 1 1\nWIDTH {len(xyz)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {len(xyz)}\nDATA binary\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(rec.tobytes())


TICK_US = 2.0


def _draco_row(xyz, intensity, times, start):
    DracoPy = pytest.importorskip("DracoPy")
    tick = np.round((times - start) * 1e6 / TICK_US).astype(np.int64)
    colors = np.stack([intensity.astype(np.uint8), tick % 256, tick // 256], 1).astype(np.uint8)
    blob = DracoPy.encode(xyz.astype(np.float32), colors=colors, quantization_bits=20)
    end = start + SPIN_S * 0.95
    return {
        "spin_start_timestamp": int(round(start * 1e6)),
        "spin_end_timestamp": int(round(end * 1e6)),
        "draco_encoded_pointcloud": blob,
    }


def surface_distance(points):
    """Distance of each point (world frame) to the nearest scene surface."""
    best = np.full(len(points), np.inf)
    for normal, d, _ in PLANES:
        best = np.minimum(best, np.abs(points @ np.asarray(normal, float) - d))
    for lo, hi, _ in BOXES:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        outside = np.maximum(np.maximum(lo - points, points - hi), 0)
        inside = np.min(np.minimum(points - lo, hi - points), axis=1)
        dist = np.where(
            np.linalg.norm(outside, axis=1) > 0, np.linalg.norm(outside, axis=1), inside
        )
        best = np.minimum(best, dist)
    return best


def nearest_surface(rgb):
    ids = np.array(list(SURFACE_COLOURS))
    palette = np.array([SURFACE_COLOURS[i] for i in ids], float)
    return ids[np.argmin(((rgb[:, None, :].astype(float) - palette[None]) ** 2).sum(-1), axis=1)]


def to_world(points, t):
    rot, pos = vehicle_pose(t)
    return rot[0].apply(points) + pos[0]


# ---------------------------------------------------------------------------------------------
# a fake API that records what an import sends


class FakeApi:
    def __init__(self, fail_on_dataset=None):
        self.datasets = {1: types.SimpleNamespace(id=1, name="target", project_id=10)}
        self.uploads = {}  # dataset id → list of (name, fields, meta)
        self.related = []  # (pointcloud id, info, camera)
        self.annotations = {}
        self.described = {}
        self.removed_datasets = []
        self.removed_items = []
        self._next = 100
        self._fail_on_dataset = fail_on_dataset
        api = self

        class _Dataset:
            def get_info_by_id(self, id):
                return api.datasets[id]

            def get_list(self, project_id, parent_id=None):
                return [
                    d for d in api.datasets.values() if getattr(d, "parent_id", None) == parent_id
                ]

            def create(self, project_id, name, change_name_if_conflict=False, parent_id=None):
                api._next += 1
                info = types.SimpleNamespace(
                    id=api._next, name=name, project_id=project_id, parent_id=parent_id
                )
                api.datasets[info.id] = info
                return info

            def update(self, id, description=None, custom_data=None):
                api.described[id] = (description, custom_data)
                info = api.datasets[id]
                if description is not None:
                    info.description = description
                if custom_data is not None:
                    info.custom_data = custom_data

            def remove(self, id):
                api.removed_datasets.append(id)

        class _Annotation:
            def append(self, dataset_id, ann, frames, key_id_map):
                api.annotations[dataset_id] = (ann, dict(frames))

        class _Episode:
            annotation = _Annotation()

            def upload_paths(self, dataset_id, names, paths, metas=None):
                for meta in metas or []:
                    # the platform keeps only the frame index of a point cloud's meta
                    assert set(meta) == {"frame"}
                if (
                    api._fail_on_dataset is not None
                    and api.datasets[dataset_id].name == api._fail_on_dataset
                ):
                    if api.uploads.get(dataset_id):
                        raise RuntimeError("upload failed partway")
                infos = []
                for name, path, meta in zip(names, paths, metas):
                    api._next += 1
                    with open(path, "rb") as f:
                        content = f.read()
                    api.uploads.setdefault(dataset_id, []).append(
                        (name, read_pcd(path), meta, path, content, api._next)
                    )
                    infos.append(types.SimpleNamespace(id=api._next, name=name))
                return infos

            def upload_related_images(self, paths):
                api._last_images = [cv2.imread(p) for p in paths]
                return [f"hash{k}" for k in range(len(paths))]

            def add_related_images(self, infos, cameras):
                for info, camera, image in zip(infos, cameras, api._last_images):
                    api.related.append((info, camera, image))

        class _Image:
            def remove_batch(self, ids):
                api.removed_items.extend(ids)

        self.dataset = _Dataset()
        self.pointcloud_episode = _Episode()
        self.image = _Image()


def run_import(root, api=None):
    api = api or FakeApi()
    converter = MultiLidarEpisodesConverter(str(root), None, False)
    assert converter.validate_format()
    converter.merge_metas_with_conflicts = lambda api_, ds: (ProjectMeta(), {}, {})
    converter.upload_dataset(api, 1, log_progress=False)
    return converter, api


def frame_time(root, index):
    """The time (s) of a merged frame: its reference spin's."""
    rec = read_recording(str(root / "calibration" / "calibration.json"))
    _, frames, _ = match_frames(rec)
    return frames[index].time / 1e6


def dataset_by_name(api, name):
    return next(d for d in api.datasets.values() if d.name == name)


# ---------------------------------------------------------------------------------------------
# detection and options


def test_detected_by_its_calibration_file(tmp_path, monkeypatch):
    # the rosbag converter imports rosbag to look for bags; an empty stand-in finds none
    monkeypatch.setitem(__import__("sys").modules, "rosbag", types.ModuleType("rosbag"))
    make_recording(tmp_path / "drive_a", spins=2, camera=False)
    converter = PointcloudEpisodeConverter(str(tmp_path), None, False).detect_format()
    assert isinstance(converter, MultiLidarEpisodesConverter)
    assert str(converter) == "multi_lidar"


def test_a_calibration_without_lidar_extrinsics_is_left_to_other_converters(tmp_path):
    (tmp_path / "calibration.json").write_text(json.dumps({"lidars": {"a": {"points": "x"}}}))
    (tmp_path / "frame.pcd").write_bytes(b"")
    assert find_recordings(str(tmp_path)) == []
    assert not MultiLidarEpisodesConverter(str(tmp_path), None, False).validate_format()


def test_every_flag_is_off_by_default():
    options = ImportOptions.from_json(None)
    assert (options.merge_lidars, options.refine_calibration, options.colorize_from_cameras) == (
        False,
        False,
        False,
    )


@pytest.mark.parametrize(
    "options, message",
    [
        ({"merge_lidar": True}, "Unknown import_options"),
        ({"merge_lidars": "yes"}, "must be true or false"),
        ({"time_unit": "minutes"}, "time_unit"),
        ({"max_range_m": 0}, "max_range_m"),
        ({"max_range_m": True}, "max_range_m"),
        ({"max_range_m": "50"}, "max_range_m"),
        ({"time_unit": ["s"]}, "time_unit"),
        ({"trusted_lidars": "roof"}, "list of names"),
        ("on", "must be an object"),
    ],
)
def test_wrong_options_are_refused_with_the_reason(options, message):
    with pytest.raises(MultiLidarFormatError, match=message):
        ImportOptions.from_json(options)


def test_names_in_options_must_be_sensors_of_the_recording(tmp_path):
    make_recording(tmp_path, options={"reference_lidar": "side"}, spins=1, camera=False)
    with pytest.raises(MultiLidarFormatError, match="reference_lidar 'side'"):
        read_recording(str(tmp_path / "calibration" / "calibration.json"))


def test_a_missing_data_folder_is_reported_before_anything_is_uploaded(tmp_path):
    make_recording(tmp_path, spins=1, camera=False)
    for path in (tmp_path / "lidar" / "rear").iterdir():
        path.unlink()
    (tmp_path / "lidar" / "rear").rmdir()
    with pytest.raises(MultiLidarFormatError, match="lidar 'rear'"):
        MultiLidarEpisodesConverter(str(tmp_path), None, False).validate_format()


# ---------------------------------------------------------------------------------------------
# PCD files


def test_pcd_ascii_binary_and_compressed_read_the_same(tmp_path):
    xyz = np.array([[1.5, -2.0, 0.25], [3.0, 4.0, -1.0], [0, 0, 0]], np.float32)
    write_pcd(str(tmp_path / "b.pcd"), xyz, np.array([1, 2, 3], np.float32))
    header = "VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH 3\nHEIGHT 1\nPOINTS 3\n"
    rows = "\n".join(" ".join(str(v) for v in (*p, i)) for p, i in zip(xyz, [1, 2, 3]))
    (tmp_path / "a.pcd").write_text(header + "DATA ascii\n" + rows + "\n")
    # binary_compressed: fields one after another, LZF as literal runs of at most 32 bytes
    raw = b"".join(
        np.ascontiguousarray(c, "<f4").tobytes() for c in (*xyz.T, np.array([1, 2, 3], np.float32))
    )
    lzf = b"".join(
        bytes([len(raw[k : k + 32]) - 1]) + raw[k : k + 32] for k in range(0, len(raw), 32)
    )
    (tmp_path / "c.pcd").write_bytes(
        (header + "DATA binary_compressed\n").encode()
        + np.array([len(lzf), len(raw)], "<u4").tobytes()
        + lzf
    )
    a, b, c = (read_pcd(str(tmp_path / f"{k}.pcd")) for k in "abc")
    for field in ("x", "y", "z", "intensity"):
        np.testing.assert_allclose(a[field], b[field])
        np.testing.assert_array_equal(b[field], c[field])


def test_lzf_back_references_may_overlap_themselves():
    # "ab" literal, then a back-reference of length 6 to offset 2: "abababab"
    data = bytes([1]) + b"ab" + bytes([(4 << 5) | 0, 1])
    assert _lzf_decompress(data, 8) == b"abababab"
    with pytest.raises(ValueError):
        _lzf_decompress(data, 9)


# ---------------------------------------------------------------------------------------------
# flags off: one episode per lidar, as recorded


def test_without_flags_each_lidar_is_its_own_episode_with_its_files_unchanged(tmp_path):
    make_recording(tmp_path, spins=3)
    converter, api = run_import(tmp_path)
    names = {d.name for d in api.datasets.values()} - {"target"}
    assert names == {"roof", "front", "rear"}
    roof = dataset_by_name(api, "roof")
    uploads = api.uploads[roof.id]
    assert [meta["frame"] for _, _, meta, *_ in uploads] == [0, 1, 2]
    sources = sorted((tmp_path / "lidar" / "roof").iterdir(), key=lambda p: float(p.stem))
    for (_, _, _, path, content, _), source in zip(uploads, sources):
        assert path == str(source) and content == source.read_bytes()
    assert set(api.annotations) == {d.id for d in api.datasets.values() if d.name != "target"}
    assert converter.calibration_reports == {}
    assert all("rgb" not in fields for upload in api.uploads.values() for _, fields, *_ in upload)


def test_without_flags_cameras_are_attached_with_extrinsics_to_the_lidar_frame(tmp_path):
    truth = make_recording(tmp_path, spins=2)
    _, api = run_import(tmp_path)
    front = dataset_by_name(api, "front")
    first_id = api.uploads[front.id][0][5]
    info, camera, image = next(r for r in api.related if r[0]["entityId"] == first_id)
    assert camera == "front_cam" and image.shape == (CAMERA_SIZE[1], CAMERA_SIZE[0], 3)
    E = np.array(info["meta"]["sensorsData"]["extrinsicMatrix"]).reshape(3, 4)
    K = np.array(info["meta"]["sensorsData"]["intrinsicMatrix"]).reshape(3, 3)
    local, times, ids = truth[("front", 0)]
    # points captured near the spin's time: the rest moved with the vehicle while it turned
    near = np.abs(times - (0.03 + 0.5 * SPIN_S * 0.95)) < 0.005
    local, ids = local[near], ids[near]
    pc = local @ E[:, :3].T + E[:, 3]
    ok = pc[:, 2] > 1
    uv = (pc[ok, :2] / pc[ok, 2:3]) * K[0, 0] + K[:2, 2]
    inside = (
        (uv[:, 0] >= 0)
        & (uv[:, 0] < CAMERA_SIZE[0])
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < CAMERA_SIZE[1])
    )
    px = uv[inside].astype(int)
    # the related image is a JPEG: each pixel is read as the surface whose colour it is nearest
    seen = nearest_surface(image[px[:, 1], px[:, 0], ::-1])
    # most projected points land on their own surface (the rest: hidden ones and edges)
    assert np.mean(seen == ids[ok][inside]) > 0.9


# ---------------------------------------------------------------------------------------------
# merge_lidars


def test_merge_puts_every_lidar_in_one_frame_where_the_surfaces_are(tmp_path):
    make_recording(tmp_path, options={"merge_lidars": True, "reference_lidar": "roof"}, spins=3)
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    reference, frames, missing = match_frames(rec)
    assert reference == "roof" and len(frames) == 3 and not any(missing.values())
    mounts = {n: l.mount for n, l in rec.lidars.items()}
    xyz, _, source, times = fuse_frame(rec, frames[1], mounts)
    assert set(np.unique(source)) == {0, 1, 2} and times is not None
    world = to_world(xyz, frames[1].time / 1e6)
    assert np.percentile(surface_distance(world), 99) < 0.01


def test_merge_without_ego_motion_smears_what_the_vehicle_moved(tmp_path):
    make_recording(tmp_path, options={"merge_lidars": True}, spins=2, ego=False, camera=False)
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    assert rec.ego is None
    _, frames, _ = match_frames(rec)
    xyz, *_ = fuse_frame(rec, frames[1], {n: l.mount for n, l in rec.lidars.items()})
    world = to_world(xyz, frames[1].time / 1e6)
    assert np.percentile(surface_distance(world), 90) > 0.05


def test_merge_uploads_one_episode_named_after_the_recording(tmp_path):
    root = tmp_path / "city_drive"
    make_recording(root, options={"merge_lidars": True}, spins=3)
    converter, api = run_import(tmp_path)
    assert list(api.uploads) == [1]  # the only episode goes to the target dataset
    frames = [meta["frame"] for _, _, meta, *_ in api.uploads[1]]
    assert frames == [0, 1, 2]
    ann, frame_map = api.annotations[1]
    assert ann.frames_count == 3 and sorted(frame_map) == [0, 1, 2]
    description, custom = api.described[1]
    assert "3 lidars merged" in description and custom["multi_lidar"]["merge_lidars"] is True
    assert len(api.related) == 3


def test_a_lidar_without_a_spin_near_a_frame_is_left_out_of_it(tmp_path):
    make_recording(
        tmp_path, options={"merge_lidars": True, "reference_lidar": "roof"}, spins=3, camera=False
    )
    spins = sorted((tmp_path / "lidar" / "rear").iterdir())
    spins[1].unlink()
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    _, frames, missing = match_frames(rec)
    assert missing["rear"] == 1 and "rear" not in frames[1].spins and "rear" in frames[0].spins


def test_without_a_stated_tick_the_counter_spans_the_spin(tmp_path):
    pytest.importorskip("DracoPy")
    pytest.importorskip("pyarrow")
    truth = make_recording(tmp_path, layout="parquet", spins=1, camera=False, tick_us=False)
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    lidar = rec.lidars["roof"]
    points = lidar.read(lidar.spins[0])
    _, times, _ = truth[("roof", 0)]
    # the last point is captured just before the spin ends: within 0.2% of the spin's length
    assert np.abs(np.sort(points.time) - np.sort(times) * 1e6).max() < 0.002 * SPIN_S * 1e6


def test_parquet_spins_and_video_give_the_same_merge_as_pcd_files_and_images(tmp_path):
    pytest.importorskip("DracoPy")
    pytest.importorskip("pyarrow")
    opts = {"merge_lidars": True, "reference_lidar": "roof", "colorize_from_cameras": True}
    make_recording(tmp_path / "pcd", options=opts, spins=2)
    make_recording(tmp_path / "pq", options=opts, layout="parquet", spins=2)
    results = []
    for layout in ("pcd", "pq"):
        rec = read_recording(str(tmp_path / layout / "calibration" / "calibration.json"))
        _, frames, _ = match_frames(rec)
        xyz, _, source, times = fuse_frame(
            rec, frames[1], {n: l.mount for n, l in rec.lidars.items()}
        )
        results.append((xyz, frames[1].time, times))
    (a, ta, pa), (b, tb, pb) = results
    assert abs(ta - tb) < 2 and len(a) == len(b)
    # Draco keeps 20 bits per axis, the tick 2 us: millimetres apart at most
    order_a, order_b = np.lexsort(a.T), np.lexsort(b.T)
    np.testing.assert_allclose(np.sort(pa), np.sort(pb), atol=5)
    assert np.abs(np.sort(a, axis=0) - np.sort(b, axis=0)).max() < 0.01


# ---------------------------------------------------------------------------------------------
# refine_calibration


PERTURB = {"front": (1.5, 0.05)}  # given mount pitched 1.5° and 5 cm higher than the truth


def test_refinement_recovers_a_tilted_mount(tmp_path):
    make_recording(
        tmp_path,
        options={
            "merge_lidars": True,
            "refine_calibration": True,
            "trusted_lidars": ["roof", "rear"],
        },
        perturb=PERTURB,
        spins=6,
        camera=False,
    )
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    _, frames, _ = match_frames(rec)
    mounts, report = fit_mounts(rec, frames)
    front = next(c for c in report if c.lidar == "front")
    assert front.applied
    assert abs(front.pitch_deg + 1.5) < 0.15 and abs(front.z_cm + 5) < 1.5
    assert abs(front.roll_deg) < 0.15 and abs(front.yaw_deg) < 0.15
    assert front.aligned_after["5cm"] > front.aligned_before["5cm"]
    roof = next(c for c in report if c.lidar == "roof")
    assert max(abs(roof.roll_deg), abs(roof.pitch_deg), abs(roof.yaw_deg)) < 0.1
    truth = mount(LIDARS["front"][0], LIDARS["front"][1])
    rv = Rotation.from_matrix(mounts["front"][:3, :3] @ truth[:3, :3].T).as_rotvec()
    assert np.degrees(np.linalg.norm(rv)) < 0.15


def test_refinement_is_reported_and_the_corrected_merge_is_sharper(tmp_path):
    options = {"merge_lidars": True, "refine_calibration": True, "trusted_lidars": ["roof"]}
    make_recording(tmp_path, options=options, perturb=PERTURB, spins=6, camera=False)
    converter, api = run_import(tmp_path)
    report = converter.calibration_reports[tmp_path.name]
    assert {c["lidar"] for c in report} == {"roof", "front", "rear"}
    front = next(c for c in report if c["lidar"] == "front")
    assert abs(front["pitch_deg"] + 1.5) < 0.15 and front["applied"]
    assert api.described[1][1]["multi_lidar"]["mount_corrections"] == report
    name, fields, meta, *_ = api.uploads[1][3]
    xyz = np.stack([fields["x"], fields["y"], fields["z"]], 1).astype(np.float64)
    world = to_world(xyz, frame_time(tmp_path, meta["frame"]))
    assert np.percentile(surface_distance(world), 95) < 0.03


def test_without_the_flag_the_given_mounts_are_used(tmp_path):
    make_recording(tmp_path, options={"merge_lidars": True}, perturb=PERTURB, spins=2, camera=False)
    converter, api = run_import(tmp_path)
    assert converter.calibration_reports == {}
    _, fields, meta, *_ = api.uploads[1][1]
    xyz = np.stack([fields["x"], fields["y"], fields["z"]], 1).astype(np.float64)
    world = to_world(xyz, frame_time(tmp_path, meta["frame"]))
    assert np.percentile(surface_distance(world), 95) > 0.05  # the tilted lidar is off


def test_an_implausible_fit_keeps_the_given_mount(tmp_path, monkeypatch):
    from supervisely.convert.pointcloud_episodes.multi_lidar import multi_lidar_fusion

    make_recording(tmp_path, options={"merge_lidars": True}, perturb=PERTURB, spins=4, camera=False)
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    _, frames, _ = match_frames(rec)
    monkeypatch.setattr(multi_lidar_fusion, "FIT_MAX_ROTATION_DEG", 0.01)
    monkeypatch.setattr(multi_lidar_fusion, "FIT_MAX_TRANSLATION_M", 0.001)
    mounts, report = fit_mounts(rec, frames)
    assert not any(c.applied for c in report)
    for name, lidar in rec.lidars.items():
        np.testing.assert_array_equal(mounts[name], lidar.mount)


def test_one_lidar_cannot_be_refined(tmp_path):
    make_recording(tmp_path, spins=2, camera=False)
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    rec.lidar_entries = {"roof": rec.lidar_entries["roof"]}
    _, frames, _ = match_frames(rec)
    mounts, report = fit_mounts(rec, frames)
    assert report == [] and list(mounts) == ["roof"]


# ---------------------------------------------------------------------------------------------
# colorize_from_cameras


def _coloured_frame(tmp_path, options):
    make_recording(tmp_path, options=options, spins=2)
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    _, frames, _ = match_frames(rec)
    frame = frames[1]
    xyz, intensity, _, times = fuse_frame(rec, frame, {n: l.mount for n, l in rec.lidars.items()})
    view = CameraView(rec.cameras["front_cam"])
    k = rec.cameras["front_cam"].nearest(frame.time, 1e5)
    E = view.extrinsic(frame.time, rec.cameras["front_cam"].times[k], rec.ego)
    rgb, seen = colorize(xyz, intensity, [(view, view.image(k), E)])
    world = to_world(xyz, frame.time / 1e6)
    return xyz, intensity, rgb, seen, world


def _surface_ids(world):
    """The surface each point lies on."""
    ids = np.zeros(len(world), int)
    best = np.full(len(world), np.inf)
    for normal, d, sid in PLANES:
        dist = np.abs(world @ np.asarray(normal, float) - d)
        closer = dist < best
        best[closer], ids[closer] = dist[closer], sid
    for lo, hi, sid in BOXES:
        inside = np.all((world >= np.asarray(lo) - 0.02) & (world <= np.asarray(hi) + 0.02), axis=1)
        ids[inside] = sid
    return ids


def test_colours_come_from_the_camera_only_where_it_sees_the_point(tmp_path):
    xyz, intensity, rgb, seen, world = _coloured_frame(tmp_path, {"merge_lidars": True})
    ids = _surface_ids(world)
    expected = np.array([SURFACE_COLOURS[i] for i in ids])
    match = np.all(rgb[seen] == expected[seen], axis=1)
    assert seen.sum() > 5000
    assert match.mean() > 0.97
    # the ground and the far wall behind the box in front are hidden from the camera: no box red
    behind_box = (ids != 6) & (world[:, 0] > 14)
    assert not np.any(np.all(rgb[behind_box & seen] == SURFACE_COLOURS[6], axis=1))


def test_points_no_camera_sees_keep_a_grey_from_their_intensity(tmp_path):
    xyz, intensity, rgb, seen, world = _coloured_frame(tmp_path, {"merge_lidars": True})
    assert (~seen).sum() > 1000
    grey = np.clip(70 + 0.7 * intensity[~seen], 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(rgb[~seen], np.stack([grey] * 3, 1))
    assert np.all(xyz[~seen][:, 0] < 1.6) or np.mean(xyz[~seen][:, 0] < 1.6) > 0.5


def test_a_vehicle_mask_keeps_its_pixels_from_colouring(tmp_path):
    make_recording(tmp_path, spins=1)
    mask = np.zeros((CAMERA_SIZE[1], CAMERA_SIZE[0]), np.uint8)
    mask[CAMERA_SIZE[1] // 2 :] = 255  # the bottom half is "our hood"
    cv2.imwrite(str(tmp_path / "mask.png"), mask)
    path = tmp_path / "calibration" / "calibration.json"
    data = json.loads(path.read_text())
    data["cameras"]["front_cam"]["mask"] = "mask.png"
    path.write_text(json.dumps(data))
    rec = read_recording(str(path))
    view = CameraView(rec.cameras["front_cam"])
    assert view.mask[-1].all() and not view.mask[0].any()


def test_colour_flag_off_and_on_in_the_upload(tmp_path):
    make_recording(tmp_path / "off", options={"merge_lidars": True}, spins=2)
    make_recording(
        tmp_path / "on", options={"merge_lidars": True, "colorize_from_cameras": True}, spins=2
    )
    _, api_off = run_import(tmp_path / "off")
    _, api_on = run_import(tmp_path / "on")
    assert "rgb" not in api_off.uploads[1][0][1]
    fields = api_on.uploads[1][0][1]
    packed = fields["rgb"].view(np.uint32)
    red = (packed >> 16) & 255
    assert len(np.unique(red)) > 3


def test_colouring_without_merging_colours_each_lidar_episode(tmp_path):
    make_recording(tmp_path, options={"colorize_from_cameras": True}, spins=1)
    _, api = run_import(tmp_path)
    for dataset_id, uploads in api.uploads.items():
        assert "rgb" in uploads[0][1]
        # a new file: the source stays as it was
        assert not uploads[0][3].startswith(str(tmp_path / "lidar"))


# ---------------------------------------------------------------------------------------------
# what an interrupted import leaves


def test_an_episode_that_fails_partway_is_removed_and_the_ones_before_stay(tmp_path):
    make_recording(tmp_path, spins=12, camera=False)
    api = FakeApi(fail_on_dataset="front")
    with pytest.raises(RuntimeError, match="partway"):
        run_import(tmp_path, api)
    front = dataset_by_name(api, "front")
    assert api.removed_datasets == [front.id]
    roof = dataset_by_name(api, "roof")
    assert roof.id in api.annotations and roof.id not in api.removed_datasets


def test_several_recordings_get_a_dataset_each(tmp_path):
    make_recording(tmp_path / "a", options={"merge_lidars": True}, spins=1, camera=False)
    make_recording(tmp_path / "b", options={"merge_lidars": True}, spins=1, camera=False)
    _, api = run_import(tmp_path)
    assert {d.name for d in api.datasets.values()} == {"target", "a", "b"}
    assert 1 not in api.uploads


# ---------------------------------------------------------------------------------------------
# what the review of the first version found


def _warnings(monkeypatch):
    from supervisely.convert.pointcloud_episodes.multi_lidar import (
        multi_lidar_converter,
        multi_lidar_helper,
    )

    said = []
    for module in (multi_lidar_converter, multi_lidar_helper):
        monkeypatch.setattr(module.logger, "warning", lambda msg, *a, **k: said.append(str(msg)))
    return said


def test_upper_case_extensions_are_read(tmp_path):
    make_recording(tmp_path, spins=2)
    for folder in [tmp_path / "lidar" / "rear", tmp_path / "camera" / "front_cam"]:
        for path in folder.iterdir():
            path.rename(path.with_suffix(path.suffix.upper()))
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    assert len(rec.lidars["rear"].spins) == 2
    assert len(rec.cameras["front_cam"].times) > 0


def test_a_time_unit_that_does_not_fit_the_files_is_refused(tmp_path):
    make_recording(tmp_path, options={"time_unit": "us"}, spins=2, camera=False)  # names in s
    with pytest.raises(MultiLidarFormatError, match="time_unit"):
        MultiLidarEpisodesConverter(str(tmp_path), None, False).validate_format()


def test_ego_motion_of_another_clock_is_refused(tmp_path):
    make_recording(tmp_path, spins=2, camera=False)
    path = tmp_path / "ego_motion" / "poses.csv"
    lines = path.read_text().splitlines()
    shifted = [lines[0]] + [
        ",".join([str(float(v.split(",")[0]) + 1000)] + v.split(",")[1:]) for v in lines[1:]
    ]
    path.write_text("\n".join(shifted) + "\n")
    with pytest.raises(MultiLidarFormatError, match="ego motion"):
        MultiLidarEpisodesConverter(str(tmp_path), None, False).validate_format()


def test_ego_motion_that_covers_part_of_the_recording_is_reported(tmp_path, monkeypatch):
    said = _warnings(monkeypatch)
    make_recording(tmp_path, spins=4, camera=False)
    path = tmp_path / "ego_motion" / "poses.csv"
    lines = path.read_text().splitlines()
    path.write_text(
        "\n".join([l for l in lines if l[0].isalpha() or float(l.split(",")[0]) < 0.2]) + "\n"
    )
    assert MultiLidarEpisodesConverter(str(tmp_path), None, False).validate_format()
    assert any("outside the ego motion" in m for m in said)


def _pcd(path, header, body):
    path.write_bytes(header.encode() + body)


def test_pcd_padding_fields_and_empty_clouds_are_read(tmp_path):
    rec = np.zeros(
        2, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("_a", "u1", 4), ("_b", "u1", 4)]
    )
    rec["x"] = [1, 2]
    _pcd(
        tmp_path / "pad.pcd",
        "VERSION 0.7\nFIELDS x y z _ _\nSIZE 4 4 4 1 1\nTYPE F F F U U\n"
        "COUNT 1 1 1 4 4\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA binary\n",
        rec.tobytes(),
    )
    data = read_pcd(str(tmp_path / "pad.pcd"))
    assert set(data) == {"x", "y", "z"} and list(data["x"]) == [1, 2]
    _pcd(
        tmp_path / "empty.pcd",
        "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        "WIDTH 0\nHEIGHT 1\nPOINTS 0\nDATA ascii\n",
        b"",
    )
    assert len(read_pcd(str(tmp_path / "empty.pcd"))["x"]) == 0


@pytest.mark.parametrize(
    "kind, body",
    [("binary", np.zeros(5, "<f4").tobytes()), ("ascii", b"1 2 3\n4 5\n"), ("binary", b"")],
)
def test_a_damaged_pcd_is_reported_with_its_name(tmp_path, kind, body):
    _pcd(
        tmp_path / "bad.pcd",
        f"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        f"WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA {kind}\n",
        body,
    )
    with pytest.raises(MultiLidarFormatError, match="bad.pcd"):
        read_pcd(str(tmp_path / "bad.pcd"))


def test_spins_with_the_same_time_are_kept_once(tmp_path, monkeypatch):
    said = _warnings(monkeypatch)
    make_recording(tmp_path, spins=2, camera=False)
    first = sorted((tmp_path / "lidar" / "rear").iterdir())[0]
    (tmp_path / "lidar" / "rear" / (first.stem + "0.pcd")).write_bytes(first.read_bytes())
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    assert len(rec.lidars["rear"].spins) == 2
    assert any("repeat the time" in m for m in said)


def test_distortion_with_six_coefficients_is_padded_for_opencv(tmp_path):
    make_recording(tmp_path, spins=1)
    path = tmp_path / "calibration" / "calibration.json"
    data = json.loads(path.read_text())
    data["cameras"]["front_cam"]["intrinsics"]["distortion"] = [0.01, 0, 0, 0, 0, 0]
    path.write_text(json.dumps(data))
    rec = read_recording(str(path))
    assert len(rec.cameras["front_cam"].distortion) == 8


def test_the_target_dataset_keeps_its_own_description_and_custom_data(tmp_path):
    make_recording(tmp_path, options={"merge_lidars": True}, spins=2, camera=False)
    api = FakeApi()
    api.datasets[1].description = "drive of Monday"
    api.datasets[1].custom_data = {"owner": "team a"}
    converter, api = run_import(tmp_path, api)
    description, custom = api.described[1]
    assert description is None and api.datasets[1].description == "drive of Monday"
    assert custom["owner"] == "team a" and custom["multi_lidar"]["merge_lidars"] is True
    times = custom["multi_lidar"]["frame_times"]
    assert len(times) == 2 and custom["multi_lidar"]["time_unit"] == "s"
    assert abs(times[1] - frame_time(tmp_path, 1)) < 1e-6


def test_files_outside_every_recording_are_reported(tmp_path, monkeypatch):
    said = _warnings(monkeypatch)
    make_recording(tmp_path / "drive", spins=1, camera=False)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "x.pcd").write_bytes(b"")
    assert MultiLidarEpisodesConverter(str(tmp_path), None, False).validate_format()
    assert any("used by no recording" in m and "x.pcd" in m for m in said)


def test_a_camera_on_another_clock_is_reported(tmp_path, monkeypatch):
    said = _warnings(monkeypatch)
    make_recording(tmp_path, options={"merge_lidars": True}, spins=2)
    folder = tmp_path / "camera" / "front_cam"
    for path in folder.iterdir():
        path.rename(folder / f"{float(path.stem) + 500:.6f}{path.suffix}")
    converter, api = run_import(tmp_path)
    assert any("camera 'front_cam' has no frame within" in m for m in said)
    assert any("no frame near 2 of 2 frames" in m for m in said)
    assert api.related == []


def test_detection_reads_only_the_spin_times_of_a_parquet(tmp_path, monkeypatch):
    pytest.importorskip("DracoPy")
    pq = pytest.importorskip("pyarrow.parquet")
    make_recording(tmp_path, layout="parquet", spins=2, camera=False)
    read = pq.ParquetFile.read

    def only_times(self, columns=None, **kwargs):
        assert columns is not None and "draco_encoded_pointcloud" not in columns
        return read(self, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read", only_times)
    assert MultiLidarEpisodesConverter(str(tmp_path), None, False).validate_format()


def test_spins_spread_over_row_groups_read_the_same(tmp_path):
    pytest.importorskip("DracoPy")
    pq = pytest.importorskip("pyarrow.parquet")
    make_recording(tmp_path, layout="parquet", spins=3, camera=False)
    path = tmp_path / "lidar" / "roof.parquet"
    before = read_recording(str(tmp_path / "calibration" / "calibration.json")).lidars["roof"]
    expected = [before.read(s).xyz for s in before.spins]
    pq.write_table(pq.read_table(str(path)), str(path), row_group_size=1)
    after = read_recording(str(tmp_path / "calibration" / "calibration.json")).lidars["roof"]
    assert len(after._group_starts) - 1 == 3  # row groups
    for spin, xyz in zip(reversed(after.spins), reversed(expected)):  # out of order on purpose
        np.testing.assert_array_equal(after.read(spin).xyz, xyz)


def test_a_slow_lidar_is_reported_not_refused(tmp_path, monkeypatch):
    said = _warnings(monkeypatch)
    make_recording(tmp_path, spins=3, camera=False, ego=False)
    for path in (tmp_path / "lidar").rglob("*.pcd"):
        path.rename(path.with_name(f"{float(path.stem) * 30:.6f}.pcd"))  # 3 s apart
    assert MultiLidarEpisodesConverter(str(tmp_path), None, False).validate_format()
    assert any("s apart" in m for m in said)


def test_ego_motion_in_another_unit_starting_at_zero_is_refused(tmp_path):
    make_recording(tmp_path, options={"time_unit": "us"}, layout="parquet", spins=3, camera=False)
    path = tmp_path / "ego_motion" / "poses.csv"  # written in us: rewrite it in seconds
    lines = path.read_text().splitlines()
    rows = [lines[0]] + [
        ",".join([str(float(l.split(",")[0]) / 1e6)] + l.split(",")[1:]) for l in lines[1:]
    ]
    path.write_text("\n".join(rows) + "\n")
    with pytest.raises(MultiLidarFormatError, match="ego motion's poses"):
        MultiLidarEpisodesConverter(str(tmp_path), None, False).validate_format()


def test_a_video_that_ends_early_keeps_the_frames_it_has(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    pytest.importorskip("DracoPy")
    said = _warnings(monkeypatch)
    make_recording(tmp_path, options={"merge_lidars": True}, layout="parquet", spins=3)
    import pandas as pd

    stamps = tmp_path / "camera" / "front_cam" / "front_cam.timestamps.parquet"
    table = pd.read_parquet(stamps)
    video = tmp_path / "camera" / "front_cam" / "front_cam.avi"
    capture = cv2.VideoCapture(str(video))
    frames = []
    while len(frames) < 5:
        ok, image = capture.read()
        frames.append(image)
    capture.release()
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), CAMERA_FPS, CAMERA_SIZE)
    for image in frames:
        writer.write(image)
    writer.release()
    # a damaged container still claims every frame: make the time table longer than the video
    table.to_parquet(stamps)
    monkeypatch.setattr(cv2, "CAP_PROP_FRAME_COUNT", cv2.CAP_PROP_POS_MSEC)
    converter, api = run_import(tmp_path)
    assert any("the video ends at frame 5" in m for m in said)
    assert len(api.uploads[1]) == 3


def test_points_files_a_recording_reaches_outside_its_folder_are_used(tmp_path, monkeypatch):
    said = _warnings(monkeypatch)
    make_recording(tmp_path / "r", spins=1, camera=False)
    (tmp_path / "r" / "lidar").rename(tmp_path / "lidar_data")
    path = tmp_path / "r" / "calibration" / "calibration.json"
    data = json.loads(path.read_text())
    for name in data["lidars"]:
        data["lidars"][name]["points"] = f"../lidar_data/{name}"
    path.write_text(json.dumps(data))
    assert MultiLidarEpisodesConverter(str(tmp_path), None, False).validate_format()
    assert not any("used by no recording" in m for m in said)


def test_a_parquet_lidar_is_streamed_a_spin_at_a_time_and_freed_on_close(tmp_path, monkeypatch):
    from supervisely.convert.pointcloud_episodes.multi_lidar import multi_lidar_helper

    pytest.importorskip("DracoPy")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    make_recording(tmp_path, layout="parquet", spins=12, camera=False)
    path = str(tmp_path / "lidar" / "roof.parquet")
    # one row group for the whole file, as writers usually leave it, in small pages; a read
    # buffer smaller than the file, as a real file's is
    pq.write_table(
        pq.read_table(path),
        path,
        row_group_size=10**6,
        data_page_size=1 << 14,
        write_batch_size=1,
        use_dictionary=False,
    )
    monkeypatch.setattr(multi_lidar_helper, "PARQUET_BUFFER_BYTES", 1 << 16, raising=False)
    meta = pq.ParquetFile(path).metadata
    assert meta.num_row_groups == 1
    names = [meta.schema.column(k).name for k in range(meta.num_columns)]
    column = meta.row_group(0).column(names.index("draco_encoded_pointcloud"))
    column_bytes = column.total_uncompressed_size
    calibration = str(tmp_path / "calibration" / "calibration.json")
    in_order = read_recording(calibration).lidars["roof"]
    expected = [in_order.read(spin).xyz for spin in in_order.spins]
    del in_order

    lidar = read_recording(calibration).lidars["roof"]
    base = pa.total_allocated_bytes()
    held = 0
    for k in (0, 7, 3, 3, 11, 1, 2):  # back and forth, and one spin twice
        np.testing.assert_array_equal(lidar.read(lidar.spins[k]).xyz, expected[k])
        held = max(held, pa.total_allocated_bytes() - base)
    assert held < column_bytes / 3  # a page or two, not the whole row group
    lidar.close()
    assert pa.total_allocated_bytes() - base < column_bytes / 12


def _open_paths():
    fds = "/proc/self/fd"
    if not os.path.isdir(fds):
        pytest.skip("needs /proc")
    paths = []
    for fd in os.listdir(fds):
        try:
            paths.append(os.readlink(os.path.join(fds, fd)))
        except OSError:
            pass
    return paths


def test_close_closes_the_parquet_file_and_a_later_read_opens_it_again(tmp_path):
    pytest.importorskip("DracoPy")
    pytest.importorskip("pyarrow")
    make_recording(tmp_path, layout="parquet", spins=4, camera=False)
    path = os.path.realpath(tmp_path / "lidar" / "roof.parquet")
    lidar = read_recording(str(tmp_path / "calibration" / "calibration.json")).lidars["roof"]
    first, last = (lidar.read(lidar.spins[k]).xyz for k in (0, 3))
    assert path in _open_paths()
    lidar.close()
    assert path not in _open_paths()
    # the importer closes a lidar after checking it and after each episode, then reads it again
    np.testing.assert_array_equal(lidar.read(lidar.spins[3]).xyz, last)
    np.testing.assert_array_equal(lidar.read(lidar.spins[0]).xyz, first)
    lidar.close()
    lidar.close()  # twice is fine
    assert path not in _open_paths()


def test_reading_a_recording_leaves_no_parquet_file_open(tmp_path):
    pytest.importorskip("DracoPy")
    pq = pytest.importorskip("pyarrow.parquet")
    make_recording(tmp_path, layout="parquet", spins=4, camera=False)
    calibration = str(tmp_path / "calibration" / "calibration.json")
    paths = {os.path.realpath(p) for p in (tmp_path / "lidar").glob("*.parquet")}
    # the converter reads every recording's lidars before it imports any of them
    lidars = read_recording(calibration).lidars
    assert len(lidars) == len(paths) and not paths & set(_open_paths())
    # nor when a file is refused
    path = tmp_path / "lidar" / "roof.parquet"
    with pq.ParquetFile(path) as source:  # closed here, not when collected
        table = source.read(columns=["spin_start_timestamp", "spin_end_timestamp"])
    pq.write_table(table, path)
    with pytest.raises(MultiLidarFormatError, match="needs columns"):
        read_recording(calibration).lidars
    assert os.path.realpath(path) not in _open_paths()


def test_a_compressed_pcd_whose_size_does_not_match_is_refused_before_decompressing(tmp_path):
    header = "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA binary_compressed\n"
    (tmp_path / "big.pcd").write_bytes(
        header.encode() + np.array([4, 0xFFFFFFF0], "<u4").tobytes() + b"\x03abcd"
    )
    with pytest.raises(MultiLidarFormatError, match="big.pcd"):
        read_pcd(str(tmp_path / "big.pcd"))


def test_a_field_named_like_padding_is_kept(tmp_path):
    rec = np.zeros(1, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("_pad0", "<f4")])
    rec["_pad0"] = 7
    (tmp_path / "f.pcd").write_bytes(
        b"VERSION 0.7\nFIELDS x y z _pad0\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA binary\n"
        + rec.tobytes()
    )
    assert read_pcd(str(tmp_path / "f.pcd"))["_pad0"][0] == 7


def test_times_in_a_much_larger_unit_are_refused_without_ego_motion(tmp_path):
    make_recording(tmp_path, options={"time_unit": "ms"}, spins=2, camera=False, ego=False)
    for path in (tmp_path / "lidar").rglob("*.pcd"):  # seconds named as if ms: 100 s apart
        path.rename(path.with_name(f"{float(path.stem) * 1e6:.3f}.pcd"))
    with pytest.raises(MultiLidarFormatError, match="time_unit"):
        MultiLidarEpisodesConverter(str(tmp_path), None, False).validate_format()


def test_a_video_no_frame_of_which_decodes_is_refused_before_the_upload(tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("DracoPy")
    make_recording(tmp_path, layout="parquet", spins=1)
    (tmp_path / "camera" / "front_cam" / "front_cam.avi").write_bytes(b"not a video")
    with pytest.raises(MultiLidarFormatError, match="can be decoded"):
        MultiLidarEpisodesConverter(str(tmp_path), None, False).validate_format()


# ---------------------------------------------------------------------------------------------
# refine_calibration: what is held, what is used, what is reported


def _two_lidars(rec):
    rec.lidar_entries = {name: rec.lidar_entries[name] for name in ("roof", "front")}
    return rec


def _angle_to_truth(fitted, name):
    truth = mount(LIDARS[name][0], LIDARS[name][1])
    rv = Rotation.from_matrix(fitted[:3, :3] @ truth[:3, :3].T).as_rotvec()
    return np.degrees(np.linalg.norm(rv)), np.linalg.norm(fitted[:3, 3] - truth[:3, 3]) * 100


def test_refinement_without_ego_motion_keeps_the_given_mounts(tmp_path):
    options = {"merge_lidars": True, "refine_calibration": True}
    make_recording(tmp_path, options=options, perturb=PERTURB, spins=6, ego=False, camera=False)
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    assert rec.ego is None
    _, frames, _ = match_frames(rec)
    mounts, report = fit_mounts(rec, frames)
    assert {c.lidar for c in report} == {"roof", "front", "rear"}
    assert not any(c.applied for c in report)
    assert all("ego motion" in c.note for c in report)
    for name, lidar in rec.lidars.items():
        np.testing.assert_array_equal(mounts[name], lidar.mount)


def test_with_two_lidars_the_reference_is_held_and_the_other_is_fitted_to_it(tmp_path):
    options = {"merge_lidars": True, "refine_calibration": True}
    make_recording(tmp_path, options=options, perturb=PERTURB, spins=6, camera=False)
    rec = _two_lidars(read_recording(str(tmp_path / "calibration" / "calibration.json")))
    _, frames, _ = match_frames(rec)
    mounts, report = fit_mounts(rec, frames)
    # the reference (the first lidar) is right: it must not take half of the other's error
    np.testing.assert_array_equal(mounts["roof"], rec.lidars["roof"].mount)
    roof = next(c for c in report if c.lidar == "roof")
    assert not roof.applied and "reference" in roof.note
    front = next(c for c in report if c.lidar == "front")
    assert front.applied
    angle, shift_cm = _angle_to_truth(mounts["front"], "front")
    assert angle < 0.15 and shift_cm < 1.5


def test_a_rejected_lidar_is_held_as_given_and_left_out_of_the_others_fits(tmp_path, monkeypatch):
    from supervisely.convert.pointcloud_episodes.multi_lidar import multi_lidar_fusion

    options = {"merge_lidars": True, "refine_calibration": True}
    perturb = {"front": (1.5, 0.05), "rear": (3.0, 0.0)}
    make_recording(tmp_path, options=options, perturb=perturb, spins=6, camera=False)
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    _, frames, _ = match_frames(rec)
    monkeypatch.setattr(multi_lidar_fusion, "FIT_MAX_ROTATION_DEG", 2.0)  # rear's 3° is too far
    mounts, report = fit_mounts(rec, frames)
    rear = next(c for c in report if c.lidar == "rear")
    assert not rear.applied and "implausibly far" in rear.note
    np.testing.assert_array_equal(mounts["rear"], rec.lidars["rear"].mount)
    # the others are fitted without the rejected lidar's (wrong) points
    np.testing.assert_array_equal(mounts["roof"], rec.lidars["roof"].mount)
    angle, shift_cm = _angle_to_truth(mounts["front"], "front")
    assert angle < 0.15 and shift_cm < 1.5
    # the alignment after is the given mount's, not the rejected fit's
    assert rear.aligned_after["10cm"] < 80


def test_a_fit_that_lines_a_lidar_up_worse_is_not_used(tmp_path, monkeypatch):
    from supervisely.convert.pointcloud_episodes.multi_lidar import multi_lidar_fusion

    options = {"merge_lidars": True, "refine_calibration": True}
    make_recording(tmp_path, options=options, spins=4, camera=False)
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    _, frames, _ = match_frames(rec)
    front_given = rec.lidars["front"].mount
    tilt = mount((0, 0, 0), 0.0, pitch_deg=1.0)

    def refine(samples, targets, ego, mount0, start, thresholds):
        if np.array_equal(mount0, front_given):  # a plausible move, but a wrong one
            return tilt @ front_given
        return start

    monkeypatch.setattr(multi_lidar_fusion, "_refine", refine)
    mounts, report = fit_mounts(rec, frames)
    front = next(c for c in report if c.lidar == "front")
    assert not front.applied and front.note == multi_lidar_fusion.NOTE_WORSE
    np.testing.assert_array_equal(mounts["front"], front_given)
    assert front.aligned_before["10cm"] > 90 and front.aligned_after["10cm"] > 90


def test_the_alignment_report_sees_a_tilted_mount(tmp_path):
    options = {"merge_lidars": True, "refine_calibration": True}
    perturb = {"front": (3.0, 0.05)}  # 3°: a median residual gated at 1 m hid such errors
    make_recording(tmp_path, options=options, perturb=perturb, spins=6, camera=False)
    converter, _ = run_import(tmp_path)
    report = {c["lidar"]: c for c in converter.calibration_reports[tmp_path.name]}
    front = report["front"]
    assert front["applied"]
    assert front["aligned_before_pct"]["5cm"] < 80 < 95 < front["aligned_after_pct"]["5cm"]
    assert set(front["aligned_before_pct"]) == {"5cm", "10cm", "20cm"}


def test_a_worse_fit_is_judged_without_the_lidars_held_before_it(tmp_path, monkeypatch):
    from supervisely.convert.pointcloud_episodes.multi_lidar import multi_lidar_fusion

    # rear's given mount is 3° off: its fit is too far and rear is held, then roof is fitted again
    # against front alone. A wrong 0.7° pitch of roof takes its share within 5 cm of front from
    # 92% to 67%: compared with roof's given mount against front and the wrong rear, it passed
    options = {"merge_lidars": True, "refine_calibration": True, "trusted_lidars": ["front"]}
    make_recording(tmp_path, options=options, perturb={"rear": (3.0, 0.0)}, spins=6, camera=False)
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    _, frames, _ = match_frames(rec)
    roof_given, rear_given = rec.lidars["roof"].mount, rec.lidars["rear"].mount
    tilt = mount((0, 0, 0), 0.0, pitch_deg=0.7)

    def refine(samples, targets, ego, mount0, start, thresholds):
        if np.array_equal(mount0, rear_given):
            return mount(LIDARS["rear"][0], LIDARS["rear"][1])  # the truth, 3° away
        if np.array_equal(mount0, roof_given):
            return tilt @ roof_given  # plausible, but wrong
        return start

    monkeypatch.setattr(multi_lidar_fusion, "_refine", refine)
    monkeypatch.setattr(multi_lidar_fusion, "FIT_MAX_ROTATION_DEG", 2.0)
    mounts, report = fit_mounts(rec, frames)
    rear = next(c for c in report if c.lidar == "rear")
    assert not rear.applied and rear.note == multi_lidar_fusion.NOTE_FAR
    roof = next(c for c in report if c.lidar == "roof")
    assert not roof.applied and roof.note == multi_lidar_fusion.NOTE_WORSE
    np.testing.assert_array_equal(mounts["roof"], roof_given)


def test_refinement_builds_the_targets_again_only_when_the_other_mounts_change(
    tmp_path, monkeypatch
):
    from supervisely.convert.pointcloud_episodes.multi_lidar import multi_lidar_fusion

    options = {"merge_lidars": True, "refine_calibration": True}
    make_recording(tmp_path, options=options, perturb=PERTURB, spins=6, camera=False)
    rec = _two_lidars(read_recording(str(tmp_path / "calibration" / "calibration.json")))
    _, frames, _ = match_frames(rec)
    built = []
    normals = multi_lidar_fusion._normals

    def counted(points, *args, **kwargs):
        built.append(len(points))
        return normals(points, *args, **kwargs)

    monkeypatch.setattr(multi_lidar_fusion, "_normals", counted)
    mounts, _ = fit_mounts(rec, frames)
    angle, shift_cm = _angle_to_truth(mounts["front"], "front")
    assert angle < 0.15 and shift_cm < 1.5
    # per fit frame: front's targets (roof, held as given) once for every round, check and
    # report; roof's against the given front, then against the fitted one for the report
    assert len(built) == 3 * min(multi_lidar_fusion.FIT_FRAMES, len(frames))


# ---------------------------------------------------------------------------------------------
# times, photos, unreadable data, temporary files


def _rescale_point_times(folder, factor):
    for path in folder.iterdir():
        data = read_pcd(str(path))
        xyz = np.stack([data["x"], data["y"], data["z"]], 1)
        _write_pcd_with_time(str(path), xyz, data["intensity"], data["timestamp"] * factor)


def test_per_point_times_in_another_unit_are_refused_before_the_upload(tmp_path):
    make_recording(tmp_path, spins=3, camera=False)  # file names and times in seconds
    _rescale_point_times(tmp_path / "lidar" / "front", 1000.0)  # the points' times in ms
    with pytest.raises(MultiLidarFormatError, match="per-point times"):
        MultiLidarEpisodesConverter(str(tmp_path), None, False).validate_format()


def _transform(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def test_a_lidar_episode_photo_is_placed_from_when_its_points_were_caught(tmp_path, monkeypatch):
    # a camera looking left sees the roof lidar's points caught a quarter of a spin after the
    # spin's middle: the vehicle moved about 20 cm meanwhile
    monkeypatch.setitem(globals(), "CAMERA_MOUNT", ((1.6, 0.0, 1.6), 90.0))
    truth = make_recording(tmp_path, spins=3)
    _, api = run_import(tmp_path)
    roof = dataset_by_name(api, "roof")
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    camera_times = rec.cameras["front_cam"].times / 1e6
    errors = []
    for k in (1, 2):
        cloud_id = api.uploads[roof.id][k][5]
        info, _, image = next(r for r in api.related if r[0]["entityId"] == cloud_id)
        E = np.array(info["meta"]["sensorsData"]["extrinsicMatrix"]).reshape(3, 4)
        K = np.array(info["meta"]["sensorsData"]["intrinsicMatrix"]).reshape(3, 3)
        # the photo's time: the camera frame whose picture it is
        near = camera_times[np.abs(camera_times - k * SPIN_S) < 0.2]
        t_cam = min(near, key=lambda t: np.abs(camera_image(t).astype(int) - image).mean())
        local, times, _ = truth[("roof", k)]
        pc = local @ E[:, :3].T + E[:, 3]
        uv = pc[:, :2] / np.maximum(pc[:, 2:3], 1e-6) * K[0, 0] + K[:2, 2]
        # where each point really is in the photo: from where the vehicle was when it was caught
        rot, pos = vehicle_pose(times)
        world = rot.apply(_transform(mount(*LIDARS["roof"][:2]), local)) + pos
        rot_c, pos_c = vehicle_pose(t_cam)
        cam = _transform(np.linalg.inv(camera_mount()), rot_c[0].inv().apply(world - pos_c[0]))
        uv_true = cam[:, :2] / np.maximum(cam[:, 2:3], 1e-6) * K[0, 0] + K[:2, 2]
        inside = (cam[:, 2] > 1) & np.all((uv_true >= 0) & (uv_true < CAMERA_SIZE), axis=1)
        assert inside.sum() > 1000
        errors.append(np.median(np.linalg.norm(uv[inside] - uv_true[inside], axis=1)))
    assert max(errors) < 2.0


def test_an_unreadable_spin_or_photo_is_left_out_and_the_import_goes_on(tmp_path):
    make_recording(tmp_path, spins=4)
    spins = sorted((tmp_path / "lidar" / "front").iterdir(), key=lambda p: float(p.stem))
    spins[2].write_bytes(spins[2].read_bytes()[:400])  # cut short
    photos = sorted((tmp_path / "camera" / "front_cam").iterdir(), key=lambda p: float(p.stem))
    # the photo for the roof lidar's second spin: the one nearest to its middle
    middle = 1 * SPIN_S + 0.5 * SPIN_S * 0.95
    min(photos, key=lambda p: abs(float(p.stem) - middle)).write_bytes(b"not an image")
    _, api = run_import(tmp_path)
    front = dataset_by_name(api, "front")
    assert [meta["frame"] for _, _, meta, *_ in api.uploads[front.id]] == [0, 1, 2]
    ann, frame_map = api.annotations[front.id]
    assert ann.frames_count == 3 and sorted(frame_map) == [0, 1, 2]
    roof = dataset_by_name(api, "roof")
    assert len(api.uploads[roof.id]) == 4
    roof_ids = {upload[5] for upload in api.uploads[roof.id]}
    photos_of_roof = [r for r in api.related if r[0]["entityId"] in roof_ids]
    assert len(photos_of_roof) == 3


def test_the_point_clouds_written_for_a_batch_are_deleted_once_uploaded(tmp_path, monkeypatch):
    from supervisely.convert.pointcloud_episodes.multi_lidar import multi_lidar_converter

    monkeypatch.setattr(multi_lidar_converter, "UPLOAD_BATCH", 2)
    make_recording(tmp_path, options={"merge_lidars": True}, spins=6, camera=False)
    api = FakeApi()
    upload = api.pointcloud_episode.upload_paths
    on_disk = []

    def counting(dataset_id, names, paths, metas=None):
        on_disk.append(len(os.listdir(os.path.dirname(paths[0]))))
        return upload(dataset_id, names, paths, metas)

    api.pointcloud_episode.upload_paths = counting
    run_import(tmp_path, api)
    assert on_disk == [2, 2, 2]  # this batch's only


# ---------------------------------------------------------------------------------------------
# second review: partial ego motion, Parquet as writers leave it, damaged and dead data


def test_refinement_on_ego_motion_that_covers_too_little_keeps_the_given_mounts(tmp_path):
    options = {"merge_lidars": True, "refine_calibration": True}
    make_recording(tmp_path, options=options, spins=6, camera=False)  # the mounts are right
    poses = tmp_path / "ego_motion" / "poses.csv"
    lines = poses.read_text().splitlines()
    poses.write_text(
        "\n".join([lines[0]] + [l for l in lines[1:] if float(l.split(",")[0]) <= 0.3])
    )
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    _, frames, _ = match_frames(rec)
    mounts, report = fit_mounts(rec, frames)
    # beyond its last pose the vehicle would be taken to stand still, and its movement to be a
    # mount error
    assert not any(c.applied for c in report)
    assert all("ego motion covers" in c.note for c in report)
    for name, lidar in rec.lidars.items():
        np.testing.assert_array_equal(mounts[name], lidar.mount)


def _parquet_blobs(path):
    import pyarrow.parquet as pq

    return pq.read_table(path).column("draco_encoded_pointcloud").to_pylist()


def test_a_parquet_written_with_default_settings_is_not_held_whole(tmp_path, monkeypatch):
    from supervisely.convert.pointcloud_episodes.multi_lidar import multi_lidar_helper

    pytest.importorskip("DracoPy")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    scratch = _scratch(tmp_path, monkeypatch)
    # pandas defaults: one row group, one page for it, and a dictionary page
    make_recording(tmp_path, layout="parquet", spins=12, camera=False)
    path = str(tmp_path / "lidar" / "roof.parquet")
    column_bytes = sum(len(b) for b in _parquet_blobs(path))
    monkeypatch.setattr(multi_lidar_helper, "PARQUET_SPILL_BYTES", column_bytes // 8, raising=False)
    lidar = read_recording(str(tmp_path / "calibration" / "calibration.json")).lidars["roof"]
    blobs = _parquet_blobs(path)
    base = pa.total_allocated_bytes()
    held = 0
    for k in (0, 7, 3, 11, 1):
        spin = lidar.spins[k]
        assert lidar._blob(spin.row) == blobs[spin.row]
        held = max(held, pa.total_allocated_bytes() - base)
    assert held < column_bytes / 3
    lidar.close()
    assert not _spill_dirs(scratch)


def test_parquet_rows_out_of_time_order_are_not_read_again_for_every_spin(tmp_path, monkeypatch):
    pytest.importorskip("DracoPy")
    pq = pytest.importorskip("pyarrow.parquet")
    make_recording(tmp_path, layout="parquet", spins=12, camera=False)
    path = str(tmp_path / "lidar" / "roof.parquet")
    table = pq.read_table(path)
    table = table.take(list(reversed(range(table.num_rows))))  # newest spin first
    pq.write_table(table, path, write_batch_size=1, data_page_size=1 << 14, use_dictionary=False)
    blobs = _parquet_blobs(path)
    lidar = read_recording(str(tmp_path / "calibration" / "calibration.json")).lidars["roof"]
    streams = []
    iter_batches = pq.ParquetFile.iter_batches
    monkeypatch.setattr(
        pq.ParquetFile,
        "iter_batches",
        lambda self, *a, **k: streams.append(1) or iter_batches(self, *a, **k),
    )
    for spin in lidar.spins:  # in time order: from the file's last row to its first
        assert lidar._blob(spin.row) == blobs[spin.row]
    assert len(streams) <= 3  # the first read, one restart, then the group from disk
    lidar.close()


def _damage_parquet(path, at=0.6):
    import pyarrow.parquet as pq

    pq.write_table(
        pq.read_table(path),
        path,
        compression="gzip",
        use_dictionary=False,
        write_batch_size=1,
        data_page_size=1 << 14,
    )
    meta = pq.ParquetFile(path).metadata
    names = [meta.schema.column(k).name for k in range(meta.num_columns)]
    column = meta.row_group(0).column(names.index("draco_encoded_pointcloud"))
    data = bytearray(open(path, "rb").read())
    start = column.data_page_offset + int(column.total_compressed_size * at)
    for k in range(start, start + 200):
        data[k] ^= 0x5A
    open(path, "wb").write(bytes(data))


def test_a_damaged_parquet_page_leaves_out_its_spins_and_says_so(tmp_path, monkeypatch):
    pytest.importorskip("DracoPy")
    pytest.importorskip("pyarrow")
    said = _warnings(monkeypatch)
    make_recording(tmp_path, layout="parquet", spins=6, camera=False)
    _damage_parquet(str(tmp_path / "lidar" / "front.parquet"))
    _, api = run_import(tmp_path)
    front = dataset_by_name(api, "front")
    kept = len(api.uploads[front.id])
    assert 1 <= kept < 6
    assert len(api.uploads[dataset_by_name(api, "roof").id]) == 6
    message = next(m for m in said if "spins of lidar 'front' cannot be used" in m)
    assert f"{6 - kept} spins" in message and "cannot be read from row" in message
    assert "not a Draco point cloud" not in message


def test_an_episode_no_spin_of_which_can_be_read_is_skipped_and_the_others_imported(
    tmp_path, monkeypatch
):
    make_recording(tmp_path, spins=3, camera=False)
    for spin in (tmp_path / "lidar" / "front").iterdir():
        spin.write_bytes(spin.read_bytes()[:400])
    _, api = run_import(tmp_path)
    front = dataset_by_name(api, "front")
    assert api.removed_datasets == [front.id]
    for name in ("roof", "rear"):
        assert len(api.uploads[dataset_by_name(api, name).id]) == 3


def test_the_description_does_not_claim_mounts_were_fitted_when_none_were(tmp_path):
    options = {"merge_lidars": True, "refine_calibration": True}
    make_recording(tmp_path, options=options, spins=2, ego=False, camera=False)
    _, api = run_import(tmp_path)
    description, custom = api.described[1]
    assert "fitted" not in description and "kept as given" in description
    assert not any(c["applied"] for c in custom["multi_lidar"]["mount_corrections"])


def test_a_camera_none_of_whose_first_frames_can_be_read_is_left_out(tmp_path, monkeypatch):
    said = _warnings(monkeypatch)
    make_recording(tmp_path, options={"merge_lidars": True}, spins=2)
    for photo in (tmp_path / "camera" / "front_cam").iterdir():
        photo.write_bytes(b"not an image")
    _, api = run_import(tmp_path)
    assert len(api.uploads[1]) == 2 and api.related == []
    assert any("camera 'front_cam' is not attached" in m for m in said)


def test_an_unreadable_photo_is_not_also_reported_as_missing(tmp_path, monkeypatch):
    said = _warnings(monkeypatch)
    make_recording(tmp_path, options={"merge_lidars": True}, spins=3)
    photos = sorted((tmp_path / "camera" / "front_cam").iterdir(), key=lambda p: float(p.stem))
    middle = 1 * SPIN_S + 0.5 * SPIN_S * 0.95
    min(photos, key=lambda p: abs(float(p.stem) - middle)).write_bytes(b"not an image")
    _, api = run_import(tmp_path)
    assert len(api.related) == 2
    assert any("1 photos of camera 'front_cam' cannot be used" in m for m in said)
    assert not any("has no frame near" in m for m in said)


def _scratch(tmp_path, monkeypatch):
    """A temp folder of its own, to see what an import leaves there."""
    import tempfile

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return scratch


def _spill_dirs(scratch):
    return [p for p in os.listdir(scratch) if p.startswith("multi-lidar-parquet-")]


def _one_page_parquet(monkeypatch):
    """Spill any row group, as a real one-page group of over 64 MB would be."""
    from supervisely.convert.pointcloud_episodes.multi_lidar import multi_lidar_helper

    monkeypatch.setattr(multi_lidar_helper, "PARQUET_SPILL_BYTES", 1 << 10, raising=False)


def test_a_lidar_whose_first_spins_cannot_be_read_is_imported_from_the_rest(tmp_path):
    for merge in (False, True):
        root = tmp_path / str(merge)
        make_recording(root, options={"merge_lidars": merge}, spins=6, camera=False)
        spins = sorted((root / "lidar" / "front").iterdir(), key=lambda p: float(p.stem))
        for spin in spins[:3]:
            spin.write_bytes(spin.read_bytes()[:400])
        _, api = run_import(root)
        if merge:
            assert len(api.uploads[1]) == 6
        else:
            assert len(api.uploads[dataset_by_name(api, "front").id]) == 3


def test_a_lidar_no_spin_of_which_can_be_read_is_merged_without(tmp_path, monkeypatch):
    said = _warnings(monkeypatch)
    make_recording(tmp_path, options={"merge_lidars": True}, spins=3, camera=False)
    for spin in (tmp_path / "lidar" / "front").iterdir():
        spin.write_bytes(spin.read_bytes()[:400])
    _, api = run_import(tmp_path)
    assert len(api.uploads[1]) == 3
    assert any("3 spins of lidar 'front' cannot be used" in m for m in said)


def test_a_full_disk_while_spilling_reads_the_group_into_memory(tmp_path, monkeypatch):
    import builtins

    from supervisely.convert.pointcloud_episodes.multi_lidar import multi_lidar_helper

    pytest.importorskip("DracoPy")
    pytest.importorskip("pyarrow")
    said = _warnings(monkeypatch)
    _one_page_parquet(monkeypatch)
    make_recording(tmp_path, layout="parquet", spins=6, camera=False)
    blobs = _parquet_blobs(str(tmp_path / "lidar" / "roof.parquet"))

    def full_disk(path, mode="r", *args, **kwargs):
        if "w" in mode and "multi-lidar-parquet-" in str(path):
            raise OSError(28, "No space left on device")
        return builtins.open(path, mode, *args, **kwargs)

    monkeypatch.setattr(multi_lidar_helper, "open", full_disk, raising=False)
    lidar = read_recording(str(tmp_path / "calibration" / "calibration.json")).lidars["roof"]
    for spin in lidar.spins:
        assert lidar._blob(spin.row) == blobs[spin.row]
    assert any("read into memory instead" in m for m in said)
    assert not any("cannot be read from row" in m for m in said)
    lidar.close()


def test_a_damaged_page_found_while_refining_keeps_the_rows_before_it(tmp_path, monkeypatch):
    pytest.importorskip("DracoPy")
    pytest.importorskip("pyarrow")
    said = _warnings(monkeypatch)
    options = {"merge_lidars": True, "refine_calibration": True}
    make_recording(tmp_path, options=options, layout="parquet", spins=12, camera=False)
    _damage_parquet(str(tmp_path / "lidar" / "front.parquet"))
    run_import(tmp_path)
    message = next(m for m in said if "spins of lidar 'front' cannot be used" in m)
    left_out = int(message.split("': ")[1].split(" spins")[0])
    first_bad = int(message.split("rows ")[1].split(" to ")[0])
    assert left_out == 12 - first_bad  # only the spins from the damage on


def test_a_refine_import_of_a_well_paged_parquet_writes_nothing_to_disk(tmp_path, monkeypatch):
    import tempfile

    pytest.importorskip("DracoPy")
    pq = pytest.importorskip("pyarrow.parquet")
    options = {"merge_lidars": True, "refine_calibration": True}
    make_recording(tmp_path, options=options, layout="parquet", spins=6, camera=False)
    for name in LIDARS:
        path = str(tmp_path / "lidar" / f"{name}.parquet")
        pq.write_table(pq.read_table(path), path, write_batch_size=1, data_page_size=1 << 14)
    spills = []
    mkdtemp = tempfile.mkdtemp
    monkeypatch.setattr(
        tempfile, "mkdtemp", lambda *a, **k: spills.append(k.get("prefix")) or mkdtemp(*a, **k)
    )
    run_import(tmp_path)
    assert "multi-lidar-parquet-" not in spills


def test_checking_a_one_page_parquet_writes_nothing_to_disk(tmp_path, monkeypatch):
    pytest.importorskip("DracoPy")
    pytest.importorskip("pyarrow")
    scratch = _scratch(tmp_path, monkeypatch)
    _one_page_parquet(monkeypatch)
    make_recording(tmp_path / "drive", layout="parquet", spins=6, camera=False)
    spills = []
    import tempfile

    mkdtemp = tempfile.mkdtemp
    monkeypatch.setattr(
        tempfile, "mkdtemp", lambda *a, **k: spills.append(k.get("prefix")) or mkdtemp(*a, **k)
    )
    assert MultiLidarEpisodesConverter(str(tmp_path / "drive"), None, False).validate_format()
    assert "multi-lidar-parquet-" not in spills and not _spill_dirs(scratch)


def test_spill_folders_are_removed_when_the_import_fails_before_an_episode(tmp_path, monkeypatch):
    pytest.importorskip("DracoPy")
    pytest.importorskip("pyarrow")
    scratch = _scratch(tmp_path, monkeypatch)
    _one_page_parquet(monkeypatch)
    options = {"refine_calibration": True}  # an episode per lidar: datasets are created
    make_recording(tmp_path / "drive", options=options, layout="parquet", spins=4, camera=False)
    api = FakeApi()

    def no_dataset(*args, **kwargs):
        raise RuntimeError("cannot create the dataset")

    api.dataset.create = no_dataset
    with pytest.raises(RuntimeError, match="cannot create"):
        run_import(tmp_path / "drive", api)
    assert not _spill_dirs(scratch)


# ---------------------------------------------------------------------------------------------
# damaged values inside otherwise readable files


def _uploaded_frames(api):
    return sum(len(uploads) for uploads in api.uploads.values())


@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("empty", ["no points", "no finite points"])
def test_an_empty_spin_with_ego_motion_is_imported(tmp_path, monkeypatch, merge, empty):
    # scipy before 1.17 (the extra allows 1.8 on) refuses to interpolate at no times at all
    from scipy.spatial.transform import Slerp

    interpolate = Slerp.__call__

    def strict(self, times):
        if np.size(times) == 0:
            raise ValueError("Invalid shape in axis 0: 0.")
        return interpolate(self, times)

    monkeypatch.setattr(Slerp, "__call__", strict)
    make_recording(tmp_path, options={"merge_lidars": merge}, spins=3, camera=False)
    path = sorted((tmp_path / "lidar" / "front").iterdir())[1]
    n = 0 if empty == "no points" else 50
    _write_pcd_with_time(str(path), np.full((n, 3), np.nan), np.zeros(n), np.zeros(n))
    _, api = run_import(tmp_path)
    assert _uploaded_frames(api) == (3 if merge else 9)


@pytest.mark.parametrize("merge", [False, True])
def test_points_without_a_time_are_left_out_with_ego_motion(tmp_path, merge):
    make_recording(tmp_path, options={"merge_lidars": merge}, spins=3, camera=False)
    path = sorted((tmp_path / "lidar" / "front").iterdir())[1]
    data = read_pcd(str(path))
    xyz = np.stack([data["x"], data["y"], data["z"]], 1)
    times = data["timestamp"].copy()
    times[:5] = np.nan
    _write_pcd_with_time(str(path), xyz, data["intensity"], times)
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    lidar = rec.lidars["front"]
    assert len(lidar.read(lidar.spins[1]).xyz) == len(xyz) - 5
    _, api = run_import(tmp_path)
    assert _uploaded_frames(api) == (3 if merge else 9)


def test_a_spin_without_a_start_time_is_skipped(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("DracoPy")
    make_recording(tmp_path, options={"merge_lidars": True}, layout="parquet", spins=6, camera=False)
    path = tmp_path / "lidar" / "front.parquet"
    table = pd.read_parquet(path)
    table["spin_start_timestamp"] = table["spin_start_timestamp"].astype("float64")
    table.loc[3, "spin_start_timestamp"] = np.nan
    table.to_parquet(path)
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    assert len(rec.lidars["front"].spins) == 5
    _, api = run_import(tmp_path)
    assert _uploaded_frames(api) == 6
    # the front lidar is in the merged frames: its points are there, beside the others'
    assert all(len(upload[1]["x"]) > 0 for upload in api.uploads[1])


def test_a_camera_time_row_without_a_value_keeps_the_camera(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("DracoPy")
    make_recording(tmp_path, layout="parquet", spins=3)
    path = tmp_path / "camera" / "front_cam" / "front_cam.timestamps.parquet"
    table = pd.read_parquet(path)
    table["timestamp"] = table["timestamp"].astype("float64")
    table.loc[len(table) - 1, "timestamp"] = np.nan
    table.to_parquet(path)
    _, api = run_import(tmp_path)
    assert len(api.related) == _uploaded_frames(api) == 9


def test_a_null_draco_cell_on_the_spill_path_leaves_only_its_spin_out(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("DracoPy")
    make_recording(tmp_path, layout="parquet", spins=4, camera=False)
    path = str(tmp_path / "lidar" / "front.parquet")
    table = pq.read_table(path)
    blobs = table.column("draco_encoded_pointcloud").to_pylist()
    blobs[1] = None
    table = table.set_column(
        table.schema.get_field_index("draco_encoded_pointcloud"),
        "draco_encoded_pointcloud",
        pa.array(blobs, pa.binary()),
    )
    # rows out of time order in one row group: read backwards, the group goes to disk
    pq.write_table(table.take(list(reversed(range(4)))), path, row_group_size=10**6)
    _, api = run_import(tmp_path)
    front = dataset_by_name(api, "front")
    assert len(api.uploads[front.id]) == 3


def test_intrinsics_for_another_image_size_are_scaled_to_the_photos(tmp_path):
    make_recording(
        tmp_path, options={"merge_lidars": True, "colorize_from_cameras": True}, spins=2
    )
    for path in (tmp_path / "camera" / "front_cam").iterdir():
        image = cv2.imread(str(path))
        cv2.imwrite(str(path), cv2.resize(image, (CAMERA_SIZE[0] // 2, CAMERA_SIZE[1] // 2)))
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    view = CameraView(rec.cameras["front_cam"])
    np.testing.assert_allclose(
        view.K, [[CAMERA_F / 2, 0, CAMERA_SIZE[0] / 4], [0, CAMERA_F / 2, CAMERA_SIZE[1] / 4], [0, 0, 1]]
    )
    _, api = run_import(tmp_path)
    K = api.related[0][0]["meta"]["sensorsData"]["intrinsicMatrix"]
    assert K[0] == CAMERA_F / 2 and K[2] == CAMERA_SIZE[0] / 4


def test_macos_sidecar_files_are_ignored(tmp_path):
    make_recording(tmp_path, spins=2)
    first = sorted((tmp_path / "lidar" / "roof").iterdir())[0]
    (tmp_path / "lidar" / "roof" / f"._{first.name}").write_bytes(b"\x00\x05\x16\x07")
    (tmp_path / "camera" / "front_cam" / "._0.100000.png").write_bytes(b"\x00\x05\x16\x07")
    converter = MultiLidarEpisodesConverter(str(tmp_path), None, False)
    assert converter.validate_format()
    rec = read_recording(str(tmp_path / "calibration" / "calibration.json"))
    assert len(rec.lidars["roof"].spins) == 2


@pytest.mark.parametrize("fx", [0, None, -500, "abc"])
def test_camera_intrinsics_that_are_not_a_camera_are_refused(tmp_path, fx):
    make_recording(tmp_path, spins=1)
    path = tmp_path / "calibration" / "calibration.json"
    data = json.loads(path.read_text())
    data["cameras"]["front_cam"]["intrinsics"]["fx"] = fx
    path.write_text(json.dumps(data))
    rec = read_recording(str(path))
    with pytest.raises(MultiLidarFormatError, match="fx"):
        rec.cameras
