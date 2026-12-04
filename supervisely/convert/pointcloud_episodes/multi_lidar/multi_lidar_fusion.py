"""Merging the lidars of a recording, fitting their mounts from the data, and colouring points
from the cameras.

- Merging: each frame follows a spin of the reference lidar; every other lidar contributes its
  spin nearest in time, within half a reference period. Points go into the vehicle frame with the
  lidar's mount and, with ego motion, are moved to where they were at the frame's time: point by
  point when the spin has per-point times, as a whole spin otherwise.
- Fitting the mounts: each lidar is aligned to the others where they see the same surfaces
  (multi-frame point-to-plane ICP with a weak pull toward the given mount), three times over all
  lidars, starting with those that disagree most with the others.
  The fit only fixes the lidars relative to each other, so the overall pose is pinned: by the
  lidars named as trusted, or else by the median correction over all lidars.
- Colouring: each point takes the colour of the camera that sees it closest to that camera's
  axis, among cameras where nothing nearer hides it (a depth test on a coarse depth image);
  points no camera sees keep a grey from their intensity.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from supervisely.convert.pointcloud_episodes.multi_lidar.multi_lidar_helper import (
    CameraSource,
    EgoMotion,
    LidarSource,
    MultiLidarFormatError,
    Recording,
    Spin,
    SpinPoints,
    transform,
)
from supervisely.sly_logger import logger

# fitting
FIT_FRAMES = 10
FIT_ROUNDS = 3
FIT_ITERATIONS = 15
FIT_THRESHOLDS = ((1.0, 0.5, 0.25), (0.6, 0.3, 0.15), (0.3, 0.15))  # metres, per round
FIT_SOURCE_POINTS = 30000
FIT_SOURCE_RANGE = (2.0, 60.0)
FIT_TARGET_RANGE = 70.0
FIT_PRIOR_PER_PAIR = 3e-4  # a weak pull toward the given mount, per point pair
FIT_HUBER = 0.05
FIT_MIN_PAIRS = 1000
FIT_VOXEL_M = 0.2
FIT_REPORT_GATE_M = 1.0
FIT_MAX_ROTATION_DEG = 5.0
FIT_MAX_TRANSLATION_M = 0.5

# colouring
COLOR_CELL_PX = 2
COLOR_WINDOW_PX = 6
COLOR_CAMERA_HEIGHT_M = 1.9
COLOR_MIN_DEPTH_M = 0.3


# ---------------------------------------------------------------------------------------------
# frames


@dataclass
class FusedFrame:
    """One frame of a merged episode: the spin of each lidar in it, at the reference time."""

    index: int
    time: float
    spins: Dict[str, Spin]


def match_frames(recording: Recording) -> Tuple[str, List[FusedFrame], Dict[str, int]]:
    """The frames of the merged episode, the reference lidar, and spins missing per lidar."""
    lidars = recording.lidars
    reference = recording.options.reference_lidar or next(iter(lidars))
    ref = lidars[reference]
    half = 0.5 * ref.period if ref.period > 0 else np.inf
    times = {name: lidar.times for name, lidar in lidars.items()}
    frames, missing = [], {name: 0 for name in lidars}
    for k, spin in enumerate(ref.spins):
        spins = {reference: spin}
        for name, lidar in lidars.items():
            if name == reference:
                continue
            j = int(np.argmin(np.abs(times[name] - spin.time)))
            if abs(times[name][j] - spin.time) <= half:
                spins[name] = lidar.spins[j]
            else:
                missing[name] += 1
        frames.append(FusedFrame(index=k, time=spin.time, spins=spins))
    return reference, frames, missing


def spin_in_vehicle(
    lidar: LidarSource,
    spin: Spin,
    points: SpinPoints,
    t_ref: float,
    ego: Optional[EgoMotion],
    mount: Optional[np.ndarray] = None,
) -> np.ndarray:
    """A spin's points in the vehicle frame at ``t_ref``."""
    xyz = transform(lidar.mount if mount is None else mount, points.xyz)
    if ego is None:
        return xyz
    times = points.time if points.time is not None else np.full(len(xyz), spin.time)
    return ego.to_time(xyz, times, t_ref)


def keep_in_range(xyz: np.ndarray, max_range: Optional[float]) -> np.ndarray:
    if max_range is None:
        return np.ones(len(xyz), bool)
    return np.linalg.norm(xyz, axis=1) <= max_range


def fuse_frame(
    recording: Recording,
    frame: FusedFrame,
    mounts: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Merged points of a frame in the vehicle frame at its time: xyz, intensity, lidar index,
    per-point capture time (``None`` when no spin has per-point times)."""
    lidars, ego = recording.lidars, recording.ego
    names = list(lidars)
    xyz, intensity, source, times = [], [], [], []
    has_times = False
    for name, spin in frame.spins.items():
        lidar = lidars[name]
        points = lidar.read(spin)
        local_keep = keep_in_range(points.xyz, recording.options.max_range_m)
        points = SpinPoints(
            points.xyz[local_keep],
            points.intensity[local_keep],
            None if points.time is None else points.time[local_keep],
        )
        xyz.append(spin_in_vehicle(lidar, spin, points, frame.time, ego, mounts[name]))
        intensity.append(points.intensity)
        source.append(np.full(len(points.xyz), names.index(name), np.uint8))
        has_times = has_times or points.time is not None
        times.append(
            points.time if points.time is not None else np.full(len(points.xyz), spin.time)
        )
    if not xyz:
        empty = np.zeros((0, 3))
        return empty, np.zeros(0, np.float32), np.zeros(0, np.uint8), None
    return (
        np.concatenate(xyz),
        np.concatenate(intensity),
        np.concatenate(source),
        np.concatenate(times) if has_times else None,
    )


# ---------------------------------------------------------------------------------------------
# fitting the mounts


@dataclass
class MountCorrection:
    """How much a lidar's fitted mount differs from the given one, in the vehicle frame."""

    lidar: str
    roll_deg: float
    pitch_deg: float
    yaw_deg: float
    x_cm: float
    y_cm: float
    z_cm: float
    residual_before_cm: Optional[float]
    residual_after_cm: Optional[float]
    applied: bool
    note: str = ""

    @property
    def angle_deg(self) -> float:
        from scipy.spatial.transform import Rotation

        rv = Rotation.from_euler("xyz", [self.roll_deg, self.pitch_deg, self.yaw_deg], degrees=True)
        return float(np.degrees(np.linalg.norm(rv.as_rotvec())))

    def to_json(self) -> dict:
        return {
            "lidar": self.lidar,
            "roll_deg": round(self.roll_deg, 3),
            "pitch_deg": round(self.pitch_deg, 3),
            "yaw_deg": round(self.yaw_deg, 3),
            "x_cm": round(self.x_cm, 1),
            "y_cm": round(self.y_cm, 1),
            "z_cm": round(self.z_cm, 1),
            "residual_before_cm": (
                None if self.residual_before_cm is None else round(self.residual_before_cm, 1)
            ),
            "residual_after_cm": (
                None if self.residual_after_cm is None else round(self.residual_after_cm, 1)
            ),
            "applied": self.applied,
            "note": self.note,
        }


def _voxel_thin(points: np.ndarray, size: float) -> np.ndarray:
    """One point per voxel: a scan ring is dense along itself and sparse across, so without
    thinning the nearest neighbours of a ground point all lie on its ring (a line, not a plane)."""
    keys = np.floor(points / size).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(first)]


def _normals(points: np.ndarray, k: int = 16):
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    _, idx = tree.query(points, k, workers=-1)
    q = points[idx] - points[idx].mean(1, keepdims=True)
    w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", q, q) / k)
    planarity = (w[:, 1] - w[:, 0]) / (w[:, 2] + 1e-9)
    return tree, v[:, :, 0], planarity


def _skew(q: np.ndarray) -> np.ndarray:
    z = np.zeros(len(q))
    return np.stack(
        [
            np.stack([z, -q[:, 2], q[:, 1]], 1),
            np.stack([q[:, 2], z, -q[:, 0]], 1),
            np.stack([-q[:, 1], q[:, 0], z], 1),
        ],
        1,
    )


def _exp(xi: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(xi[:3]).as_matrix()
    T[:3, 3] = xi[3:]
    return T


def _log(T: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


class _FitSample:
    """A lidar's spin at one fit frame, in its own frame (points within the fitting range)."""

    def __init__(self, xyz: np.ndarray, time: np.ndarray, t_ref: float):
        self.xyz, self.time, self.t_ref = xyz, time, t_ref


def _residuals(sample, target, mount, ego, threshold):
    """Point-to-plane residuals of a source sample against a target, and their Jacobian."""
    q = transform(mount, sample.xyz)
    v = q if ego is None else ego.to_time(q, sample.time, sample.t_ref)
    tree, normals, planarity, target_xyz = target
    dist, idx = tree.query(v, workers=-1)
    keep = (dist < threshold) & (planarity[idx] > 0.3)
    n = normals[idx[keep]]
    r = np.einsum("ij,ij->i", v[keep] - target_xyz[idx[keep]], n)
    # left perturbation of the mount in the vehicle frame
    J = np.c_[-np.einsum("ij,ijk->ik", n, _skew(q[keep])), n]
    return r, J


def _refine(samples, targets, ego, mount0, start, thresholds):
    """Gauss-Newton point-to-plane ICP of one lidar's mount against the other lidars."""
    T = start.copy()
    for it in range(FIT_ITERATIONS):
        threshold = thresholds[min(it * len(thresholds) // FIT_ITERATIONS, len(thresholds) - 1)]
        H, g, pairs = np.zeros((6, 6)), np.zeros(6), 0
        for sample, target in zip(samples, targets):
            r, J = _residuals(sample, target, T, ego, threshold)
            if len(r) < 50:
                continue
            w = 1.0 / np.maximum(1.0, np.abs(r) / FIT_HUBER)
            H += (J * w[:, None]).T @ J
            g += (J * w[:, None]).T @ r
            pairs += len(r)
        if pairs < FIT_MIN_PAIRS:
            return None
        # a weak pull toward the given mount keeps a poorly constrained direction where it was;
        # it grows with the data, so it weighs the same against a sparse or a dense recording
        prior = np.eye(6) * FIT_PRIOR_PER_PAIR * pairs
        xi0 = _log(T @ np.linalg.inv(mount0))
        T = _exp(-np.linalg.solve(H + prior, g + prior @ xi0)) @ T
    return T


def _median_residual(samples, targets, ego, mount, threshold=FIT_REPORT_GATE_M) -> Optional[float]:
    values = []
    for sample, target in zip(samples, targets):
        r, _ = _residuals(sample, target, mount, ego, threshold)
        values.append(np.abs(r))
    values = np.concatenate(values) if values else np.zeros(0)
    return float(np.median(values) * 100) if len(values) >= 50 else None


def fit_mounts(
    recording: Recording,
    frames: List[FusedFrame],
    progress_cb=None,
) -> Tuple[Dict[str, np.ndarray], List[MountCorrection]]:
    """Each lidar's mount fitted from the overlaps with the other lidars, and the corrections.

    A lidar whose fit does not converge, or would move it by more than 5 degrees or 50 cm, keeps
    its given mount.
    """
    from scipy.spatial.transform import Rotation

    lidars, ego = recording.lidars, recording.ego
    given = {name: lidar.mount.copy() for name, lidar in lidars.items()}
    if len(lidars) < 2:
        logger.warning("Calibration refinement needs at least two lidars: the mount is kept.")
        return given, []
    picks = np.unique(np.linspace(0, len(frames) - 1, min(FIT_FRAMES, len(frames))).astype(int))
    fit_frames = [frames[k] for k in picks]

    samples: Dict[str, List[Optional[_FitSample]]] = {name: [] for name in lidars}
    for frame in fit_frames:
        for name in lidars:
            spin = frame.spins.get(name)
            if spin is None:
                samples[name].append(None)
                continue
            points = lidars[name].read(spin)
            r = np.linalg.norm(points.xyz, axis=1)
            keep = (r > FIT_SOURCE_RANGE[0]) & (r < FIT_TARGET_RANGE)
            time = points.time if points.time is not None else np.full(len(r), spin.time)
            samples[name].append(_FitSample(points.xyz[keep], time[keep], frame.time))
        if progress_cb is not None:
            progress_cb(1)

    mounts = {name: m.copy() for name, m in given.items()}

    def targets_for(source: str):
        """Per fit frame: the other lidars' points (vehicle frame at the frame time) and normals."""
        result = []
        for k in range(len(fit_frames)):
            parts = []
            for name in lidars:
                sample = samples[name][k]
                if name == source or sample is None or len(sample.xyz) == 0:
                    continue
                q = transform(mounts[name], sample.xyz[::3])
                parts.append(q if ego is None else ego.to_time(q, sample.time[::3], sample.t_ref))
            if not parts:
                result.append(None)
                continue
            target = np.concatenate(parts)
            target = target[np.linalg.norm(target[:, :2], axis=1) < FIT_TARGET_RANGE]
            target = _voxel_thin(target, FIT_VOXEL_M)
            if len(target) < 100:
                result.append(None)
                continue
            tree, normals, planarity = _normals(target)
            result.append((tree, normals, planarity, target))
        return result

    def source_samples(name: str):
        picked = []
        for k, sample in enumerate(samples[name]):
            if sample is None:
                picked.append(None)
                continue
            r = np.linalg.norm(sample.xyz, axis=1)
            idx = np.flatnonzero(r < FIT_SOURCE_RANGE[1])
            rng = np.random.default_rng(k)
            idx = rng.choice(idx, min(len(idx), FIT_SOURCE_POINTS), replace=False)
            picked.append(_FitSample(sample.xyz[idx], sample.time[idx], sample.t_ref))
        return picked

    def usable(srcs, tgts):
        pairs = [(s, t) for s, t in zip(srcs, tgts) if s is not None and t is not None]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    before = {}
    for name in lidars:
        srcs, tgts = usable(source_samples(name), targets_for(name))
        before[name] = _median_residual(srcs, tgts, ego, mounts[name]) if srcs else None

    # the lidars that disagree most with the others go first, so the others are fitted against
    # surfaces that already line up
    order = sorted(lidars, key=lambda n: -(before[n] if before[n] is not None else 0.0))
    failed = set()
    for rnd in range(FIT_ROUNDS):
        for name in order:
            srcs, tgts = usable(source_samples(name), targets_for(name))
            fitted = (
                _refine(srcs, tgts, ego, given[name], mounts[name], FIT_THRESHOLDS[rnd])
                if srcs
                else None
            )
            if fitted is None:
                failed.add(name)
                continue
            mounts[name] = fitted
        # pin the overall pose: trusted lidars keep their mount on average, or else the median
        corrections = {n: _log(mounts[n] @ np.linalg.inv(given[n])) for n in lidars}
        trusted = recording.options.trusted_lidars
        if trusted:
            gauge = np.mean([corrections[n] for n in trusted], axis=0)
        else:
            gauge = np.median(np.stack(list(corrections.values())), axis=0)
        G = np.linalg.inv(_exp(gauge))
        for n in lidars:
            mounts[n] = G @ mounts[n]
        logger.info(f"Calibration refinement: round {rnd + 1} of {FIT_ROUNDS} done.")

    report = []
    for name in lidars:
        delta = mounts[name] @ np.linalg.inv(given[name])
        roll, pitch, yaw = Rotation.from_matrix(delta[:3, :3]).as_euler("xyz", degrees=True)
        shift = (mounts[name][:3, 3] - given[name][:3, 3]) * 100
        angle = np.degrees(np.linalg.norm(_log(delta)[:3]))
        applied, note = True, ""
        if name in failed:
            applied, note = False, "too few overlapping surfaces with the other lidars"
        elif angle > FIT_MAX_ROTATION_DEG or np.linalg.norm(shift) > FIT_MAX_TRANSLATION_M * 100:
            applied, note = False, "the fit moved it implausibly far"
        srcs, tgts = usable(source_samples(name), targets_for(name))
        after = _median_residual(srcs, tgts, ego, mounts[name]) if srcs else None
        report.append(
            MountCorrection(
                lidar=name,
                roll_deg=roll,
                pitch_deg=pitch,
                yaw_deg=yaw,
                x_cm=shift[0],
                y_cm=shift[1],
                z_cm=shift[2],
                residual_before_cm=before[name],
                residual_after_cm=after,
                applied=applied,
                note=note,
            )
        )
    result = {c.lidar: (mounts[c.lidar] if c.applied else given[c.lidar]) for c in report}
    return result, report


def format_report(report: List[MountCorrection]) -> str:
    """The corrections as a plain-text table for the task log."""
    lines = [
        f"{'lidar':<28} {'roll°':>7} {'pitch°':>7} {'yaw°':>7} {'x cm':>6} {'y cm':>6} {'z cm':>6}"
        f" {'residual cm':>14}  note"
    ]
    for c in report:
        before = "-" if c.residual_before_cm is None else f"{c.residual_before_cm:.1f}"
        after = "-" if c.residual_after_cm is None else f"{c.residual_after_cm:.1f}"
        note = c.note if not c.applied else ""
        lines.append(
            f"{c.lidar:<28} {c.roll_deg:>7.2f} {c.pitch_deg:>7.2f} {c.yaw_deg:>7.2f}"
            f" {c.x_cm:>6.1f} {c.y_cm:>6.1f} {c.z_cm:>6.1f} {before + ' → ' + after:>14}  {note}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# cameras


class CameraView:
    """A camera as the labeling tool uses it: a pinhole without distortion.

    A camera with lens distortion gets its images undistorted to a pinhole with square pixels,
    whose focal length keeps the horizontal and vertical field of view in balance (the geometric
    mean of the focal lengths that keep the full width and the full height of the middle lines).
    """

    def __init__(self, camera: CameraSource):
        import cv2

        self.camera = camera
        self.maps = None
        self.K = camera.K.copy()
        first = camera.frame(0)
        if first is None:
            raise MultiLidarFormatError(f"camera '{camera.name}': no frame can be read")
        self.height, self.width = first.shape[:2]
        if len(camera.distortion) and np.any(camera.distortion != 0):
            w, h = self.width, self.height
            edges = np.array(
                [[[0, h / 2]], [[w - 1, h / 2]], [[w / 2, 0]], [[w / 2, h - 1]]], np.float64
            )
            und = cv2.undistortPoints(edges, camera.K, camera.distortion).reshape(-1, 2)
            f_width = (w / 2) / max(abs(und[0, 0]), abs(und[1, 0]))
            f_height = (h / 2) / max(abs(und[2, 1]), abs(und[3, 1]))
            f = float(np.sqrt(f_width * f_height))
            self.K = np.array([[f, 0, camera.K[0, 2]], [0, f, camera.K[1, 2]], [0, 0, 1.0]])
            mx, my = cv2.initUndistortRectifyMap(
                camera.K, camera.distortion, None, self.K, (w, h), cv2.CV_32FC1
            )
            self.maps = (mx, my)
            self.valid = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
        else:
            self.valid = np.ones((self.height, self.width), bool)
        self.mask = None
        if camera.mask is not None:
            mask = camera.mask.astype(np.uint8)
            if mask.shape != (self.height, self.width):
                if abs(mask.shape[1] / mask.shape[0] - self.width / self.height) > 0.01:
                    logger.warning(
                        f"camera '{camera.name}': the mask is {mask.shape[1]}×{mask.shape[0]}, "
                        f"the images {self.width}×{self.height}; it is stretched to fit."
                    )
                mask = cv2.resize(mask, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
            if self.maps is not None:
                mask = cv2.remap(mask, *self.maps, cv2.INTER_NEAREST)
            self.mask = mask > 0
        self.vehicle_to_camera = np.linalg.inv(camera.mount)

    def image(self, index: int) -> np.ndarray:
        import cv2

        image = self.camera.frame(index)
        if image is None or self.maps is None:
            return image
        return cv2.remap(image, *self.maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def extrinsic(self, t_points: float, t_camera: float, ego: Optional[EgoMotion]) -> np.ndarray:
        """4x4: vehicle frame at ``t_points`` to this camera at ``t_camera``."""
        if ego is None:
            return self.vehicle_to_camera
        return self.vehicle_to_camera @ ego.relative(t_points, t_camera)

    def project(self, points_camera: np.ndarray):
        z = points_camera[:, 2]
        ok = z > COLOR_MIN_DEPTH_M
        uv = np.zeros((len(points_camera), 2))
        uv[ok] = points_camera[ok, :2] / z[ok, None] * [self.K[0, 0], self.K[1, 1]] + self.K[:2, 2]
        ok &= (uv[:, 0] >= 0) & (uv[:, 0] < self.width) & (uv[:, 1] >= 0) & (uv[:, 1] < self.height)
        return uv, ok


def pick_camera_frame(
    view: CameraView,
    xyz: np.ndarray,
    times: Optional[np.ndarray],
    t_ref: float,
    max_gap: float,
) -> Optional[int]:
    """The camera frame for a point cloud: nearest to when the points it sees were captured."""
    t = t_ref
    if times is not None and len(xyz):
        _, ok = view.project(transform(view.vehicle_to_camera, xyz))
        if ok.sum() > 100:
            t = float(np.median(times[ok]))
    return view.camera.nearest(t, max_gap)


def colorize(
    xyz: np.ndarray,
    intensity: np.ndarray,
    shots: List[Tuple[CameraView, np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    """RGB per point from camera shots ``(view, image, extrinsic)``, and which points got one.

    Points no camera sees take a grey from their intensity: 70 + 0.7 × intensity (0–255).
    """
    import cv2

    n = len(xyz)
    rgb = np.zeros((n, 3), np.uint8)
    best = np.full(n, np.inf)
    seen = np.zeros(n, bool)
    kernel = np.ones((2 * (COLOR_WINDOW_PX // COLOR_CELL_PX) + 1,) * 2, np.uint8)
    for view, image, E in shots:
        pc = transform(E, xyz)
        uv, ok = view.project(pc)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        u, depth = uv[idx], pc[idx, 2]
        gw = (view.width + COLOR_CELL_PX - 1) // COLOR_CELL_PX
        gh = (view.height + COLOR_CELL_PX - 1) // COLOR_CELL_PX
        cell = (u[:, 1] // COLOR_CELL_PX).astype(int) * gw + (u[:, 0] // COLOR_CELL_PX).astype(int)
        zbuf = np.full(gw * gh, 1e9, np.float32)
        np.minimum.at(zbuf, cell, depth.astype(np.float32))
        # nearest depth around each cell: spans the gaps between scan lines, where a near
        # object would otherwise let the surface behind it through
        nearest = cv2.erode(zbuf.reshape(gh, gw), kernel).ravel()
        f = view.K[0, 0]
        tolerance = (
            0.25 + 0.03 * depth + depth * depth * COLOR_WINDOW_PX / (f * COLOR_CAMERA_HEIGHT_M)
        )
        visible = depth <= nearest[cell] + tolerance
        px = u.astype(int)
        visible &= view.valid[px[:, 1], px[:, 0]]
        if view.mask is not None:
            visible &= ~view.mask[px[:, 1], px[:, 0]]
        idx, px = idx[visible], px[visible]
        off_axis = np.hypot(px[:, 0] - view.K[0, 2], px[:, 1] - view.K[1, 2]) / f
        better = off_axis < best[idx]
        idx, px, off_axis = idx[better], px[better], off_axis[better]
        best[idx] = off_axis
        rgb[idx] = image[px[:, 1], px[:, 0], ::-1]
        seen[idx] = True
    level = intensity.astype(np.float32)
    if len(level) and np.nanmax(level) <= 1.0:
        level = level * 255.0
    grey = np.clip(70 + 0.7 * level, 0, 255).astype(np.uint8)
    rgb[~seen] = grey[~seen, None]
    return rgb, seen
