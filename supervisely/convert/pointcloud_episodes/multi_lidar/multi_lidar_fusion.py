"""Merging the lidars of a recording, fitting their mounts from the data, and colouring points
from the cameras.

- Merging: each frame follows a spin of the reference lidar; every other lidar contributes its
  spin nearest in time, within half a reference period. Points go into the vehicle frame with the
  lidar's mount and, with ego motion, are moved to where they were at the frame's time: point by
  point when the spin has per-point times, as a whole spin otherwise.
- Fitting the mounts: each lidar is aligned to the others where they see the same surfaces
  (multi-frame point-to-plane ICP with a weak pull toward the given mount), three times over all
  lidars, starting with those that line up worst with the others. The fit only fixes the lidars
  relative to each other, so some are held exactly as given: the trusted lidars, or else the
  reference lidar. A fit that fails, moves a lidar implausibly far, or lines it up worse with the
  others is not used: that lidar is held as given, left out of the others' targets, and the
  others are fitted again without it. It needs ego motion: without it, the vehicle's movement
  between the lidars' spins would be taken for mount errors.
- Colouring: each point takes the colour of the camera that sees it closest to that camera's
  axis, among cameras where nothing nearer hides it (a depth test on a coarse depth image);
  points no camera sees keep a grey from their intensity.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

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
FIT_MIN_FRAMES = 3  # fewer frames inside the ego motion's times: nothing is refined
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
FIT_MAX_ROTATION_DEG = 5.0
FIT_MAX_TRANSLATION_M = 0.5
# the alignment report: the share of a lidar's points (where the other lidars see a flat surface
# beside them) that lie within each distance of that surface
FIT_ALIGNED_CM = (5, 10, 20)
FIT_OVERLAP_M = 2.0
FIT_SURFACE_RADIUS_M = 0.4
FIT_ALIGNED_KEY = "5cm"  # the share a fit must not make worse...
FIT_WORSE_PCT = 1.0  # ...by more than this many percentage points

NOTE_NO_EGO = (
    "no ego motion: the vehicle's movement between the lidars' spins cannot be told from a mount "
    "error, so no mount is refined"
)
NOTE_SHORT_EGO = (
    "the ego motion covers fewer than {count} frames: the vehicle's movement cannot be told "
    "from a mount error, so no mount is refined"
)
NOTE_ANCHOR = "held as given: the {role} lidar"
NOTE_FAILED = "too few overlapping surfaces with the other lidars"
NOTE_FAR = "the fit moved it implausibly far"
NOTE_WORSE = "the fit lined it up worse with the other lidars"

# colouring
COLOR_CELL_PX = 2
COLOR_WINDOW_PX = 6
COLOR_CAMERA_HEIGHT_M = 1.9
COLOR_MIN_DEPTH_M = 0.3
CAMERA_PROBE_FRAMES = 20  # a camera's image size is read from the first of these that decodes


# ---------------------------------------------------------------------------------------------
# frames


@dataclass
class FusedFrame:
    """One frame of a merged episode: the spin of each lidar in it, at the reference time."""

    index: int
    time: float
    spins: Dict[str, Spin]


def reference_lidar(recording: Recording) -> str:
    """The lidar whose spins make the frames: ``reference_lidar``, or else the first lidar."""
    return recording.options.reference_lidar or next(iter(recording.lidar_entries))


def match_frames(recording: Recording) -> Tuple[str, List[FusedFrame], Dict[str, int]]:
    """The frames of the merged episode, the reference lidar, and spins missing per lidar."""
    lidars = recording.lidars
    reference = reference_lidar(recording)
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
    unreadable: Optional[Dict[str, MultiLidarFormatError]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Merged points of a frame in the vehicle frame at its time: xyz, intensity, lidar index,
    per-point capture time (``None`` when no spin has per-point times).

    With ``unreadable`` given, a spin that cannot be read is left out of the frame and its error
    kept there under its lidar's name; without it, the error is raised."""
    lidars, ego = recording.lidars, recording.ego
    names = list(lidars)
    xyz, intensity, source, times = [], [], [], []
    has_times = False
    for name, spin in frame.spins.items():
        lidar = lidars[name]
        try:
            points = lidar.read(spin)
        except MultiLidarFormatError as e:
            if unreadable is None:
                raise
            unreadable[name] = e
            continue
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
    aligned_before: Optional[Dict[str, float]]
    aligned_after: Optional[Dict[str, float]]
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
            # % of the lidar's points within 5, 10 and 20 cm of the other lidars' surfaces
            "aligned_before_pct": self.aligned_before,
            "aligned_after_pct": self.aligned_after,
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


def _alignment(samples, targets, ego, mount) -> Optional[Dict[str, float]]:
    """The share (%) of a lidar's points within 5, 10 and 20 cm of the other lidars' surfaces,
    over its points that have a flat patch of the other lidars beside them: a target point within
    ``FIT_OVERLAP_M``, on a plane, less than ``FIT_SURFACE_RADIUS_M`` from the point along it.

    Unlike a median residual gated at a fixed distance, it falls as soon as a mount is off: a
    lidar tilted by a degree has most of its far points tens of centimetres from the surfaces."""
    distances = []
    for sample, target in zip(samples, targets):
        q = transform(mount, sample.xyz)
        v = q if ego is None else ego.to_time(q, sample.time, sample.t_ref)
        tree, normals, planarity, target_xyz = target
        dist, idx = tree.query(v, distance_upper_bound=FIT_OVERLAP_M, workers=-1)
        near = np.isfinite(dist)
        v, dist, idx = v[near], dist[near], idx[near]
        to_plane = np.abs(np.einsum("ij,ij->i", v - target_xyz[idx], normals[idx]))
        along = np.sqrt(np.maximum(dist**2 - to_plane**2, 0.0))
        beside = (planarity[idx] > 0.3) & (along < FIT_SURFACE_RADIUS_M)
        distances.append(to_plane[beside])
    distances = np.concatenate(distances) if distances else np.zeros(0)
    if len(distances) < 50:
        return None
    return {
        f"{cm}cm": round(float(np.mean(distances < cm / 100)) * 100, 1) for cm in FIT_ALIGNED_CM
    }


def _correction(fitted: np.ndarray, given: np.ndarray):
    """Roll, pitch, yaw (deg) of fitted against given in the vehicle frame, the shift (cm) and the
    angle (deg)."""
    from scipy.spatial.transform import Rotation

    delta = fitted @ np.linalg.inv(given)
    roll, pitch, yaw = Rotation.from_matrix(delta[:3, :3]).as_euler("xyz", degrees=True)
    shift = (fitted[:3, 3] - given[:3, 3]) * 100
    angle = float(np.degrees(np.linalg.norm(_log(delta)[:3])))
    return (roll, pitch, yaw), shift, angle


def _ego_covers(recording: Recording, frame: FusedFrame) -> bool:
    """Whether the ego motion's times cover every spin of a frame, from its first point to its
    last (a spin without a start and an end: its time, give or take a period)."""
    ego = recording.ego
    for name, spin in frame.spins.items():
        period = recording.lidars[name].period
        start = spin.start if spin.start is not None else spin.time - period
        end = spin.end if spin.end is not None else spin.time + period
        if not (ego.covers(start) and ego.covers(end)):
            return False
    return True


def _kept(name: str, note: str, before=None, after=None) -> MountCorrection:
    return MountCorrection(name, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, before, after, False, note)


def fit_mounts(
    recording: Recording,
    frames: List[FusedFrame],
    progress_cb=None,
) -> Tuple[Dict[str, np.ndarray], List[MountCorrection]]:
    """Each lidar's mount fitted from the overlaps with the other lidars, and the corrections.

    The trusted lidars, or else the reference lidar, are held exactly as given: the others are
    fitted to them. A lidar whose fit fails, would move it by more than 5 degrees or 50 cm, or
    lines it up worse with the others keeps its given mount, is left out of the others' targets,
    and the others are fitted again without it. Without ego motion nothing is refined.
    """
    lidars, ego = recording.lidars, recording.ego
    given = {name: lidar.mount.copy() for name, lidar in lidars.items()}
    if len(lidars) < 2:
        logger.warning("Calibration refinement needs at least two lidars: the mount is kept.")
        return given, []
    if ego is None:
        logger.warning(
            f"'{recording.name}': refine_calibration needs ego motion (vehicle poses): without "
            "it, the vehicle's movement between the lidars' spins would be taken for mount "
            "errors. The lidar mounts are kept as given."
        )
        return given, [_kept(name, NOTE_NO_EGO) for name in lidars]

    # outside the ego motion's times the vehicle is taken to stand at its first or last pose, so
    # fit only on frames whose spins it covers
    covered = [frame for frame in frames if _ego_covers(recording, frame)]
    if len(covered) < FIT_MIN_FRAMES:
        note = NOTE_SHORT_EGO.format(count=FIT_MIN_FRAMES)
        logger.warning(f"'{recording.name}': {note}. The lidar mounts are kept as given.")
        return given, [_kept(name, note) for name in lidars]
    if len(covered) < len(frames):
        logger.info(
            f"Calibration refinement: fitting on the {len(covered)} of {len(frames)} frames "
            "inside the ego motion's times."
        )
    frames = covered

    trusted = recording.options.trusted_lidars
    anchors = list(trusted) if trusted else [reference_lidar(recording)]
    role = "trusted" if trusted else "reference"

    picks = np.unique(np.linspace(0, len(frames) - 1, min(FIT_FRAMES, len(frames))).astype(int))
    fit_frames = [frames[k] for k in picks]

    samples: Dict[str, List[Optional[_FitSample]]] = {name: [] for name in lidars}
    for frame in fit_frames:
        for name in lidars:
            spin = frame.spins.get(name)
            points = None
            if spin is not None:
                try:
                    points = lidars[name].read(spin)
                except MultiLidarFormatError as e:
                    logger.warning(f"Calibration refinement: a spin is left out: {e}")
            if points is None:
                samples[name].append(None)
                continue
            r = np.linalg.norm(points.xyz, axis=1)
            keep = (r > FIT_SOURCE_RANGE[0]) & (r < FIT_TARGET_RANGE)
            if not keep.any():  # an empty spin, or nothing within the fitting range
                samples[name].append(None)
                continue
            time = points.time if points.time is not None else np.full(len(r), spin.time)
            samples[name].append(_FitSample(points.xyz[keep], time[keep], frame.time))
        if progress_cb is not None:
            progress_cb(1)

    # kept until what they are made of changes: each lidar's points in the vehicle frame under its
    # current mount (a fit moves one lidar at a time), the targets last built (with one lidar
    # fitted, its targets stay the same from round to round; one set at a time, as each holds a
    # search tree per frame), and each alignment asked for (the checks and the report ask again)
    parts: Dict[str, Tuple[bytes, list]] = {}
    built: Dict[str, object] = {"key": None, "targets": None}
    scores: Dict[tuple, Optional[Dict[str, float]]] = {}

    def parts_for(name: str, mount: np.ndarray):
        """Per fit frame: a lidar's points in the vehicle frame at the frame time."""
        key = mount.tobytes()
        if name not in parts or parts[name][0] != key:
            result = []
            for sample in samples[name]:
                if sample is None or len(sample.xyz) == 0:
                    result.append(None)
                    continue
                q = transform(mount, sample.xyz[::3])
                result.append(ego.to_time(q, sample.time[::3], sample.t_ref))
            parts[name] = (key, result)
        return parts[name][1]

    def signature(source: str, mounts: Dict[str, np.ndarray], left_out: Set[str]) -> tuple:
        return tuple(
            (name, mounts[name].tobytes())
            for name in lidars
            if name != source and name not in left_out
        )

    def targets_for(source: str, mounts: Dict[str, np.ndarray], left_out: Set[str]):
        """Per fit frame: the other lidars' points (vehicle frame at the frame time) and normals,
        without the lidars left out. Built again only when those lidars or their mounts change."""
        key = (source, signature(source, mounts, left_out))
        if built["key"] == key:
            return built["targets"]
        built["key"] = built["targets"] = None  # the old trees go before the new ones are built
        others = [parts_for(name, mounts[name]) for name, _ in key[1]]
        result = []
        for k in range(len(fit_frames)):
            pieces = [part[k] for part in others if part[k] is not None]
            if not pieces:
                result.append(None)
                continue
            target = np.concatenate(pieces)
            target = target[np.linalg.norm(target[:, :2], axis=1) < FIT_TARGET_RANGE]
            target = _voxel_thin(target, FIT_VOXEL_M)
            if len(target) < 100:
                result.append(None)
                continue
            tree, normals, planarity = _normals(target)
            result.append((tree, normals, planarity, target))
        built["key"], built["targets"] = key, result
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

    sources = {name: source_samples(name) for name in lidars}

    def usable(name, mounts, left_out):
        pairs = [
            (s, t)
            for s, t in zip(sources[name], targets_for(name, mounts, left_out))
            if s is not None and t is not None
        ]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def alignment(name, mounts, left_out):
        key = (name, mounts[name].tobytes(), signature(name, mounts, left_out))
        if key not in scores:
            srcs, tgts = usable(name, mounts, left_out)
            scores[key] = _alignment(srcs, tgts, ego, mounts[name]) if srcs else None
        return scores[key]

    before = {name: alignment(name, given, set()) for name in lidars}
    free = [name for name in lidars if name not in anchors]
    # the lidars that line up worst with the others go first, so the others are fitted against
    # surfaces that already line up
    order = sorted(free, key=lambda n: before[n][FIT_ALIGNED_KEY] if before[n] else 100.0)

    held: Dict[str, str] = {}  # lidar → why it keeps its given mount
    wanted: Dict[str, np.ndarray] = {}  # what the fit found for a lidar that was not used
    for _ in range(len(free) + 1):
        mounts = {name: m.copy() for name, m in given.items()}
        newly: Dict[str, str] = {}
        for rnd in range(FIT_ROUNDS):
            for name in order:
                if name in held:
                    continue
                srcs, tgts = usable(name, mounts, set(held))
                fitted = (
                    _refine(srcs, tgts, ego, given[name], mounts[name], FIT_THRESHOLDS[rnd])
                    if srcs
                    else None
                )
                if fitted is None:
                    newly[name] = NOTE_FAILED
                    break
                mounts[name] = fitted
            if newly:
                break
            logger.info(f"Calibration refinement: round {rnd + 1} of {FIT_ROUNDS} done.")
        if not newly:
            for name in order:
                if name in held:
                    continue
                _, shift, angle = _correction(mounts[name], given[name])
                if (
                    angle > FIT_MAX_ROTATION_DEG
                    or np.linalg.norm(shift) > FIT_MAX_TRANSLATION_M * 100
                ):
                    newly[name] = NOTE_FAR
                    continue
                # before and after against the same lidars: from the second pass on, the held
                # ones are left out of the targets, and of the given mount's alignment too
                after = alignment(name, mounts, set(held))
                given_alignment = alignment(name, given, set(held))
                if (
                    given_alignment is not None
                    and after is not None
                    and after[FIT_ALIGNED_KEY] < given_alignment[FIT_ALIGNED_KEY] - FIT_WORSE_PCT
                ):
                    newly[name] = NOTE_WORSE
        if not newly:
            break
        for name, note in newly.items():
            if note != NOTE_FAILED:
                wanted[name] = mounts[name]
        held.update(newly)
        logger.info(
            f"Calibration refinement: {', '.join(sorted(newly))} kept as given; fitting the "
            "other lidars again without them."
        )
    for name in held:
        mounts[name] = given[name].copy()

    report = []
    for name in lidars:
        # before and after against the same lidars: those whose mounts are trusted in the end
        left_out = set(held) - {name}
        before[name] = alignment(name, given, left_out)
        after = alignment(name, mounts, left_out)
        if name in anchors:
            report.append(_kept(name, NOTE_ANCHOR.format(role=role), before[name], after))
            continue
        fitted = wanted.get(name, mounts[name])
        (roll, pitch, yaw), shift, _ = _correction(fitted, given[name])
        report.append(
            MountCorrection(
                lidar=name,
                roll_deg=roll,
                pitch_deg=pitch,
                yaw_deg=yaw,
                x_cm=shift[0],
                y_cm=shift[1],
                z_cm=shift[2],
                aligned_before=before[name],
                aligned_after=after,
                applied=name not in held,
                note=held.get(name, ""),
            )
        )
    return mounts, report


def format_report(report: List[MountCorrection]) -> str:
    """The corrections as a plain-text table for the task log."""
    lines = [
        f"{'lidar':<28} {'roll°':>7} {'pitch°':>7} {'yaw°':>7} {'x cm':>6} {'y cm':>6} {'z cm':>6}"
        f" {'≤' + FIT_ALIGNED_KEY + ' %':>14}  note"
    ]
    for c in report:
        before = "-" if not c.aligned_before else f"{c.aligned_before[FIT_ALIGNED_KEY]:.0f}"
        after = "-" if not c.aligned_after else f"{c.aligned_after[FIT_ALIGNED_KEY]:.0f}"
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
        first = None
        for index in range(min(len(camera.times), CAMERA_PROBE_FRAMES)):
            try:
                first = camera.frame(index)
            except MultiLidarFormatError as e:
                logger.warning(str(e))
            if first is not None:
                break
        if first is None:
            raise MultiLidarFormatError(f"camera '{camera.name}': no frame can be read")
        self.height, self.width = first.shape[:2]
        K = camera.K.copy()
        if camera.width and camera.height and (camera.width, camera.height) != (
            self.width,
            self.height,
        ):
            # intrinsics calibrated at another resolution: scaled to the frames' size
            logger.warning(
                f"camera '{camera.name}': the intrinsics are for {camera.width}x{camera.height} "
                f"and the frames are {self.width}x{self.height}; the intrinsics are scaled to the "
                "frames."
            )
            K[0] *= self.width / camera.width
            K[1] *= self.height / camera.height
        self.K = K.copy()
        if len(camera.distortion) and np.any(camera.distortion != 0):
            w, h = self.width, self.height
            edges = np.array(
                [[[0, h / 2]], [[w - 1, h / 2]], [[w / 2, 0]], [[w / 2, h - 1]]], np.float64
            )
            und = cv2.undistortPoints(edges, K, camera.distortion).reshape(-1, 2)
            f_width = (w / 2) / max(abs(und[0, 0]), abs(und[1, 0]))
            f_height = (h / 2) / max(abs(und[2, 1]), abs(und[3, 1]))
            f = float(np.sqrt(f_width * f_height))
            self.K = np.array([[f, 0, K[0, 2]], [0, f, K[1, 2]], [0, 0, 1.0]])
            mx, my = cv2.initUndistortRectifyMap(
                K, camera.distortion, None, self.K, (w, h), cv2.CV_32FC1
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


def seen_at(view: CameraView, xyz: np.ndarray, times: Optional[np.ndarray], t_ref: float) -> float:
    """When the points a camera sees were captured: the median time of the points it sees, or
    ``t_ref`` without per-point times."""
    if times is not None and len(xyz):
        _, ok = view.project(transform(view.vehicle_to_camera, xyz))
        if ok.sum() > 100:
            return float(np.median(times[ok]))
    return t_ref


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
