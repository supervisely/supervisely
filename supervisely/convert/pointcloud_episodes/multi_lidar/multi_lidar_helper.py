"""Reading a multi-lidar recording: its calibration, import options, lidar spins, ego motion and
camera frames.

A recording is described by one ``calibration.json``: every lidar and camera of the vehicle with
its extrinsics into one vehicle frame, the camera intrinsics, and where each sensor's data is.
Paths in it are relative to the recording's folder: the folder of ``calibration.json``, or its
parent when the file is in a ``calibration`` folder.

Times are numbers on one clock for the whole recording, in ``import_options.time_unit``
(microseconds by default), and are kept here in microseconds.
"""

import os
import shutil
import struct
import tempfile
import weakref
from dataclasses import dataclass, field, fields
from typing import Dict, List, Optional, Tuple

import numpy as np

from supervisely.io.fs import get_file_ext, get_file_name, list_files
from supervisely.io.json import load_json_file
from supervisely.sly_logger import logger

CALIBRATION_FILE_NAME = "calibration.json"
CALIBRATION_DIR_NAME = "calibration"
EGO_MOTION_DIR_NAME = "ego_motion"

LIDAR_EXTRINSICS_KEY = "extrinsics_lidar_to_vehicle"
CAMERA_EXTRINSICS_KEY = "extrinsics_camera_to_vehicle"
OPTIONS_KEY = "import_options"

TIME_UNITS_US = {"s": 1e6, "ms": 1e3, "us": 1.0, "ns": 1e-3}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
EGO_MOTION_EXTENSIONS = (".parquet", ".csv")
# a Parquet lidar is read a page at a time, one spin per batch, in pieces of this size
PARQUET_BUFFER_BYTES = 1 << 20
# a row group whose first spin takes more memory than this to read is one page (as writers leave
# it by default): its other spins are written out to disk once, spin by spin, and read from there;
# so are a group's spins when it is read backwards more than once (its rows are not in time order)
PARQUET_SPILL_BYTES = 64 << 20
PARQUET_RESTARTS = 1
# a spin's per-point times must fall within its own time span, give or take this many periods
POINT_TIME_SLACK_PERIODS = 1.0
POINT_TIME_MAX_OUTSIDE = 0.01

EXTRA_NAME = "multi-lidar"
_MISSING_EXTRA = (
    "Importing a multi-lidar recording needs the '{package}' package: "
    f"pip install 'supervisely[{EXTRA_NAME}]'"
)


def _require(module: str, package: str):
    try:
        return __import__(module)
    except ImportError as e:
        raise ImportError(_MISSING_EXTRA.format(package=package)) from e


class MultiLidarFormatError(ValueError):
    """The recording does not follow the multi-lidar format."""


class PointTimesError(MultiLidarFormatError):
    """A spin's per-point times do not fall within the spin: usually a unit that differs from
    ``import_options.time_unit``."""


# ---------------------------------------------------------------------------------------------
# options


@dataclass
class ImportOptions:
    """What the import does with a recording (``import_options`` in ``calibration.json``).

    Every step is off by default: without options, each lidar becomes its own episode, in its own
    frame, with the points as recorded and the cameras attached.
    """

    merge_lidars: bool = False
    refine_calibration: bool = False
    colorize_from_cameras: bool = False
    time_unit: str = "us"
    reference_lidar: Optional[str] = None
    trusted_lidars: Optional[List[str]] = None
    camera_time_column: str = "timestamp"
    colorize_cameras: Optional[List[str]] = None
    max_range_m: Optional[float] = None

    _FLAGS = ("merge_lidars", "refine_calibration", "colorize_from_cameras")

    @classmethod
    def from_json(cls, data: Optional[dict]) -> "ImportOptions":
        data = data or {}
        if not isinstance(data, dict):
            raise MultiLidarFormatError(f"'{OPTIONS_KEY}' must be an object, got {data!r}")
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise MultiLidarFormatError(f"Unknown {OPTIONS_KEY}: {sorted(unknown)}")
        options = cls(**data)
        for flag in cls._FLAGS:
            if not isinstance(getattr(options, flag), bool):
                raise MultiLidarFormatError(
                    f"{OPTIONS_KEY}.{flag} must be true or false, got {getattr(options, flag)!r}"
                )
        if not isinstance(options.time_unit, str) or options.time_unit not in TIME_UNITS_US:
            raise MultiLidarFormatError(
                f"{OPTIONS_KEY}.time_unit must be one of {sorted(TIME_UNITS_US)}, "
                f"got {options.time_unit!r}"
            )
        if options.max_range_m is not None and (
            isinstance(options.max_range_m, bool)
            or not isinstance(options.max_range_m, (int, float))
            or not options.max_range_m > 0
        ):
            raise MultiLidarFormatError(f"{OPTIONS_KEY}.max_range_m must be positive")
        for key in ("trusted_lidars", "colorize_cameras"):
            value = getattr(options, key)
            if value is not None and (
                not isinstance(value, list) or not all(isinstance(v, str) for v in value)
            ):
                raise MultiLidarFormatError(f"{OPTIONS_KEY}.{key} must be a list of names")
        return options

    @property
    def to_us(self) -> float:
        return TIME_UNITS_US[self.time_unit]


# ---------------------------------------------------------------------------------------------
# geometry


def pose_matrix(extrinsics: dict, where: str) -> np.ndarray:
    """4x4 sensor-to-vehicle transform from ``{"quaternion_xyzw", "translation_m"}`` or ``{"matrix"}``."""
    _require("scipy", "scipy")
    from scipy.spatial.transform import Rotation

    if not isinstance(extrinsics, dict):
        raise MultiLidarFormatError(f"{where}: extrinsics must be an object")
    T = np.eye(4)
    if "matrix" in extrinsics:
        M = np.asarray(extrinsics["matrix"], dtype=np.float64)
        if M.shape not in ((4, 4), (3, 4)) or not np.all(np.isfinite(M)):
            raise MultiLidarFormatError(f"{where}: 'matrix' must be 4x4 or 3x4 numbers")
        T[: M.shape[0]] = M
        if not np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-4):
            raise MultiLidarFormatError(f"{where}: the rotation of 'matrix' is not orthonormal")
        return T
    q = np.asarray(extrinsics.get("quaternion_xyzw"), dtype=np.float64)
    t = np.asarray(extrinsics.get("translation_m"), dtype=np.float64)
    if (
        q.shape != (4,)
        or t.shape != (3,)
        or not np.all(np.isfinite(q))
        or not np.all(np.isfinite(t))
    ):
        raise MultiLidarFormatError(
            f"{where}: needs 'quaternion_xyzw' (4 numbers) and 'translation_m' (3 numbers)"
        )
    if np.linalg.norm(q) < 1e-6:
        raise MultiLidarFormatError(f"{where}: the quaternion is zero")
    T[:3, :3] = Rotation.from_quat(q / np.linalg.norm(q)).as_matrix()
    T[:3, 3] = t
    return T


def transform(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ T[:3, :3].T + T[:3, 3]


# ---------------------------------------------------------------------------------------------
# PCD


_PCD_TYPES = {
    ("F", 4): "f4",
    ("F", 8): "f8",
    ("U", 1): "u1",
    ("U", 2): "u2",
    ("U", 4): "u4",
    ("U", 8): "u8",
    ("I", 1): "i1",
    ("I", 2): "i2",
    ("I", 4): "i4",
    ("I", 8): "i8",
}


def _lzf_decompress(data: bytes, size: int) -> bytes:
    """LZF, as PCL writes ``binary_compressed`` PCD files."""
    out = bytearray(size)
    i = o = 0
    n = len(data)
    while i < n:
        ctrl = data[i]
        i += 1
        if ctrl < 32:
            length = ctrl + 1
            if o + length > size or i + length > n:
                raise ValueError("corrupt LZF data")
            out[o : o + length] = data[i : i + length]
            i += length
            o += length
        else:
            length = ctrl >> 5
            if length == 7:
                length += data[i]
                i += 1
            ref = o - ((ctrl & 0x1F) << 8) - data[i] - 1
            i += 1
            length += 2
            if ref < 0 or o + length > size:
                raise ValueError("corrupt LZF data")
            for _ in range(length):  # the copy may overlap itself
                out[o] = out[ref]
                o += 1
                ref += 1
    if o != size:
        raise ValueError("corrupt LZF data")
    return bytes(out)


def read_pcd(path: str) -> Dict[str, np.ndarray]:
    """Fields of a PCD file (``ascii``, ``binary`` or ``binary_compressed``), one array per field."""
    with open(path, "rb") as f:
        header = {}
        while True:
            line = f.readline()
            if not line:
                raise MultiLidarFormatError(f"{path}: not a PCD file (no DATA line)")
            line = line.decode("ascii", errors="replace").strip()
            if not line or line.startswith("#"):
                continue
            key, *values = line.split()
            header[key.upper()] = values
            if key.upper() == "DATA":
                break
        body = f.read()
    try:
        names = header["FIELDS"]
        sizes = [int(s) for s in header["SIZE"]]
        types = [t.upper() for t in header["TYPE"]]
        counts = [int(c) for c in header.get("COUNT", ["1"] * len(names))]
        n = (
            int(header["POINTS"][0])
            if "POINTS" in header
            else int(header["WIDTH"][0]) * int(header.get("HEIGHT", ["1"])[0])
        )
        kind = header["DATA"][0].lower()
        dtypes = [_PCD_TYPES[(t, s)] for t, s in zip(types, sizes)]
    except (KeyError, ValueError, IndexError) as e:
        raise MultiLidarFormatError(f"{path}: unreadable PCD header ({e!r})") from e

    if not (len(names) == len(sizes) == len(types) == len(counts)) or n < 0:
        raise MultiLidarFormatError(f"{path}: the PCD header's FIELDS, SIZE, TYPE and COUNT differ")
    # PCL pads records with fields named "_": they hold no values and may repeat
    columns = []
    for k, (name, dt, count) in enumerate(zip(names, dtypes, counts)):
        name = f" pad{k}" if name == "_" else name
        columns.extend([(name if count == 1 else f"{name}_{j}", dt) for j in range(count)])
    if len({c for c, _ in columns}) != len(columns):
        raise MultiLidarFormatError(f"{path}: a PCD field name repeats")
    try:
        result = _pcd_body(body, kind, columns, n)
    except MultiLidarFormatError:
        raise
    except Exception as e:
        raise MultiLidarFormatError(f"{path}: unreadable PCD data ({e!r})") from e
    if result is None:
        raise MultiLidarFormatError(f"{path}: unsupported PCD DATA '{kind}'")
    return {c: v for c, v in result.items() if not c.startswith(" pad")}


def _pcd_body(body: bytes, kind: str, columns, n: int) -> Optional[Dict[str, np.ndarray]]:
    if n == 0:
        return {c: np.zeros(0, dt) for c, dt in columns}
    if kind == "ascii":
        lines = [line for line in body.decode("ascii").splitlines() if line.strip()][:n]
        if len(lines) < n:
            raise ValueError(f"{len(lines)} rows for {n} points")
        rows = np.loadtxt(lines, dtype=np.float64, ndmin=2)
        if rows.shape[1] != len(columns):
            raise ValueError(f"{rows.shape[1]} values per row for {len(columns)} fields")
        return {c: rows[:, k].astype(dt) for k, (c, dt) in enumerate(columns)}
    if kind == "binary":
        dtype = np.dtype([(c, "<" + dt) for c, dt in columns])
        if len(body) < n * dtype.itemsize:
            raise ValueError(f"{len(body)} bytes of data for {n} points of {dtype.itemsize}")
        rec = np.frombuffer(body, dtype=dtype, count=n)
        return {c: rec[c].copy() for c, _ in columns}
    if kind == "binary_compressed":
        compressed, raw = struct.unpack("<II", body[:8])
        if len(body) < 8 + compressed:
            raise ValueError("the compressed data is cut short")
        if raw != n * sum(np.dtype("<" + dt).itemsize for _, dt in columns):
            raise ValueError(f"{raw} bytes uncompressed for {n} points")
        data = _decompress_lzf(body[8 : 8 + compressed], raw)
        sizes = [np.dtype("<" + dt).itemsize for _, dt in columns]
        if len(data) < n * sum(sizes):
            raise ValueError(f"{len(data)} bytes of data for {n} points")
        result, offset = {}, 0
        for (c, dt), size in zip(columns, sizes):  # column-major: a field's values, then the next
            result[c] = np.frombuffer(data, dtype="<" + dt, count=n, offset=offset).copy()
            offset += n * size
        return result
    return None


def _decompress_lzf(data: bytes, size: int) -> bytes:
    """LZF with the ``lzf`` module when it is installed (much faster), else in Python."""
    try:
        import lzf  # pylint: disable=import-outside-toplevel

        out = lzf.decompress(data, size)
        if out is None or len(out) != size:
            raise ValueError("corrupt LZF data")
        return out
    except ImportError:
        return _lzf_decompress(data, size)


def write_pcd(
    path: str,
    xyz: np.ndarray,
    intensity: Optional[np.ndarray] = None,
    rgb: Optional[np.ndarray] = None,
) -> None:
    """A binary PCD with x y z, then intensity and the packed ``rgb`` field when given."""
    n = len(xyz)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if intensity is not None:
        fields.append(("intensity", "<f4"))
    if rgb is not None:
        fields.append(("rgb", "<f4"))
    rec = np.zeros(n, dtype=fields)
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if intensity is not None:
        rec["intensity"] = intensity
    if rgb is not None:
        c = np.asarray(rgb, dtype=np.uint32)
        rec["rgb"] = ((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).view(np.float32)
    names = [name for name, _ in fields]
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
        f"FIELDS {' '.join(names)}\nSIZE {' '.join(['4'] * len(names))}\n"
        f"TYPE {' '.join(['F'] * len(names))}\nCOUNT {' '.join(['1'] * len(names))}\n"
        f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())


# ---------------------------------------------------------------------------------------------
# sensors


@dataclass
class Spin:
    """One lidar sweep: its time (microseconds) and how to read its points."""

    time: float
    start: Optional[float] = None
    end: Optional[float] = None
    path: Optional[str] = None  # a PCD file
    row: Optional[int] = None  # a row of the lidar's parquet


@dataclass
class SpinPoints:
    """Points of one spin in the lidar's own frame, with intensity and per-point time (us)."""

    xyz: np.ndarray
    intensity: np.ndarray
    time: Optional[np.ndarray]


class LidarSource:
    """The spins of one lidar: a parquet table of Draco point clouds, or a folder of PCD files."""

    def __init__(self, name: str, entry: dict, root: str, options: ImportOptions):
        self.name = name
        where = f"lidar '{name}'"
        self.mount = pose_matrix(entry.get(LIDAR_EXTRINSICS_KEY), where)
        points = entry.get("points")
        if not isinstance(points, str):
            raise MultiLidarFormatError(f"{where}: 'points' must be a path")
        self.path = os.path.normpath(os.path.join(root, points))
        self.tick_us = entry.get("point_time_tick_us")
        if self.tick_us is not None and not (
            isinstance(self.tick_us, (int, float)) and self.tick_us > 0
        ):
            raise MultiLidarFormatError(f"{where}: 'point_time_tick_us' must be positive")
        self._to_us = options.to_us
        self._time_unit = options.time_unit
        self._parquet = None
        self._reader = None  # (row group, next row, batch iterator) of the Parquet being read
        self._last_blob: Optional[Tuple[int, bytes]] = None
        self._spill_dir: Optional[str] = None
        self._spill_cleanup = None
        self._spilled: Dict[int, Tuple[str, int, int]] = {}  # row → (file, offset, size)
        self._in_memory: Dict[int, object] = {}  # row group → its blobs, when the disk is full
        self._one_page: set = set()  # row groups to read from disk
        self._restarts: Dict[int, int] = {}  # row group → times it was read again from its start
        self._damaged: Dict[int, Tuple[int, str]] = {}  # row group → (first bad row, why)
        if os.path.isdir(self.path):
            self.kind = "pcd"
            self.spins = self._pcd_spins()
        elif os.path.isfile(self.path) and get_file_ext(self.path).lower() == ".parquet":
            self.kind = "parquet"
            self.spins = self._parquet_spins()
        else:
            raise MultiLidarFormatError(
                f"{where}: '{points}' is neither a folder of PCD files nor a .parquet file"
            )
        if not self.spins:
            raise MultiLidarFormatError(f"{where}: no spins in '{points}'")
        times = np.array([s.time for s in self.spins])
        self._times = times
        self._period = float(np.median(np.diff(times))) if len(times) > 1 else 0.0

    def _pcd_spins(self) -> List[Spin]:
        spins = []
        for path in list_files(self.path, [".pcd"], ignore_valid_extensions_case=True):
            if _hidden(path):
                continue
            try:
                t = float(get_file_name(path)) * self._to_us
            except ValueError as e:
                raise MultiLidarFormatError(
                    f"lidar '{self.name}': PCD file names must be their times, got '{path}'"
                ) from e
            spins.append(Spin(time=t, path=path))
        return _unique_times(sorted(_finite_spins(spins, self.name), key=lambda s: s.time), self.name)

    def _parquet_file(self):
        """The open Parquet file: opened again when ``close()`` closed it."""
        if self._parquet is None:
            _require("pyarrow", "pyarrow")
            import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel,import-error

            try:
                # buffered reads without pre-buffering: a column chunk is read in pieces, not whole
                self._parquet = pq.ParquetFile(
                    self.path, buffer_size=PARQUET_BUFFER_BYTES, pre_buffer=False
                )
            except Exception as e:
                raise MultiLidarFormatError(
                    f"lidar '{self.name}': unreadable parquet ({e!r})"
                ) from e
        return self._parquet

    def _close_parquet(self) -> None:
        if self._parquet is not None:
            self._parquet.close()
            self._parquet = None

    def _parquet_spins(self) -> List[Spin]:
        """Spin times from the timestamp columns only: the point clouds are read when used. The
        file is closed again: a recording's lidars are all read before any of them is used."""
        needed = ["spin_start_timestamp", "spin_end_timestamp", "draco_encoded_pointcloud"]
        try:
            parquet = self._parquet_file()
            columns = set(parquet.schema_arrow.names)
            if not set(needed).issubset(columns):
                raise MultiLidarFormatError(
                    f"lidar '{self.name}': the parquet needs columns {needed}"
                )
            table = parquet.read(columns=needed[:2])
            group_rows = [
                parquet.metadata.row_group(k).num_rows
                for k in range(parquet.metadata.num_row_groups)
            ]
        finally:
            self._close_parquet()
        start = table.column(0).to_numpy(zero_copy_only=False).astype(np.float64) * self._to_us
        end = table.column(1).to_numpy(zero_copy_only=False).astype(np.float64) * self._to_us
        self._group_starts = np.cumsum([0] + group_rows)
        spins = [
            Spin(time=0.5 * (s + e), start=s, end=e, row=k)
            for k, (s, e) in enumerate(zip(start, end))
        ]
        return _unique_times(sorted(_finite_spins(spins, self.name), key=lambda s: s.time), self.name)

    def _blob(self, row: int) -> bytes:
        """One spin's Draco blob, streamed: a row group is read forward one spin at a time, so
        only the page being read is in memory, never the whole group. A group that is one page,
        or whose rows are not in time order, is written to disk once and read from there. The
        last blob is kept, for a lidar slower than the reference."""
        if row in self._spilled:
            path, offset, size = self._spilled[row]
            with open(path, "rb") as f:
                f.seek(offset)
                return f.read(size)
        if self._last_blob is not None and self._last_blob[0] == row:
            return self._last_blob[1]
        import pyarrow as pa  # pylint: disable=import-outside-toplevel,import-error

        group = int(np.searchsorted(self._group_starts, row, side="right") - 1)
        first_row = int(self._group_starts[group])
        if group in self._damaged and row >= self._damaged[group][0]:
            raise MultiLidarFormatError(self._damaged[group][1])
        if group in self._in_memory:
            return self._in_memory[group][row - first_row].as_py()
        if group in self._one_page:
            return self._spill(group, row)
        if self._reader is not None and self._reader[0] == group and row < self._reader[1]:
            self._restarts[group] = self._restarts.get(group, 0) + 1
            if self._restarts[group] > PARQUET_RESTARTS:
                return self._spill(group, row)  # its rows are not in time order
            self._reader = None
        fresh = self._reader is None or self._reader[0] != group
        if fresh:
            self._reader = None
            batches = self._parquet_file().iter_batches(
                batch_size=1,
                row_groups=[group],
                columns=["draco_encoded_pointcloud"],
                use_threads=False,
            )
            self._reader = (group, first_row, batches)
        group, current, batches = self._reader
        allocated = pa.total_allocated_bytes()
        try:
            for batch in batches:
                first, current = current, current + batch.num_rows
                self._reader = (group, current, batches)
                if current > row:
                    blob = batch.column(0)[row - first].as_py()
                    self._last_blob = (row, blob)
                    if fresh and pa.total_allocated_bytes() - allocated > PARQUET_SPILL_BYTES:
                        # one page holds the whole group: free it, read the other spins from disk
                        self._one_page.add(group)
                        self._reader = None
                    return blob
        except Exception as e:  # pylint: disable=broad-except
            self._reader = None
            raise MultiLidarFormatError(self._mark_damaged(group, current, e)) from e
        self._reader = None
        raise MultiLidarFormatError(f"lidar '{self.name}': the parquet has no row {row}")

    def _spill(self, group: int, row: int) -> bytes:
        """Write a row group's blobs to disk (in the order of its rows) and read ``row`` back. When
        the disk has no room, the group is read into memory instead."""
        self._reader = None
        self._last_blob = None
        self._one_page.discard(group)
        current = int(self._group_starts[group])
        written: Dict[int, Tuple[str, int, int]] = {}
        path = None
        try:
            if self._spill_dir is None:
                self._spill_dir = tempfile.mkdtemp(prefix="multi-lidar-parquet-")
                # removed on close(), or when the source is dropped or the process ends
                self._spill_cleanup = weakref.finalize(self, shutil.rmtree, self._spill_dir, True)
            path = os.path.join(self._spill_dir, f"{group}.bin")
            with open(path, "wb") as f:
                batches = self._parquet_file().iter_batches(
                    batch_size=1,
                    row_groups=[group],
                    columns=["draco_encoded_pointcloud"],
                    use_threads=False,
                )
                while True:
                    try:
                        batch = next(batches)
                    except StopIteration:
                        break
                    except Exception as e:  # pylint: disable=broad-except
                        self._mark_damaged(group, current, e)  # the rows before it are kept
                        break
                    for blob in batch.column(0).to_pylist():
                        blob = blob or b""  # a null cell: empty, so the spin is left out as unreadable
                        written[current] = (path, f.tell(), len(blob))
                        f.write(blob)
                        current += 1
                    del batch
        except OSError as e:  # writing failed (a full disk): not the parquet's fault
            logger.warning(
                f"lidar '{self.name}': row group {group} of the parquet cannot be written to "
                f"disk ({e}); it is read into memory instead."
            )
            if path is not None and os.path.exists(path):
                os.remove(path)
            try:
                column = self._parquet_file().read_row_group(
                    group, columns=["draco_encoded_pointcloud"]
                )
            except Exception as error:  # pylint: disable=broad-except
                raise MultiLidarFormatError(
                    self._mark_damaged(group, int(self._group_starts[group]), error)
                ) from error
            self._in_memory[group] = column.column(0)
            return self._blob(row)
        self._spilled.update(written)
        if row not in self._spilled:
            if group in self._damaged and row >= self._damaged[group][0]:
                raise MultiLidarFormatError(self._damaged[group][1])
            raise MultiLidarFormatError(f"lidar '{self.name}': the parquet has no row {row}")
        return self._blob(row)

    def _mark_damaged(self, group: int, row: int, error: Exception) -> str:
        """Note that a row group cannot be read from ``row`` on, and say so."""
        if group in self._damaged and self._damaged[group][0] <= row:
            return self._damaged[group][1]
        last = int(self._group_starts[group + 1]) - 1
        note = (
            f"lidar '{self.name}': the parquet cannot be read from row {row} ({error!r}); rows "
            f"{row} to {last} of its row group {group} are left out"
        )
        self._damaged[group] = (row, note)
        return note

    def close(self) -> None:
        """Free what reading the spins holds: the Parquet file and the page being read, and the
        row groups written to disk or read into memory. Reading a spin again opens the file again.
        """
        self._reader = None
        self._last_blob = None
        self._close_parquet()
        if self._spill_cleanup is not None:
            self._spill_cleanup()  # removes the spill folder
        self._spill_dir = None
        self._spill_cleanup = None
        self._spilled = {}
        self._in_memory = {}
        self._one_page = set()
        self._restarts = {}
        self._damaged = {}

    @property
    def times(self) -> np.ndarray:
        return self._times

    @property
    def period(self) -> float:
        return self._period

    def read(self, spin: Spin) -> SpinPoints:
        if self.kind == "pcd":
            points = self._read_pcd(spin)
        else:
            points = self._read_draco(spin)
        self._check_point_times(spin, points.time)
        return points

    def _check_point_times(self, spin: Spin, time: Optional[np.ndarray]) -> None:
        """Per-point times must fall within their spin: a unit mismatch would otherwise put every
        point at the first or the last ego pose."""
        if time is None or len(time) == 0:
            return
        slack = POINT_TIME_SLACK_PERIODS * (self.period if self.period > 0 else 1e6)
        start = spin.start if spin.start is not None else spin.time
        end = spin.end if spin.end is not None else spin.time
        outside = (time < start - slack) | (time > end + slack)
        if outside.mean() > POINT_TIME_MAX_OUTSIDE:
            raise PointTimesError(
                f"lidar '{self.name}': the per-point times of the spin at "
                f"{spin.time / self._to_us:g} run from {time.min() / self._to_us:g} to "
                f"{time.max() / self._to_us:g} ({self._time_unit}), outside the spin. The "
                "points' 'timestamp' or 'time_offset' field must be in import_options.time_unit, "
                "on the spins' clock"
                + (", and point_time_tick_us must be the counter's tick" if self.tick_us else "")
                + "."
            )

    def _read_pcd(self, spin: Spin) -> SpinPoints:
        data = read_pcd(spin.path)
        if not {"x", "y", "z"}.issubset(data):
            raise MultiLidarFormatError(f"{spin.path}: no x y z fields")
        xyz = np.stack([data["x"], data["y"], data["z"]], 1).astype(np.float64)
        n = len(xyz)
        intensity = data.get("intensity", np.zeros(n)).astype(np.float32)
        time = None
        if "timestamp" in data:
            time = data["timestamp"].astype(np.float64) * self._to_us
        elif "time_offset" in data:
            time = spin.time + data["time_offset"].astype(np.float64) * self._to_us
        return _finite(SpinPoints(xyz, intensity, time))

    def _read_draco(self, spin: Spin) -> SpinPoints:
        draco = _require("DracoPy", "DracoPy")
        blob = self._blob(spin.row)
        try:
            mesh = draco.decode(blob)
        except Exception as e:
            raise MultiLidarFormatError(
                f"lidar '{self.name}': spin {spin.row} is not a Draco point cloud ({e!r})"
            ) from e
        xyz = np.asarray(mesh.points, dtype=np.float64).reshape(-1, 3)
        colors = getattr(mesh, "colors", None)
        intensity = np.zeros(len(xyz), np.float32)
        time = None
        if colors is not None:
            colors = np.asarray(colors)
            if colors.ndim == 2 and len(colors) == len(xyz) and colors.shape[1] >= 1:
                intensity = colors[:, 0].astype(np.float32)
            if colors.ndim == 2 and len(colors) == len(xyz) and colors.shape[1] >= 3:
                tick = colors[:, 2].astype(np.int64) * 256 + colors[:, 1].astype(np.int64)
                time = self._tick_times(spin, tick)
        return _finite(SpinPoints(xyz, intensity, time))

    def _tick_times(self, spin: Spin, tick: np.ndarray) -> Optional[np.ndarray]:
        """Point times from the 16-bit counter of the colour attribute (channel 2 high byte)."""
        if self.tick_us is not None:
            return spin.start + tick * float(self.tick_us)
        # without a stated tick, the counter spans the spin: its largest value is the spin's end
        top = int(tick.max()) if len(tick) else 0
        if top <= 0 or spin.end is None or spin.end <= spin.start:
            return None
        return spin.start + tick * ((spin.end - spin.start) / top)


def _hidden(path: str) -> bool:
    """A hidden file, such as the ``._`` sidecar files macOS adds to an archive."""
    return os.path.basename(path).startswith(".")


def _finite_spins(spins: List[Spin], lidar: str) -> List[Spin]:
    """The spins whose times are numbers: a blank or NaN time leaves its spin out."""
    finite = [
        spin
        for spin in spins
        if all(t is None or np.isfinite(t) for t in (spin.time, spin.start, spin.end))
    ]
    if len(finite) < len(spins):
        logger.warning(
            f"lidar '{lidar}': {len(spins) - len(finite)} spins have no valid time and are "
            "skipped."
        )
    return finite


def _unique_times(spins: List[Spin], lidar: str) -> List[Spin]:
    """Spins sorted by time, the first of any with the same time kept."""
    unique = [spin for k, spin in enumerate(spins) if k == 0 or spin.time != spins[k - 1].time]
    if len(unique) < len(spins):
        logger.warning(
            f"lidar '{lidar}': {len(spins) - len(unique)} spins repeat the time of another "
            "and are skipped."
        )
    return unique


def _finite(points: SpinPoints) -> SpinPoints:
    """The points with finite coordinates and, when the spin has per-point times, finite times."""
    keep = np.all(np.isfinite(points.xyz), axis=1)
    if points.time is not None:
        keep &= np.isfinite(points.time)
    if keep.all():
        return points
    return SpinPoints(
        points.xyz[keep],
        points.intensity[keep],
        None if points.time is None else points.time[keep],
    )


class CameraSource:
    """The frames of one camera: a video with a table of frame times, or a folder of images."""

    def __init__(self, name: str, entry: dict, root: str, options: ImportOptions):
        cv2 = _require("cv2", "opencv-python")
        self.name = name
        where = f"camera '{name}'"
        self.mount = pose_matrix(entry.get(CAMERA_EXTRINSICS_KEY), where)
        intr = entry.get("intrinsics")
        if not isinstance(intr, dict):
            raise MultiLidarFormatError(f"{where}: 'intrinsics' must be an object")
        try:
            self.K = np.array(
                [[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]],
                dtype=np.float64,
            )
        except KeyError as e:
            raise MultiLidarFormatError(f"{where}: intrinsics need fx, fy, cx, cy") from e
        except (TypeError, ValueError) as e:
            raise MultiLidarFormatError(f"{where}: intrinsics fx, fy, cx, cy must be numbers") from e
        if not np.all(np.isfinite(self.K)) or self.K[0, 0] <= 0 or self.K[1, 1] <= 0:
            raise MultiLidarFormatError(
                f"{where}: intrinsics fx, fy, cx, cy must be numbers, with fx and fy positive"
            )
        self.distortion = np.asarray(intr.get("distortion") or [], dtype=np.float64).ravel()
        if len(self.distortion) and not 4 <= len(self.distortion) <= 14:
            raise MultiLidarFormatError(
                f"{where}: 'distortion' must have 4 to 14 OpenCV coefficients (k1 k2 p1 p2 ...)"
            )
        if len(self.distortion):  # OpenCV takes 4, 5, 8, 12 or 14: the missing ones are zero
            size = next(k for k in (4, 5, 8, 12, 14) if k >= len(self.distortion))
            self.distortion = np.pad(self.distortion, (0, size - len(self.distortion)))
        self.width = intr.get("width")
        self.height = intr.get("height")
        for key in ("width", "height"):
            value = intr.get(key)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
            ):
                raise MultiLidarFormatError(
                    f"{where}: intrinsics '{key}' must be a positive whole number of pixels"
                )
        self._to_us = options.to_us
        self._capture = None
        self._position = 0
        self._cache: Dict[int, np.ndarray] = {}
        self.video = self.images = None
        if "video" in entry:
            self.video = os.path.normpath(os.path.join(root, entry["video"]))
            stamps = entry.get("frame_timestamps")
            if not isinstance(stamps, str):
                raise MultiLidarFormatError(f"{where}: a video needs 'frame_timestamps'")
            self.times = self._video_times(
                os.path.normpath(os.path.join(root, stamps)), options.camera_time_column
            )
            if not os.path.isfile(self.video):
                raise MultiLidarFormatError(f"{where}: no video '{entry['video']}'")
            capture = cv2.VideoCapture(self.video)
            readable, _ = capture.read()
            frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            capture.release()
            if not readable:
                raise MultiLidarFormatError(
                    f"{where}: no frame of '{entry['video']}' can be decoded (a damaged file, "
                    "or a codec this system cannot read)"
                )
            if 0 < frames < len(self.times):
                logger.warning(
                    f"{where}: the video has {frames} frames and its time table "
                    f"{len(self.times)} rows; the rows after frame {frames} are not used."
                )
                self.times = self.times[:frames]
        elif "images" in entry:
            folder = os.path.normpath(os.path.join(root, entry["images"]))
            paths = (
                list_files(folder, list(IMAGE_EXTENSIONS), ignore_valid_extensions_case=True)
                if os.path.isdir(folder)
                else []
            )
            try:
                timed = sorted(
                    (float(get_file_name(p)) * self._to_us, p) for p in paths if not _hidden(p)
                )
            except ValueError as e:
                raise MultiLidarFormatError(f"{where}: image file names must be their times") from e
            timed = [(t, p) for t, p in timed if np.isfinite(t)]
            self.images = [p for _, p in timed]
            self.times = np.array([t for t, _ in timed])
        else:
            raise MultiLidarFormatError(f"{where}: needs 'video' or 'images'")
        if len(self.times) == 0:
            raise MultiLidarFormatError(f"{where}: no frames")
        self.mask = None
        if entry.get("mask") is not None:
            mask = cv2.imread(os.path.normpath(os.path.join(root, entry["mask"])), 0)
            if mask is None:
                raise MultiLidarFormatError(f"{where}: cannot read mask '{entry['mask']}'")
            self.mask = mask > 0

    def _video_times(self, path: str, column: str) -> np.ndarray:
        pd = _require("pandas", "pandas")
        if get_file_ext(path).lower() == ".csv":
            table = pd.read_csv(path)
        else:
            _require("pyarrow", "pyarrow")
            table = pd.read_parquet(path)
        if column not in table.columns:
            raise MultiLidarFormatError(
                f"camera '{self.name}': no column '{column}' in '{os.path.basename(path)}' "
                f"(import_options.camera_time_column); columns: {list(table.columns)}"
            )
        times = pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=np.float64)
        bad = int(np.count_nonzero(~np.isfinite(times)))
        if bad == len(times):
            raise MultiLidarFormatError(
                f"camera '{self.name}': no valid time in column '{column}' of "
                f"'{os.path.basename(path)}'"
            )
        if bad:
            # a row is a video frame: the row stays, and its frame is never used
            logger.warning(
                f"camera '{self.name}': {bad} rows of '{os.path.basename(path)}' have no valid "
                "time; their video frames are not used."
            )
        return times * self._to_us

    def nearest(self, t: float, max_gap: float) -> Optional[int]:
        if len(self.times) == 0:
            return None
        with np.errstate(invalid="ignore"):
            gaps = np.where(np.isfinite(self.times), np.abs(self.times - t), np.inf)
        k = int(np.argmin(gaps))
        return k if abs(self.times[k] - t) <= max_gap else None

    def frame(self, index: int) -> Optional[np.ndarray]:
        """The image of frame ``index`` (BGR), read in order and cached for the frames nearby;
        ``None`` when a video ends before it."""
        cv2 = _require("cv2", "opencv-python")
        if index in self._cache:
            return self._cache[index]
        if self.images is not None:
            image = cv2.imread(self.images[index])
            if image is None:
                raise MultiLidarFormatError(
                    f"camera '{self.name}': cannot read {self.images[index]}"
                )
        else:
            if self._capture is None or index < self._position:
                if self._capture is not None:
                    self._capture.release()
                self._capture = cv2.VideoCapture(self.video)
                self._position = 0
            image = None
            while self._position <= index:
                ok, image = self._capture.read()
                if not ok:
                    # the video ends before its time table does: keep the frames it has
                    logger.warning(
                        f"camera '{self.name}': the video ends at frame {self._position} of "
                        f"{len(self.times)} in its time table; later frames are not used."
                    )
                    self.times = self.times[: self._position]
                    return None
                self._position += 1
        for k in [k for k in self._cache if k < index - 4]:
            del self._cache[k]
        self._cache[index] = image
        return image

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._cache.clear()


class EgoMotion:
    """Vehicle poses (vehicle to world) over time, interpolated.

    When the table also has body-frame velocities (``vx, vy, vz``), positions are integrated from
    them and pulled to the logged positions over about a second, so that position noise between
    samples does not move the points.
    """

    def __init__(self, path: str, options: ImportOptions, smooth_s: float = 1.0):
        pd = _require("pandas", "pandas")
        _require("scipy", "scipy")
        from scipy.spatial.transform import Rotation, Slerp

        if get_file_ext(path).lower() == ".csv":
            table = pd.read_csv(path)
        else:
            _require("pyarrow", "pyarrow")
            table = pd.read_parquet(path)
        needed = ["timestamp", "x", "y", "z", "qx", "qy", "qz", "qw"]
        if not set(needed).issubset(table.columns):
            raise MultiLidarFormatError(
                f"ego motion '{os.path.basename(path)}' needs columns {needed}"
            )
        table = table.sort_values("timestamp").drop_duplicates("timestamp")
        table = table[np.all(np.isfinite(table[needed].to_numpy(dtype=np.float64)), axis=1)]
        if len(table) < 2:
            raise MultiLidarFormatError(
                f"ego motion '{os.path.basename(path)}': fewer than 2 poses"
            )
        self.t = table["timestamp"].to_numpy(dtype=np.float64) * options.to_us
        self.position = table[["x", "y", "z"]].to_numpy(dtype=np.float64)
        self.rotation = Rotation.from_quat(
            table[["qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64)
        )
        if {"vx", "vy", "vz"}.issubset(table.columns) and smooth_s > 0:
            velocity = table[["vx", "vy", "vz"]].to_numpy(dtype=np.float64)
            if np.all(np.isfinite(velocity)):
                self.position = self._smooth(velocity, smooth_s)
        self._slerp = Slerp(self.t, self.rotation)

    def _smooth(self, body_velocity: np.ndarray, smooth_s: float) -> np.ndarray:
        from scipy.ndimage import gaussian_filter1d

        seconds = self.t / 1e6
        world_velocity = self.rotation.apply(body_velocity)
        steps = 0.5 * (world_velocity[1:] + world_velocity[:-1]) * np.diff(seconds)[:, None]
        integrated = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
        sigma = smooth_s / max(float(np.median(np.diff(seconds))), 1e-6)
        drift = gaussian_filter1d(self.position - integrated, sigma, axis=0, mode="nearest")
        return integrated + drift

    def covers(self, t: float) -> bool:
        return self.t[0] <= t <= self.t[-1]

    def pose(self, t) -> Tuple["object", np.ndarray]:
        t = np.clip(np.atleast_1d(np.asarray(t, dtype=np.float64)), self.t[0], self.t[-1])
        position = np.stack([np.interp(t, self.t, self.position[:, k]) for k in range(3)], 1)
        return self._slerp(t), position

    def to_time(self, points: np.ndarray, times, t_ref: float) -> np.ndarray:
        """Vehicle-frame points captured at ``times`` moved into the vehicle frame at ``t_ref``."""
        if len(points) == 0:
            return np.zeros((0, 3))
        rot, pos = self.pose(times)
        world = rot.apply(points) + pos
        rot_ref, pos_ref = self.pose([t_ref])
        return rot_ref[0].inv().apply(world - pos_ref[0])

    def relative(self, t_from: float, t_to: float) -> np.ndarray:
        """4x4: vehicle frame at ``t_from`` to the vehicle frame at ``t_to``."""
        ra, pa = self.pose([t_from])
        rb, pb = self.pose([t_to])
        T = np.eye(4)
        T[:3, :3] = (rb[0].inv() * ra[0]).as_matrix()
        T[:3, 3] = rb[0].inv().apply(pa[0] - pb[0])
        return T


# ---------------------------------------------------------------------------------------------
# recording


@dataclass
class Recording:
    """One recording: a ``calibration.json`` and the data it names."""

    name: str
    root: str
    calibration_path: str
    options: ImportOptions
    lidar_entries: Dict[str, dict]
    camera_entries: Dict[str, dict]
    ego_motion_path: Optional[str]
    _lidars: Optional[Dict[str, LidarSource]] = field(default=None, repr=False)
    _cameras: Optional[Dict[str, CameraSource]] = field(default=None, repr=False)
    _ego: Optional[EgoMotion] = field(default=None, repr=False)

    @property
    def lidars(self) -> Dict[str, LidarSource]:
        if self._lidars is None:
            self._lidars = {
                n: LidarSource(n, e, self.root, self.options) for n, e in self.lidar_entries.items()
            }
        return self._lidars

    @property
    def cameras(self) -> Dict[str, CameraSource]:
        if self._cameras is None:
            self._cameras = {
                n: CameraSource(n, e, self.root, self.options)
                for n, e in self.camera_entries.items()
            }
        return self._cameras

    @property
    def ego(self) -> Optional[EgoMotion]:
        if self._ego is None and self.ego_motion_path is not None:
            self._ego = EgoMotion(self.ego_motion_path, self.options)
        return self._ego

    def close(self) -> None:
        for lidar in (self._lidars or {}).values():
            lidar.close()
        for camera in (self._cameras or {}).values():
            camera.close()
        self._lidars = self._cameras = self._ego = None


def is_calibration_file(path: str) -> bool:
    """Whether a ``calibration.json`` describes a multi-lidar recording (lidars with extrinsics)."""
    if os.path.basename(path) != CALIBRATION_FILE_NAME:
        return False
    try:
        data = load_json_file(path)
    except Exception:
        return False
    lidars = data.get("lidars") if isinstance(data, dict) else None
    return (
        isinstance(lidars, dict)
        and len(lidars) > 0
        and all(isinstance(e, dict) and LIDAR_EXTRINSICS_KEY in e for e in lidars.values())
    )


def read_recording(calibration_path: str) -> Recording:
    """Parse a recording's ``calibration.json``; sensor data is opened when first used."""
    data = load_json_file(calibration_path)
    folder = os.path.dirname(os.path.abspath(calibration_path))
    root = os.path.dirname(folder) if os.path.basename(folder) == CALIBRATION_DIR_NAME else folder
    options = ImportOptions.from_json(data.get(OPTIONS_KEY))
    lidars = data["lidars"]
    cameras = data.get("cameras") or {}
    if not isinstance(cameras, dict):
        raise MultiLidarFormatError(f"{calibration_path}: 'cameras' must be an object")
    if options.reference_lidar is not None and options.reference_lidar not in lidars:
        raise MultiLidarFormatError(
            f"{OPTIONS_KEY}.reference_lidar '{options.reference_lidar}' is not a lidar"
        )
    for name in options.trusted_lidars or []:
        if name not in lidars:
            raise MultiLidarFormatError(f"{OPTIONS_KEY}.trusted_lidars: '{name}' is not a lidar")
    for name in options.colorize_cameras or []:
        if name not in cameras:
            raise MultiLidarFormatError(f"{OPTIONS_KEY}.colorize_cameras: '{name}' is not a camera")

    ego_path = data.get("ego_motion")
    if ego_path is not None:
        ego_path = os.path.normpath(os.path.join(root, ego_path))
        if not os.path.isfile(ego_path):
            raise MultiLidarFormatError(f"{calibration_path}: no ego motion file '{ego_path}'")
    else:
        ego_dir = os.path.join(root, EGO_MOTION_DIR_NAME)
        found = (
            list_files(ego_dir, list(EGO_MOTION_EXTENSIONS), ignore_valid_extensions_case=True)
            if os.path.isdir(ego_dir)
            else []
        )
        if len(found) > 1:
            raise MultiLidarFormatError(
                f"{ego_dir}: {len(found)} ego motion files; name one with 'ego_motion'"
            )
        ego_path = found[0] if found else None

    return Recording(
        name=os.path.basename(os.path.normpath(root)),
        root=root,
        calibration_path=calibration_path,
        options=options,
        lidar_entries=lidars,
        camera_entries=cameras,
        ego_motion_path=ego_path,
    )


def find_recordings(input_dir: str) -> List[str]:
    """Every ``calibration.json`` under ``input_dir`` that describes a multi-lidar recording."""
    found = []
    for root, _, files in os.walk(input_dir):
        if CALIBRATION_FILE_NAME in files:
            path = os.path.join(root, CALIBRATION_FILE_NAME)
            if is_calibration_file(path):
                found.append(path)
            else:
                logger.debug(f"'{path}' does not describe lidars with extrinsics, skipped")
    return sorted(found)
