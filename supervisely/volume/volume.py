# coding: utf-8
"""Functions for processing volumes"""


import io
import math
import os
import threading
import warnings
import zipfile
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pydicom
import SimpleITK as sitk
import stringcase
from trimesh import Trimesh

import supervisely.volume.nrrd_encoder as nrrd_encoder
from supervisely import logger
from supervisely.geometry.mask_3d import Mask3D
from supervisely.io.fs import get_file_ext, get_file_name, list_files_recursively
from supervisely.volume.stl_converter import matrix_from_nrrd_header

# Do NOT use directly for extension validation. Use is_valid_ext() /  has_valid_ext() below instead.
ALLOWED_VOLUME_EXTENSIONS = [".nrrd", ".dcm"]


# The extensions of the NIfTI files the platform stores and reads as they are.
NIFTI_EXTENSIONS = (".nii", ".nii.gz")

# The platform stores a DICOM series as one uncompressed ZIP of its files (see `write_dicom_series_archive`).
DICOM_SERIES_ARCHIVE_EXT = ".zip"


class UnsupportedVolumeFormat(Exception):
    """Raised when a volume file format is not supported by Supervisely."""

    pass


def get_extension(path: str):
    """
    Get extension for given path.

    :param path: Path to volume.
    :type path: str
    :returns: Path extension
    :rtype: str

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            path = "src/upload/folder/CTACardio.nrrd"
            ext = sly.volume.get_extension(path=path) # .nrrd
    """

    # magic.from_file("path", mime=True)
    # for nrrd:
    # application/octet-stream
    # for nifti(nii):
    # application/octet-stream
    # for dicom:
    # "application/dicom"

    ext = get_file_ext(path)
    if ext in ALLOWED_VOLUME_EXTENSIONS:
        return ext

    # case when dicom file does not have an extension
    import magic

    mime = magic.from_file(path, mime=True)
    if mime == "application/dicom":
        return ".dcm"
    return None


def is_valid_ext(ext: str) -> bool:
    """
    Checks if given extension is supported.

    :param ext: Volume file extension.
    :type ext: str
    :returns: True if extensions is in the list of supported extensions else False
    :rtype: bool

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            sly.volume.is_valid_ext(".nrrd")  # True
            sly.volume.is_valid_ext(".mp4") # False
    """

    if type(ext) is not str:
        return False

    return ext.lower() in ALLOWED_VOLUME_EXTENSIONS


def has_valid_ext(path: str) -> bool:
    """
    Checks if Volume file from given path has supported extension.

    :param path: Path to volume file.
    :type path: str
    :returns: True if Volume file has supported extension else False
    :rtype: bool

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            volume_path = "/home/admin/work/volumes/vol_01.nrrd"
            sly.volume.has_valid_ext(volume_path) # True
    """

    return is_valid_ext(get_extension(path))


def validate_format(path: str):
    """
    Raise error if Volume file from given path couldn't be read or file extension is not supported.

    :param path: Path to Volume file.
    :type path: str
    :raises :class:`~supervisely.volume.volume.UnsupportedVolumeFormat`: if Volume file from given path couldn't be read or file extension is not supported.
    :returns: None
    :rtype: None

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            volume_path = "/home/admin/work/volumes/vol_01.mp4"
            sly.volume.validate_format(volume_path)
            # File /home/admin/work/volumes/vol_01.mp4 has unsupported volume extension. Supported extensions: [".nrrd", ".dcm"].
    """

    if not has_valid_ext(path):
        raise UnsupportedVolumeFormat(
            f"File {path} has unsupported volume extension. Supported extensions: {ALLOWED_VOLUME_EXTENSIONS}"
        )


def is_valid_format(path: str) -> bool:
    """
    Checks if a given file has a supported format.

    :param path: Path to file.
    :type path: str
    :returns: True if file format in list of supported Volume formats, False - in otherwise
    :rtype: bool

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            sly.volume.is_valid_format("/volumes/dcm01.dcm")  # True
            sly.volume.is_valid_format("/volumes/nrrd.py")  # False
    """

    try:
        validate_format(path)
        return True
    except UnsupportedVolumeFormat:
        return False


def rescale_slope_intercept(value: float, slope: float, intercept: float) -> float:
    """
    Rescale intensity value using the given slope and intercept.

    :param value: The intensity value to be rescaled.
    :type value: float
    :param slope: The slope for rescaling.
    :type slope: float
    :param intercept: The intercept for rescaling.
    :type intercept: float
    :returns: The rescaled intensity value.
    :rtype: float

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            meta["intensity"]["min"] = sly.volume.volume.rescale_slope_intercept(
            meta["intensity"]["min"],
            meta["rescaleSlope"],
            meta["rescaleIntercept"],
            )
    """

    return value * slope + intercept


def normalize_volume_meta(meta: dict) -> dict:
    """
    Normalize volume metadata.

    :param meta: Metadata of the volume.
    :type meta: dict
    :returns: Normalized volume metadata.
    :rtype: dict

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            normalized_meta = sly.volume.volume.volume.normalize_volume_meta(volume_meta)

            print(normalized_meta)
            # Output:
            # {
            #     'ACS': 'RAS',
            #     'channelsCount': 1,
            #     'dimensionsIJK': {'x': 512, 'y': 512, 'z': 139},
            #     'directions': (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            #     'intensity': {'max': 3071.0, 'min': -3024.0},
            #     'origin': (-194.238403081894, -217.5384061336518, -347.7500000000001),
            #     'rescaleIntercept': 0,
            #     'rescaleSlope': 1,
            #     'spacing': (0.7617189884185793, 0.7617189884185793, 2.5),
            #     'windowCenter': 23.5,
            #     'windowWidth': 6095.0
            # }
    """

    meta["intensity"]["min"] = rescale_slope_intercept(
        meta["intensity"]["min"],
        meta["rescaleSlope"],
        meta["rescaleIntercept"],
    )

    meta["intensity"]["max"] = rescale_slope_intercept(
        meta["intensity"]["max"],
        meta["rescaleSlope"],
        meta["rescaleIntercept"],
    )

    if "windowWidth" not in meta:
        meta["windowWidth"] = meta["intensity"]["max"] - meta["intensity"]["min"]

    if "windowCenter" not in meta:
        meta["windowCenter"] = meta["intensity"]["min"] + meta["windowWidth"] / 2

    return meta


def read_dicom_serie_volume_np(paths: List[str], anonymize=True) -> Tuple[np.ndarray, dict]:
    """
    Read DICOM series volumes with given paths.

    :param paths: Paths to DICOM volume files.
    :type paths: List[str]
    :param anonymize: Specify whether to hide PatientID and PatientName fields.
    :type anonymize: bool
    :returns: Volume data in NumPy array format and dictionary with metadata
    :rtype: Tuple[np.ndarray, dict]

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            volume_path = ["/home/admin/work/volumes/vol_01.nrrd"]
            volume_np, meta = sly.volume.read_dicom_serie_volume_np(volume_path)
    """

    import SimpleITK as sitk

    sitk_volume, meta = read_dicom_serie_volume(paths, anonymize=anonymize)
    # for debug:
    # sitk.WriteImage(sitk_volume, "/work/output/sitk.nrrd", useCompression=False, compressionLevel=9)
    # with open("/work/output/test.nrrd", "wb") as file:
    #     file.write(b)
    with _ignore_numpy_shape_deprecation():
        volume_np = sitk.GetArrayFromImage(sitk_volume)
    volume_np = np.transpose(volume_np, (2, 1, 0))
    return volume_np, meta


_anonymize_tags = ["PatientID", "PatientName"]
_default_dicom_tags = [
    "SeriesInstanceUID",
    "Modality",
    "WindowCenter",
    "WindowWidth",
    "RescaleIntercept",
    "RescaleSlope",
    "PhotometricInterpretation",
]
_default_dicom_tags.extend(_anonymize_tags)

_photometricInterpretationRGB = set(
    [
        "RGB",
        "PALETTE COLOR",
        "YBR_FULL",
        "YBR_FULL_422",
        "YBR_PARTIAL_422",
        "YBR_PARTIAL_420",
        "YBR_RCT",
    ]
)


def read_dicom_tags(
    path: str,
    allowed_keys: Union[None, List[str]] = _default_dicom_tags,
    anonymize: bool = True,
):
    """
    Read DICOM tags from a DICOM file.

    :param path: Path to the DICOM file.
    :type path: str
    :param allowed_keys: List of allowed DICOM keywords to be extracted. Default is None, which means all keywords are allowed.
    :type allowed_keys: Union[None, List[str]], optional
    :param anonymize: Flag to indicate whether to anonymize certain tags or not.
    :type anonymize: bool, optional
    :returns: Dictionary containing the extracted DICOM tags.
    :rtype: dict

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            path = "src/upload/Dicom_files/nnn.dcm"
            dicom_tags = sly.volume.read_dicom_tags(path=path)
    """

    import SimpleITK as sitk

    reader = sitk.ImageFileReader()
    reader.SetFileName(path)
    reader.LoadPrivateTagsOn()
    reader.ReadImageInformation()

    vol_info = {}
    for k in reader.GetMetaDataKeys():
        v = reader.GetMetaData(k)
        tag = pydicom.tag.Tag(k.split("|")[0], k.split("|")[1])
        keyword = pydicom.datadict.keyword_for_tag(tag)
        if allowed_keys is not None and keyword not in allowed_keys:
            continue
        if anonymize is True and keyword in _anonymize_tags:
            v = "anonymized"
        keyword = stringcase.camelcase(keyword)
        vol_info[keyword] = v
        if keyword in [
            "windowCenter",
            "windowWidth",
            "rescaleIntercept",
            "rescaleSlope",
        ]:
            vol_info[keyword] = float(vol_info[keyword].split("\\")[0])
        elif keyword == "photometricInterpretation" and v in _photometricInterpretationRGB:
            vol_info["channelsCount"] = 3
    return vol_info


def encode(volume_np: np.ndarray, volume_meta: dict) -> bytes:
    """
    Encodes a volume from NumPy format into a NRRD format.

    :param volume_np: NumPy array representing the volume data.
    :type volume_np: np.ndarray
    :param volume_meta: Metadata of the volume.
    :type volume_meta: dict

    :returns: Encoded volume data in bytes.
    :rtype: bytes

    :Usage Example:

        .. code-block:: python

            import numpy as np
            import supervisely as sly

            volume_np = np.random.rand(256, 256, 256)
            volume_meta = {
            "ACS": "RAS",
            "channelsCount": 1,
            "dimensionsIJK": { "x": 512, "y": 512, "z": 139 },
            "directions": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            "intensity": { "max": 3071.0, "min": -3024.0 },
            "origin": (-194.238403081894, -217.5384061336518, -347.7500000000001),
            "rescaleIntercept": 0,
            "rescaleSlope": 1,
            "spacing": (0.7617189884185793, 0.7617189884185793, 2.5),
            "windowCenter": 23.5,
            "windowWidth": 6095.0
            }

            encoded_volume = sly.volume.encode(volume_np, volume_meta)
    """

    directions = np.array(volume_meta["directions"]).reshape(3, 3)
    directions *= volume_meta["spacing"]

    volume_bytes = nrrd_encoder.encode(
        volume_np,
        header={
            "encoding": "gzip",
            # "space": "left-posterior-superior",
            "space": "right-anterior-superior",
            "space directions": directions.T.tolist(),
            "space origin": volume_meta["origin"],
        },
        compression_level=1,
    )

    # with open("/work/output/test.nrrd", "wb") as file:
    #     file.write(volume_bytes)

    return volume_bytes


def inspect_dicom_series(root_dir: str, logging: bool = True) -> dict:
    """
    Search for DICOM series in the directory and its subdirectories.
    If several series with the same UID are found in the directory, then the series are numbered in the format: "series_uid_01", "series_uid_02", etc.

    :param root_dir: Directory path with volumes.
    :type root_dir: str
    :param logging: Specify whether to print logging messages.
    :type logging: bool
    :returns: Dictionary with DICOM volumes IDs and corresponding file names.
    :rtype: dict

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            path = "src/upload/Dicom_files/"
            series_infos = sly.volume.inspect_dicom_series(root_dir=path)
    """
    import SimpleITK as sitk

    found_series = {}
    for d in os.walk(root_dir):
        dir = d[0]
        reader = sitk.ImageSeriesReader()
        sitk.ProcessObject_SetGlobalWarningDisplay(False)
        series_found = reader.GetGDCMSeriesIDs(dir)
        sitk.ProcessObject_SetGlobalWarningDisplay(True)
        if logging:
            logger.info(f"Found {len(series_found)} series in directory {dir}")
        for serie in series_found:
            dicom_names = reader.GetGDCMSeriesFileNames(dir, serie)
            new_key = serie
            new_suffix = 1
            while new_key in found_series:
                new_key = "{}_{:02d}".format(serie, new_suffix)
                new_suffix += 1
            found_series[new_key] = dicom_names
    if logging:
        logger.info(f"Total {len(found_series)} series in directory {root_dir}")
    return found_series


_NUMPY_SETS_SHAPE_DEPRECATED = np.lib.NumpyVersion(np.__version__) >= "2.5.0.dev0"

# warnings.catch_warnings() swaps one process-wide filter list; overlapping calls of
# _ignore_numpy_shape_deprecation from several threads would restore each other's state
# and leave the filter installed. A forked child gets a fresh lock, not a held copy.
_NUMPY_SHAPE_WARNING_LOCK = threading.RLock()


def _reset_numpy_shape_warning_lock():
    global _NUMPY_SHAPE_WARNING_LOCK
    _NUMPY_SHAPE_WARNING_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_numpy_shape_warning_lock)


@contextmanager
def _ignore_numpy_shape_deprecation():
    """Silence NumPy 2.5's "Setting the shape on a NumPy array" DeprecationWarning.

    SimpleITK (sitk.GetArrayFromImage) and scikit-image (measure.marching_cubes) still set
    ndarray.shape internally. Scoped to the wrapped call and a no-op before NumPy 2.5.
    """
    if not _NUMPY_SETS_SHAPE_DEPRECATED:
        yield
        return
    with _NUMPY_SHAPE_WARNING_LOCK, warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Setting the shape on a NumPy array",
            category=DeprecationWarning,
        )
        yield


def _sitk_image_orient_ras(sitk_volume: sitk.Image) -> sitk.Image:
    import SimpleITK as sitk

    if sitk_volume.GetDimension() == 4 and sitk_volume.GetSize()[3] == 1:
        sitk_volume = sitk_volume[:, :, :, 0]

    sitk_volume = sitk.DICOMOrient(sitk_volume, "RAS")
    # RAS reorient image using filter
    # orientation_filter = sitk.DICOMOrientImageFilter()
    # orientation_filter.SetDesiredCoordinateOrientation("RAS")
    # sitk_volume = orientation_filter.Execute(sitk_volume)

    # https://discourse.itk.org/t/getdirection-and-getorigin-for-simpleitk-c-implementation/3472/8
    origin = list(sitk_volume.GetOrigin())
    directions = list(sitk_volume.GetDirection())
    origin[0] *= -1
    origin[1] *= -1
    directions[0] *= -1
    directions[1] *= -1
    directions[3] *= -1
    directions[4] *= -1
    directions[6] *= -1
    directions[7] *= -1
    sitk_volume.SetOrigin(origin)
    sitk_volume.SetDirection(directions)
    return sitk_volume


def read_dicom_serie_volume(paths: List[str], anonymize: bool = True) -> Tuple[sitk.Image, dict]:
    """
    Read DICOM series volumes with given paths.

    :param paths: Paths to DICOM volume files.
    :type paths: List[str]
    :param anonymize: Specify whether to hide PatientID and PatientName fields.
    :type anonymize: bool
    :returns: Volume data in SimpleITK.Image format and dictionary with metadata.
    :rtype: Tuple[SimpleITK.Image, dict]

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            paths = ["/home/admin/work/volumes/vol_01.nrrd"]
            sitk_volume, meta = sly.volume.read_dicom_serie_volume(paths)
    """

    import SimpleITK as sitk

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(paths)
    sitk_volume = reader.Execute()
    sitk_volume = _sitk_image_orient_ras(sitk_volume)
    dicom_tags = read_dicom_tags(paths[0], anonymize=anonymize)

    f_min_max = sitk.MinimumMaximumImageFilter()
    f_min_max.Execute(sitk_volume)
    meta = get_meta(
        sitk_volume.GetSize(),
        f_min_max.GetMinimum(),
        f_min_max.GetMaximum(),
        sitk_volume.GetSpacing(),
        sitk_volume.GetOrigin(),
        sitk_volume.GetDirection(),
        dicom_tags,
    )
    return sitk_volume, meta


def compose_ijk_2_world_mat(meta: dict) -> np.ndarray:
    """
    Transform 4x4 matrix from voxels to world coordinates.

    :param meta: Volume metadata.
    :type meta: dict

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            mat = sly.volume.volume.compose_ijk_2_world_mat(volume_meta)

            # Output:
            # [
            #     [   0.76171899    0.            0.         -194.23840308]
            #     [   0.            0.76171899    0.         -217.53840613]
            #     [   0.            0.            2.5        -347.75      ]
            #     [   0.            0.            0.            1.        ]
            # ]
    """

    try:
        spacing = meta["spacing"]
        origin = meta["origin"]
        directions = meta["directions"]
    except KeyError as e:
        raise IOError(
            f"Need the meta '{e}'' field to determine the mapping from voxels to world coordinates."
        )

    mat = np.eye(4)
    mat[:3, :3] = (np.array(directions).reshape(3, 3) * spacing).T
    mat[:3, 3] = origin
    return mat


def world_2_ijk_mat(ijk_2_world) -> np.ndarray:
    """
    Transform 4x4 matrix from world to voxels coordinates.

    :param ijk_2_world: 4x4 matrix.
    :type ijk_2_world: np.ndarray

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            mat = sly.volume.volume.world_2_ijk_mat(world_mat)

            # Output:
            # [
            #     [  1.3128201    0.           0.         255.00008013]
            #     [  0.           1.3128201    0.         285.58879251]
            #     [  0.           0.           0.4        139.1       ]
            #     [  0.           0.           0.           1.        ]
            # ]
    """

    return np.linalg.inv(ijk_2_world)


def get_meta(
    sitk_shape: tuple,
    min_intensity: float,
    max_intensity: float,
    spacing: tuple,
    origin: tuple,
    directions: tuple,
    dicom_tags: dict = {},
) -> dict:
    """
    Get normalized meta-data for a volume.

    :param sitk_shape: Tuple representing the shape of the volume in (x, y, z) dimensions.
    :type sitk_shape: tuple
    :param min_intensity: Minimum intensity value in the volume.
    :type min_intensity: float
    :param max_intensity: Maximum intensity value in the volume.
    :type max_intensity: float
    :param spacing: Tuple representing the spacing between voxels in (x, y, z) dimensions.
    :type spacing: tuple
    :param origin: Tuple representing the origin of the volume in (x, y, z) dimensions.
    :type origin: tuple
    :param directions: Tuple representing the direction matrix of the volume.
    :type directions: tuple
    :param dicom_tags: Dictionary containing additional DICOM tags for the volume meta-data.
    :type dicom_tags: dict, optional
    :returns: Dictionary containing the normalized meta-data for the volume.
    :rtype: dict

    :Usage Example:

        .. code-block:: python

            import SimpleITK as sitk
            import supervisely as sly

            path = "/home/admin/work/volumes/vol_01.nrrd"

            reader = sitk.ImageSeriesReader()
            reader.SetFileNames(path)
            sitk_volume = reader.Execute()
            sitk_volume = _sitk_image_orient_ras(sitk_volume)
            dicom_tags = read_dicom_tags(paths[0], anonymize=anonymize)

            f_min_max = sitk.MinimumMaximumImageFilter()
            f_min_max.Execute(sitk_volume)
            meta = get_meta(
            sitk_volume.GetSize(),
            f_min_max.GetMinimum(),
            f_min_max.GetMaximum(),
            sitk_volume.GetSpacing(),
            sitk_volume.GetOrigin(),
            sitk_volume.GetDirection(),
            dicom_tags,
            )
    """

    # x = 1 - sagittal
    # y = 1 - coronal
    # z = 1 - axial
    volume_meta = normalize_volume_meta(
        {
            **dicom_tags,
            "channelsCount": 1,
            "rescaleSlope": 1,
            "rescaleIntercept": 0,
            "intensity": {
                "min": min_intensity,
                "max": max_intensity,
            },
            "dimensionsIJK": {
                "x": sitk_shape[0],
                "y": sitk_shape[1],
                "z": sitk_shape[2],
            },
            "ACS": "RAS",
            # instead of IJK2WorldMatrix field
            "spacing": spacing,
            "origin": origin,
            "directions": directions,
        }
    )
    return volume_meta


def inspect_nrrd_series(root_dir: str, logging: bool = True) -> List[str]:
    """
    Inspect a directory for NRRD series by recursively listing files with the ".nrrd" extension and returns a list of NRRD file paths found in the directory.

    :param root_dir: Directory to inspect for NRRD series.
    :type root_dir: str
    :param logging: Specify whether to print logging messages.
    :type logging: bool
    :returns: List of NRRD file paths found in the given directory.
    :rtype: List[str]

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            path = "/home/admin/work/volumes/"
            nrrd_paths = sly.volume.inspect_nrrd_series(root_dir=path)
    """

    nrrd_paths = list_files_recursively(root_dir, [".nrrd"])
    if logging:
        logger.info(f"Total {len(nrrd_paths)} NRRD series in directory {root_dir}")
    return nrrd_paths


def read_nrrd_serie_volume(path: str) -> Tuple[sitk.Image, dict]:
    """
    Read NRRD volume with given path.

    :param path: Path to NRRD volume files.
    :type path: List[str]
    :returns: Volume data in SimpleITK.Image format and dictionary with metadata.
    :rtype: Tuple[SimpleITK.Image, dict]

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            path = "/home/admin/work/volumes/vol_01.nrrd"
            sitk_volume, meta = sly.volume.read_nrrd_serie_volume(path)
    """

    import SimpleITK as sitk

    # find custom NRRD loader in gitlab supervisely_py/-/blob/feature/import-volumes/plugins/import/volumes/src/loaders/nrrd.py
    reader = sitk.ImageFileReader()
    # reader.SetImageIO("NrrdImageIO")
    reader.SetFileName(path)
    sitk_volume = reader.Execute()

    sitk_volume = _sitk_image_orient_ras(sitk_volume)
    f_min_max = sitk.MinimumMaximumImageFilter()
    f_min_max.Execute(sitk_volume)
    meta = get_meta(
        sitk_volume.GetSize(),
        f_min_max.GetMinimum(),
        f_min_max.GetMaximum(),
        sitk_volume.GetSpacing(),
        sitk_volume.GetOrigin(),
        sitk_volume.GetDirection(),
        {},
    )
    return sitk_volume, meta


def read_nrrd_serie_volume_np(paths: str) -> Tuple[np.ndarray, dict]:
    """
    Read NRRD volume with given path.

    :param paths: Path to NRRD volume file.
    :type paths: str
    :returns: Volume data in NumPy array format and dictionary with metadata.
    :rtype: Tuple[np.ndarray, dict]

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            path = "/home/admin/work/volumes/vol_01.nrrd"
            np_volume, meta = sly.volume.read_nrrd_serie_volume_np(path)
    """

    import SimpleITK as sitk

    sitk_volume, meta = read_nrrd_serie_volume(paths)
    with _ignore_numpy_shape_deprecation():
        volume_np = sitk.GetArrayFromImage(sitk_volume)
    volume_np = np.transpose(volume_np, (2, 1, 0))
    return volume_np, meta


def convert_nifti_to_nrrd(path: str) -> Tuple[np.ndarray, dict]:
    """Convert NIFTI volume to NRRD format.
    Volume automatically reordered to RAS orientation as closest to canonical.

    :param path: Path to NIFTI volume file.
    :type path: str
    :returns: Volume data in NumPy array format and dictionary with metadata (NRRD header).
    :rtype: Tuple[np.ndarray, dict]

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            path = "/home/admin/work/volumes/vol_01.nii"
            data, header = sly.volume.convert_nifti_to_nrrd(path)
    """

    import nibabel as nib  # pylint: disable=import-error

    nifti = nib.load(path)
    reordered_to_ras_nifti = nib.as_closest_canonical(nifti)
    data = reordered_to_ras_nifti.get_fdata()
    affine = reordered_to_ras_nifti.affine
    orientation = nib.aff2axcodes(affine)
    header = {
        "space": "".join(orientation),
        "space directions": affine.tolist(),
        "sizes": data.shape,
        "type": str(data.dtype),
        "dimension": len(data.shape),
    }
    return data, header


def convert_3d_nifti_to_nrrd(path: str) -> Tuple[np.ndarray, dict]:
    """Convert 3D NIFTI volume to NRRD format.
    Volume automatically reordered to RAS orientation as closest to canonical.

    :param path: Path to NIFTI volume file.
    :type path: str
    :returns: Volume data in NumPy array format and dictionary with metadata (NRRD header).
    :rtype: Tuple[np.ndarray, dict]

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            path = "/home/admin/work/volumes/vol_01.nii"
            data, header = sly.volume.convert_nifti_to_nrrd(path)
    """
    import SimpleITK as sitk

    nifti_image = sitk.ReadImage(path)
    nifti_image = _sitk_image_orient_ras(nifti_image)
    with _ignore_numpy_shape_deprecation():
        data = sitk.GetArrayFromImage(nifti_image)
    data = np.transpose(data, (2, 1, 0))

    direction = np.array(nifti_image.GetDirection()).reshape(3, 3)
    spacing = np.array(nifti_image.GetSpacing())
    origin = np.array(nifti_image.GetOrigin())

    space_directions = (direction.T * spacing[:, None]).tolist()

    header = {
        "dimension": 3,
        "space": "right-anterior-superior",
        "sizes": list(data.shape),
        "space directions": space_directions,
        "endian": "little",
        "encoding": "gzip",
        "space origin": origin,
    }
    return data, header


def is_nifti_file(path: str) -> bool:
    """Check if the file is a NIFTI file.

    :param filepath: Path to the file.
    :type filepath: str
    :returns: True if the file is a NIFTI file, False otherwise.
    :rtype: bool
    """
    try:
        import nibabel as nib
    except ImportError:
        raise ImportError(
            "No module named nibabel. Please make sure that module is installed from pip and try again."
        )

    try:
        nib.load(path)
        return True
    except nib.filebasedimages.ImageFileError:
        return False


def convert_3d_geometry_to_mesh(
    geometry: Mask3D,
    spacing: tuple = (1.0, 1.0, 1.0),
    level: float = 0.5,
    apply_decimation: bool = False,
    decimation_fraction: float = 0.5,
    volume_meta: Optional[dict] = None,
) -> Trimesh:
    """
    Converts a 3D geometry (Mask3D) to a Trimesh mesh.

    :param geometry: The 3D geometry to convert.
    :type geometry: supervisely.geometry.mask_3d.:class:`~supervisely.geometry.mask_3d.Mask3D`
    :param spacing: Voxel spacing in (x, y, z).
    :type spacing: tuple
    :param level: Isosurface value for marching cubes. Default is 0.5.
    :type level: float
    :param apply_decimation: Whether to simplify the mesh. Default is False.
    :type apply_decimation: bool
    :param decimation_fraction: Fraction of faces to keep if decimation is applied. Default is 0.5.
    :type decimation_fraction: float
    :param volume_meta: Metadata of the volume. Used for mesh alignment if geometry lacks specific fields. Default is None.
    :type volume_meta: dict, optional
    :returns: The resulting Trimesh mesh.
    :rtype: trimesh.Trimesh

    :Usage Example:

        .. code-block:: python

            volume_header = nrrd.read_header("path/to/volume.nrrd")
            mask3d = Mask3D.create_from_file("path/to/mask3d")
            mesh = convert_3d_geometry_to_mesh(mask3d, spacing=(1.0, 1.0, 1.0), level=0.7, apply_decimation=True, volume_meta=volume_header)
    """
    from skimage import measure

    if volume_meta is None:
        volume_meta = {}

    space_directions = geometry.space_directions or volume_meta.get("space directions")
    space_origin = geometry.space_origin or volume_meta.get("space origin")

    with _ignore_numpy_shape_deprecation():
        verts, faces, normals, _ = measure.marching_cubes(
            geometry.data, level=level, spacing=spacing
        )
    mesh = Trimesh(vertices=verts, faces=faces, vertex_normals=normals, process=False)

    if apply_decimation and 0 < decimation_fraction < 1:
        mesh = mesh.simplify_quadric_decimation(int(len(mesh.faces) * decimation_fraction))

    if space_directions is not None and space_origin is not None:
        header = {
            "space directions": space_directions,
            "space origin": space_origin,
        }
        align_mesh_to_volume(mesh, header)

    # flip x and y axes to match initial mask orientation
    mesh.apply_transform(np.diag([-1, -1, 1, 1]))

    mesh.fix_normals()

    return mesh


def export_3d_as_mesh(geometry: Mask3D, output_path: str, **kwargs):
    """
    Exports the 3D mesh representation of the object to a file in either STL or OBJ format.

    :param geometry: The 3D geometry to be exported.
    :type geometry: supervisely.geometry.mask_3d.:class:`~supervisely.geometry.mask_3d.Mask3D`
    :param output_path: The path to the output file. Must have a ".stl" or ".obj" extension.
    :type output_path: str
    :param kwargs: Additional keyword arguments for mesh generation. Supported keys:
        - spacing (tuple): Voxel spacing in (x, y, z). By default the value will be taken from geometry meta.
        - level (float): Isosurface value for marching cubes. Default is 0.5.
        - apply_decimation (bool): Whether to simplify the mesh. Default is False.
        - decimation_fraction (float): Fraction of faces to keep if decimation is applied. Default is 0.5.
        - volume_meta (dict): Metadata of the volume. Used for mesh alignment if geometry lacks specific fields. Default is None.
    :returns: None

    :Usage Example:

        .. code-block:: python

            mask3d_path = "path/to/mask3d"
            mask3d = Mask3D.create_from_file(mask3d_path)

            mask3d.export_3d_as_mesh(mask3d, "output.stl", spacing=(1.0, 1.0, 1.0), level=0.7, apply_decimation=True)
    """

    if get_file_ext(output_path).lower() not in [".stl", ".obj"]:
        raise ValueError('File extension must be either ".stl" or ".obj"')

    mesh = convert_3d_geometry_to_mesh(geometry, **kwargs)
    mesh.export(output_path)


def align_mesh_to_volume(mesh: Trimesh, volume_header: dict) -> None:
    """
    Transforms the given mesh in-place using spatial information from an NRRD header.
    The mesh will be tranformed to match the coordinate system defined in the header.

    :param mesh: The mesh object to be transformed. The transformation is applied in-place.
    :type mesh: Trimesh
    :param volume_header: The NRRD header containing spatial metadata, including "space directions",
        "space origin", and "space". Field "space" should be in the format of
        "right-anterior-superior", "left-anterior-superior", etc.
    :type volume_header: dict
    :returns: None
    :rtype: None
    """
    from supervisely.geometry.constants import SPACE_ORIGIN
    from supervisely.geometry.mask_3d import PointVolume

    if isinstance(volume_header["space origin"], PointVolume):
        volume_header["space origin"] = volume_header["space origin"].to_json()[SPACE_ORIGIN]
    transform_mat = matrix_from_nrrd_header(volume_header)
    mesh.apply_transform(transform_mat)


def is_nifti_path(path: str) -> bool:
    """Whether the path names a single-file NIfTI volume (``.nii`` or ``.nii.gz``) the platform stores as it is.

    :param path: Path or name of a file.
    :type path: str
    :returns: True for ``.nii`` and ``.nii.gz`` (any case).
    :rtype: bool
    """

    return str(path).lower().endswith(NIFTI_EXTENSIONS)


def is_native_volume_path(path: str) -> bool:
    """Whether the path names a volume the platform stores as it is: a NIfTI file or a DICOM series in one ZIP.

    :param path: Path or name of a file.
    :type path: str
    :returns: True for ``.nii``, ``.nii.gz`` and ``.zip`` (any case).
    :rtype: bool
    """

    return is_nifti_path(path) or str(path).lower().endswith(DICOM_SERIES_ARCHIVE_EXT)


def read_dicom_series_archive_meta(path: str) -> dict:
    """The volume meta of a DICOM series stored in a ZIP (what ``VolumeApi.download_path`` gives for a series).

    :param path: Path to the ZIP.
    :type path: str
    :returns: Meta of the volume the series makes.
    :rtype: dict
    """

    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if not name.endswith("/")]
            archive.extractall(directory, names)
        meta, _ = read_dicom_series_meta([os.path.join(directory, name) for name in names], anonymize=False)
    return meta


def _finite(value) -> Optional[float]:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _meta_from_grid(
    dims: Tuple[int, int, int],
    ijk_to_world: np.ndarray,
    min_intensity: float,
    max_intensity: float,
    rescale_slope: float,
    rescale_intercept: float,
    window: Optional[Tuple[float, float]] = None,
    dicom_tags: Optional[dict] = None,
) -> dict:
    """The meta of a volume stored as it is: its own grid (``ijk_to_world``, voxel to patient RAS in mm, row-major in the
    meta) with the intensity range in stored values (rescaled here), as the platform's volume meta wants it."""

    columns = ijk_to_world[:3, :3]
    spacing = np.linalg.norm(columns, axis=0)
    safe = np.where(spacing > 0, spacing, 1.0)
    meta = {
        **(dicom_tags or {}),
        "channelsCount": 1,
        "rescaleSlope": rescale_slope,
        "rescaleIntercept": rescale_intercept,
        "intensity": {"min": float(min_intensity), "max": float(max_intensity)},
        "dimensionsIJK": {"x": int(dims[0]), "y": int(dims[1]), "z": int(dims[2])},
        "ACS": "RAS",
        "IJK2WorldMatrix": [float(v) for v in ijk_to_world.reshape(16)],
        # The matrix's parts, for readers of the meta that compose it themselves: one unit vector per grid axis.
        "spacing": tuple(float(v) for v in spacing),
        "origin": tuple(float(v) for v in ijk_to_world[:3, 3]),
        "directions": tuple(float(v) for v in (columns / safe).T.reshape(9)),
    }
    if window is not None:
        meta["windowCenter"], meta["windowWidth"] = window
    return normalize_volume_meta(meta)


def nifti_ijk_to_world(image) -> np.ndarray:
    """Voxel (i, j, k) to patient space (RAS, mm) of a NIfTI image as the platform places it: the sform when its code is
    set, else the qform, else the pixel dimensions from the origin; the spatial unit scales it to millimetres.

    :param image: Image loaded with nibabel.
    :type image: nibabel.Nifti1Image
    :returns: 4 x 4 matrix.
    :rtype: np.ndarray
    """

    header = image.header
    affine, code = header.get_sform(coded=True)
    if not code:
        affine, code = header.get_qform(coded=True)
    if not code:
        affine = np.diag([*header.get_zooms()[:3], 1.0])
    unit = header.get_xyzt_units()[0]
    millimeters = {"meter": 1000.0, "micron": 0.001}.get(unit, 1.0)
    affine = np.array(affine, dtype=np.float64)
    affine[:3] *= millimeters
    return affine


def read_nifti_volume(path: str):
    """Opens a NIfTI file for the platform: the image (data not yet read), the first frame's grid and the volume's meta.

    The platform stores the file as it is and reads it itself, so the grid is the file's own, not reoriented: voxel
    (i, j, k) of the meta's ``dimensionsIJK`` and ``IJK2WorldMatrix`` is voxel (i, j, k) of the file.

    :param path: Path to a single-file ``.nii`` or ``.nii.gz``.
    :type path: str
    :returns: The image and the meta.
    :rtype: Tuple[nibabel.Nifti1Image, dict]
    """

    try:
        import nibabel as nib
    except ImportError:
        raise ImportError(
            "No module named nibabel. Please make sure that module is installed from pip and try again."
        )

    image = nib.load(path)
    if len(image.shape) < 3:
        raise UnsupportedVolumeFormat(f"File {path} is a NIfTI image of {len(image.shape)} dimensions, not a volume")
    if len(image.shape) > 3 and any(n > 1 for n in image.shape[3:]):
        logger.warning(f"{path} holds {image.shape[3:]} frames: the first one is the volume")

    stored = np.asanyarray(image.dataobj.get_unscaled())[(slice(None),) * 3 + (0,) * (len(image.shape) - 3)]
    if np.iscomplexobj(stored) or stored.dtype.names:
        raise UnsupportedVolumeFormat(f"File {path} holds complex or colour voxels, not one value per voxel")
    slope, intercept = _finite(image.dataobj.slope), _finite(image.dataobj.inter)
    if not slope:
        slope, intercept = 1.0, 0.0
    low, high = _finite(image.header["cal_min"]), _finite(image.header["cal_max"])
    window = ((low + high) / 2, high - low) if low is not None and high is not None and high > low else None
    meta = _meta_from_grid(
        image.shape[:3],
        nifti_ijk_to_world(image),
        np.nanmin(stored),
        np.nanmax(stored),
        slope,
        intercept or 0.0,
        window,
    )
    return image, meta


def read_nifti_volume_meta(path: str) -> dict:
    """Meta of a NIfTI file as the platform stores it (see :func:`read_nifti_volume`)."""

    return read_nifti_volume(path)[1]


def nifti_grid_header(meta: dict) -> dict:
    """A NRRD header of the grid of a volume stored as it is (a NIfTI file, a DICOM series): what a 3D mask drawn on
    that grid carries (``Mask3D(volume_header=...)``), so that it sits on the volume's voxels.

    :param meta: Meta of the volume (:func:`read_nifti_volume_meta`, :func:`read_dicom_series_meta`, or the one the
        platform lists).
    :type meta: dict
    :returns: NRRD header fields.
    :rtype: dict
    """

    matrix = np.array(meta["IJK2WorldMatrix"], dtype=np.float64).reshape(4, 4)
    dims = meta["dimensionsIJK"]
    return {
        "dimension": 3,
        "space": "right-anterior-superior",
        "sizes": [dims["x"], dims["y"], dims["z"]],
        "space directions": matrix[:3, :3].T.tolist(),
        "endian": "little",
        "encoding": "gzip",
        "space origin": matrix[:3, 3].tolist(),
    }


def _item(dataset, sequence: str, frame: int):
    """The first item of a functional group sequence of the frame (per frame, else shared), or None."""

    for group, index in (("PerFrameFunctionalGroupsSequence", frame), ("SharedFunctionalGroupsSequence", 0)):
        groups = dataset.get(group)
        if groups is None or index >= len(groups):
            continue
        items = groups[index].get(sequence)
        if items is not None and len(items):
            return items[0]
    return None


def _dicom_planes(dataset) -> List[dict]:
    """The image planes of one DICOM file: one per frame, with their position, orientation and pixel spacing (LPS, mm)."""

    frames = max(int(getattr(dataset, "NumberOfFrames", 1) or 1), 1)
    planes = []
    for frame in range(frames):
        values = {}
        for name, sequence, field in (
            ("position", "PlanePositionSequence", "ImagePositionPatient"),
            ("orientation", "PlaneOrientationSequence", "ImageOrientationPatient"),
            ("spacing", "PixelMeasuresSequence", "PixelSpacing"),
        ):
            item = _item(dataset, sequence, frame)
            source = item if item is not None and field in item else dataset
            values[name] = source.get(field)
        spacing = values["spacing"] if values["spacing"] is not None else dataset.get("ImagerPixelSpacing")
        if values["position"] is None or values["orientation"] is None:
            raise UnsupportedVolumeFormat("a DICOM file without Image Position (Patient) or Image Orientation (Patient)")
        planes.append(
            {
                "frame": frame,
                "position": np.array([float(v) for v in values["position"]]),
                "orientation": np.array([float(v) for v in values["orientation"]]),
                "spacing": [float(v) for v in spacing] if spacing is not None and len(spacing) == 2 else [1.0, 1.0],
            }
        )
    return planes


def read_dicom_series_meta(paths: List[str], anonymize: bool = True) -> Tuple[dict, List[int]]:
    """Meta of a DICOM series as the platform stores it: the series' files themselves, read by the platform as they
    are, so the grid is theirs, not reoriented: voxel columns, rows and slices (slices ordered by position along the
    series' normal), in patient space (RAS, mm).

    :param paths: Paths to the files of one series.
    :type paths: List[str]
    :param anonymize: Whether PatientID and PatientName are hidden in the meta.
    :type anonymize: bool
    :returns: The meta, and the indices of ``paths`` in slice order.
    :rtype: Tuple[dict, List[int]]
    :raises UnsupportedVolumeFormat: for a series that is not one volume (mixed geometry, colour, a slice position
        twice, slices off one line).
    """

    datasets = [pydicom.dcmread(path, stop_before_pixels=True, force=True) for path in paths]
    entries = []  # (file index, plane)
    for index, dataset in enumerate(datasets):
        for plane in _dicom_planes(dataset):
            entries.append((index, plane))
    if not entries:
        raise UnsupportedVolumeFormat("a DICOM series without images")

    first = datasets[0]
    for dataset in datasets:
        if (dataset.Rows, dataset.Columns, dataset.BitsAllocated, dataset.PixelRepresentation) != (
            first.Rows,
            first.Columns,
            first.BitsAllocated,
            first.PixelRepresentation,
        ):
            raise UnsupportedVolumeFormat("DICOM images of different sizes or pixel formats in one series")
        if int(getattr(dataset, "SamplesPerPixel", 1)) != 1:
            raise UnsupportedVolumeFormat("colour DICOM images")

    reference = entries[0][1]
    row, column = (
        reference["orientation"][:3] / np.linalg.norm(reference["orientation"][:3]),
        reference["orientation"][3:] / np.linalg.norm(reference["orientation"][3:]),
    )
    normal = np.cross(row, column)
    for _, plane in entries:
        other_row = plane["orientation"][:3] / np.linalg.norm(plane["orientation"][:3])
        other_column = plane["orientation"][3:] / np.linalg.norm(plane["orientation"][3:])
        if (
            np.linalg.norm(other_row - row) > 1e-4
            or np.linalg.norm(other_column - column) > 1e-4
            or any(abs(plane["spacing"][a] - reference["spacing"][a]) > 1e-4 * reference["spacing"][a] for a in (0, 1))
        ):
            raise UnsupportedVolumeFormat("DICOM slices of different orientations or pixel spacings")

    entries.sort(key=lambda entry: float(np.dot(normal, entry[1]["position"])))
    distances = [float(np.dot(normal, plane["position"])) for _, plane in entries]
    if any(b - a < 1e-4 for a, b in zip(distances, distances[1:])):
        raise UnsupportedVolumeFormat("several DICOM images at one slice position")

    origin = entries[0][1]["position"]
    if len(entries) > 1:
        span = entries[-1][1]["position"] - origin
        step = span / (len(entries) - 1)
        direction = span / np.linalg.norm(span)
        gap = np.linalg.norm(step)
        for _, plane in entries:
            offset = plane["position"] - origin
            if np.linalg.norm(offset - direction * np.dot(offset, direction)) > max(0.01 * gap, 1e-3):
                raise UnsupportedVolumeFormat("DICOM slice positions are not on one line")
    else:
        depth = _finite(getattr(first, "SpacingBetweenSlices", None)) or _finite(getattr(first, "SliceThickness", None)) or 1.0
        step = normal * depth

    # LPS to RAS: the x and y of every vector change sign.
    flip = np.array([-1.0, -1.0, 1.0])
    ijk_to_world = np.eye(4)
    ijk_to_world[:3, 0] = row * reference["spacing"][1] * flip
    ijk_to_world[:3, 1] = column * reference["spacing"][0] * flip
    ijk_to_world[:3, 2] = step * flip
    ijk_to_world[:3, 3] = origin * flip

    slopes = set()
    low, high = math.inf, -math.inf
    ranges = []
    for path_index in sorted({index for index, _ in entries}):
        dataset = datasets[path_index]
        slope = _finite(getattr(dataset, "RescaleSlope", 1.0)) or 1.0
        intercept = _finite(getattr(dataset, "RescaleIntercept", 0.0)) or 0.0
        slopes.add((slope, intercept))
        try:
            pixels = pydicom.dcmread(paths[path_index], force=True).pixel_array
            ranges.append((slope, intercept, float(pixels.min()), float(pixels.max())))
        except Exception as error:  # noqa: BLE001 - a codec this machine lacks: the declared range stands in
            bits = int(getattr(dataset, "BitsStored", dataset.BitsAllocated))
            if int(dataset.PixelRepresentation) == 1:
                ranges.append((slope, intercept, -(2.0 ** (bits - 1)), 2.0 ** (bits - 1) - 1))
            else:
                ranges.append((slope, intercept, 0.0, 2.0**bits - 1))
            logger.debug(f"The pixels of {paths[path_index]} were not read, its declared range is used: {error}")
    if len(slopes) == 1:
        (slope, intercept), = slopes
        low = min(r[2] for r in ranges)
        high = max(r[3] for r in ranges)
    else:
        # Slices that rescale differently: the platform stores the rescaled values themselves.
        slope, intercept = 1.0, 0.0
        low = min(min(r[2] * r[0] + r[1], r[3] * r[0] + r[1]) for r in ranges)
        high = max(max(r[2] * r[0] + r[1], r[3] * r[0] + r[1]) for r in ranges)
        low, high = (low - intercept) / slope, (high - intercept) / slope

    window = None
    center, width = _finite(_first_value(first.get("WindowCenter"))), _finite(_first_value(first.get("WindowWidth")))
    if center is not None and width:
        window = (center, width)
    tags = {}
    for keyword in ("SeriesInstanceUID", "Modality", "PhotometricInterpretation"):
        if keyword in first:
            tags[stringcase.camelcase(keyword)] = str(first.get(keyword))
    for keyword in ("PatientID", "PatientName"):
        if keyword in first:
            tags[stringcase.camelcase(keyword)] = "anonymized" if anonymize else str(first.get(keyword))
    meta = _meta_from_grid(
        (int(first.Columns), int(first.Rows), len(entries)),
        ijk_to_world,
        low,
        high,
        slope,
        intercept,
        window,
        tags,
    )
    order = [index for index, _ in entries]
    seen = set()
    return meta, [i for i in order if not (i in seen or seen.add(i))]


def _first_value(value):
    try:
        return value[0] if not isinstance(value, (str, bytes)) and hasattr(value, "__len__") else value
    except (IndexError, TypeError):
        return None


_ANONYMIZED = "anonymized"


def _dicom_member(path: str, anonymize: bool) -> bytes:
    """A DICOM file's bytes for the archive: the file itself; with ``anonymize`` its PatientID and PatientName hidden,
    the pixel data untouched. A file without the 128-byte preamble is written with one (the first member of the
    archive is how the platform recognises a series)."""

    with open(path, "rb") as file:
        data = file.read()
    has_preamble = data[128:132] == b"DICM"
    if has_preamble and not anonymize:
        return data

    dataset = pydicom.dcmread(io.BytesIO(data), force=True)
    if anonymize:
        for keyword in _anonymize_tags:
            if keyword in dataset:
                setattr(dataset, keyword, _ANONYMIZED)
    out = io.BytesIO()
    try:
        dataset.save_as(out, enforce_file_format=True)
    except TypeError:  # pydicom 2
        dataset.save_as(out, write_like_original=False)
    return out.getvalue()


def write_dicom_series_archive(paths: List[str], archive_path: str, anonymize: bool = True) -> str:
    """Writes the files of one DICOM series, as they are, into one uncompressed ZIP: how the platform stores a series.
    Every member is stored (not compressed) with its size in its header, and the first is a DICOM file.

    :param paths: Paths to the files of one series.
    :type paths: List[str]
    :param archive_path: Path of the ZIP to write.
    :type archive_path: str
    :param anonymize: Whether PatientID and PatientName are hidden in the files.
    :type anonymize: bool
    :returns: ``archive_path``.
    :rtype: str
    """

    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for index, path in enumerate(paths):
            archive.writestr(zipfile.ZipInfo(f"{index:06d}.dcm"), _dicom_member(path, anonymize), zipfile.ZIP_STORED)
    return archive_path
