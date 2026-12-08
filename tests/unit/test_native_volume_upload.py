"""NIfTI files and DICOM series are uploaded as they are: the meta is the grid of the file itself (not reordered), a series
goes in one uncompressed ZIP, masks of a NIfTI volume sit on its voxels."""

import io
import zipfile
from unittest.mock import MagicMock

import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

nib = pytest.importorskip("nibabel")

from supervisely.api.api import Api  # noqa: E402
from supervisely.api.volume.volume_api import VolumeApi  # noqa: E402
from supervisely.convert.volume.nii import nii_volume_helper as helper  # noqa: E402
from supervisely.volume import volume  # noqa: E402

DIMS = (5, 4, 3)


def _nifti(path, data, affine, qform=None, sform_code=1, unit=None, scl=None):
    image = nib.Nifti1Image(data, affine)
    if qform is not None:
        image.set_qform(qform, code=1)
        image.set_sform(None, code=0)
    else:
        image.set_sform(affine, code=sform_code)
    if unit:
        image.header.set_xyzt_units(unit)
    if scl:
        image.header.set_slope_inter(*scl)
    nib.save(image, str(path))
    return str(path)


def _voxels(dtype=np.int16):
    return (np.arange(np.prod(DIMS)).reshape(DIMS) - 20).astype(dtype)


def test_a_nifti_is_described_by_its_own_grid_not_a_reordered_one(tmp_path):
    # An LAS file (x runs right to left): the grid keeps the file's voxel order, the matrix holds the flip.
    affine = np.array([[-0.7, 0, 0, 10], [0, 0.8, 0, -20], [0, 0, 2.5, 5], [0, 0, 0, 1]])
    path = _nifti(tmp_path / "las.nii.gz", _voxels(), affine)
    meta = volume.read_nifti_volume_meta(path)

    assert meta["dimensionsIJK"] == {"x": 5, "y": 4, "z": 3}
    assert meta["ACS"] == "RAS"
    np.testing.assert_allclose(np.array(meta["IJK2WorldMatrix"]).reshape(4, 4), affine)
    assert meta["intensity"] == {"min": -20.0, "max": float(np.prod(DIMS) - 21)}
    assert meta["windowWidth"] == meta["intensity"]["max"] - meta["intensity"]["min"]
    np.testing.assert_allclose(meta["spacing"], (0.7, 0.8, 2.5))


def test_a_nifti_is_placed_by_the_qform_then_the_pixel_sizes_in_millimetres(tmp_path):
    qform = np.diag([2.0, 3.0, 4.0, 1.0])
    qform[:3, 3] = [1, 2, 3]
    path = _nifti(tmp_path / "q.nii", _voxels(), qform, qform=qform)
    np.testing.assert_allclose(np.array(volume.read_nifti_volume_meta(path)["IJK2WorldMatrix"]).reshape(4, 4), qform)

    path = _nifti(tmp_path / "none.nii", _voxels(), np.diag([2.0, 3.0, 4.0, 1.0]), sform_code=0)
    matrix = np.array(volume.read_nifti_volume_meta(path)["IJK2WorldMatrix"]).reshape(4, 4)
    np.testing.assert_allclose(matrix, np.diag([2.0, 3.0, 4.0, 1.0]))  # no code: the pixel sizes from the origin

    path = _nifti(tmp_path / "metres.nii", _voxels(), np.diag([0.002, 0.002, 0.003, 1.0]), unit="meter")
    np.testing.assert_allclose(volume.read_nifti_volume_meta(path)["spacing"], (2.0, 2.0, 3.0))


def test_a_nifti_scaling_is_the_rescale_of_the_volume_and_a_4d_file_is_its_first_frame(tmp_path):
    data = np.stack([_voxels(np.int16), _voxels(np.int16) + 1000], axis=-1)
    path = _nifti(tmp_path / "t.nii.gz", data, np.eye(4), scl=(2.0, 100.0))
    meta = volume.read_nifti_volume_meta(path)

    assert (meta["rescaleSlope"], meta["rescaleIntercept"]) == (2.0, 100.0)
    assert meta["dimensionsIJK"] == {"x": 5, "y": 4, "z": 3}
    # the intensity range is in the values the viewer shows: stored * slope + intercept, of the first frame only
    assert meta["intensity"] == {"min": -20 * 2.0 + 100.0, "max": (np.prod(DIMS) - 21) * 2.0 + 100.0}


def test_a_2d_nifti_is_not_a_volume(tmp_path):
    path = _nifti(tmp_path / "flat.nii", np.zeros((4, 4), dtype=np.int16), np.eye(4))
    with pytest.raises(volume.UnsupportedVolumeFormat):
        volume.read_nifti_volume_meta(path)


def test_the_masks_of_a_nifti_volume_are_on_its_voxels(tmp_path):
    affine = np.array([[-1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1]])
    image = _nifti(tmp_path / "v.nii.gz", _voxels(), affine)
    labels = np.zeros(DIMS, dtype=np.uint8)
    labels[0, 1, 2] = 3
    labels[4, 3, 0] = 3
    labels[2, 2, 2] = 7
    mask_path = _nifti(tmp_path / "labels.nii.gz", labels, affine)
    meta = volume.read_nifti_volume_meta(image)
    masks = {int(value): mask for mask, value in helper.get_annotation_from_nii(mask_path, meta)}

    assert sorted(masks) == [3, 7]
    assert masks[3].data.shape == DIMS and masks[3].data[0, 1, 2] and masks[3].data[4, 3, 0]
    assert masks[3].data.sum() == 2 and masks[7].data[2, 2, 2]

    small = _nifti(tmp_path / "small.nii.gz", np.ones((2, 2, 2), dtype=np.uint8), affine)
    with pytest.raises(ValueError, match="does not fit"):
        list(helper.get_annotation_from_nii(small, meta))


def _slice(index, z, *, rows=4, columns=6, patient="Jane Doe", slope=1.0, intercept=-1024.0, orientation=None):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = meta.MediaStorageSOPClassUID
    dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    dataset.SeriesInstanceUID = "1.2.3.4"
    dataset.Modality = "CT"
    dataset.PatientName = patient
    dataset.PatientID = "ID-1"
    dataset.Rows, dataset.Columns = rows, columns
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated, dataset.BitsStored, dataset.HighBit, dataset.PixelRepresentation = 16, 12, 11, 0
    dataset.ImagePositionPatient = [-10.0, -20.0, z]
    dataset.ImageOrientationPatient = orientation or [1, 0, 0, 0, 1, 0]
    dataset.PixelSpacing = [0.8, 0.7]
    dataset.SliceThickness = 2.5
    dataset.RescaleSlope, dataset.RescaleIntercept = slope, intercept
    dataset.InstanceNumber = index
    pixels = (np.arange(rows * columns, dtype=np.uint16).reshape(rows, columns) + 100 * index).astype(np.uint16)
    dataset.PixelData = pixels.tobytes()
    return dataset


def _series(tmp_path, zs=(0.0, 2.5, 5.0), **kwargs):
    paths = []
    for index, z in enumerate(zs):
        path = tmp_path / f"slice{index}.dcm"
        _slice(index, z, **kwargs).save_as(str(path), enforce_file_format=True)
        paths.append(str(path))
    return paths


def test_a_dicom_series_is_described_by_its_slices_in_position_order(tmp_path):
    paths = _series(tmp_path)
    shuffled = [paths[2], paths[0], paths[1]]
    meta, order = volume.read_dicom_series_meta(shuffled)

    assert [shuffled[i] for i in order] == paths
    assert meta["dimensionsIJK"] == {"x": 6, "y": 4, "z": 3}
    matrix = np.array(meta["IJK2WorldMatrix"]).reshape(4, 4)
    # LPS to RAS: columns run along the row direction (0.7 mm), rows along the column direction (0.8 mm), slices up
    np.testing.assert_allclose(matrix @ [1, 2, 1, 1], [10 - 0.7, 20 - 1.6, 2.5, 1])
    assert (meta["rescaleSlope"], meta["rescaleIntercept"]) == (1.0, -1024.0)
    assert meta["intensity"]["min"] == 0 - 1024.0 and meta["intensity"]["max"] == 223 - 1024.0
    assert meta["patientName"] == "anonymized" and meta["modality"] == "CT"


def test_a_dicom_series_that_is_not_one_volume_is_refused(tmp_path):
    with pytest.raises(volume.UnsupportedVolumeFormat, match="one slice position"):
        volume.read_dicom_series_meta(_series(tmp_path, zs=(0.0, 2.5, 2.5)))
    paths = _series(tmp_path)
    other = tmp_path / "other.dcm"
    _slice(9, 7.5, rows=5).save_as(str(other), enforce_file_format=True)
    with pytest.raises(volume.UnsupportedVolumeFormat, match="different sizes"):
        volume.read_dicom_series_meta(paths + [str(other)])


def test_a_series_goes_into_one_stored_zip_with_the_files_unchanged_but_anonymized(tmp_path):
    paths = _series(tmp_path, patient="Jane Doe")
    archive = volume.write_dicom_series_archive(paths, str(tmp_path / "series.zip"), anonymize=True)

    with zipfile.ZipFile(archive) as zipped:
        infos = zipped.infolist()
        assert [i.compress_type for i in infos] == [zipfile.ZIP_STORED] * 3
        assert [i.flag_bits & 0x08 for i in infos] == [0, 0, 0]
        first = zipped.read(infos[0])
        assert first[128:132] == b"DICM"
        for original, info in zip(paths, infos):
            stored = pydicom.dcmread(io.BytesIO(zipped.read(info)))
            source = pydicom.dcmread(original)
            assert (stored.PatientName, stored.PatientID) == ("anonymized", "anonymized")
            assert stored.PixelData == source.PixelData
            assert stored.ImagePositionPatient == source.ImagePositionPatient

    kept = volume.write_dicom_series_archive(paths, str(tmp_path / "kept.zip"), anonymize=False)
    with zipfile.ZipFile(kept) as zipped:
        assert zipped.read(zipped.infolist()[0]) == open(paths[0], "rb").read()


def _api():
    api = MagicMock()
    api.post.return_value.json.return_value = [{"id": 7, "name": "v.nii.gz"}]
    return api


def test_a_nifti_is_uploaded_by_its_bytes_with_the_meta_of_its_grid(tmp_path):
    path = _nifti(tmp_path / "v.nii.gz", _voxels(), np.eye(4))
    volumes = VolumeApi(_api())
    volumes.upload_hash = MagicMock(return_value="info")

    assert volumes.upload_nifti_path(3, "v.nii.gz", path, log_progress=False, extra_meta={"remote_path": "/a"}) == "info"

    (uploaded,) = volumes._api.image._upload_data_bulk.call_args.args[1]
    assert uploaded[0] == path
    dataset_id, name, file_hash, meta = volumes.upload_hash.call_args.args
    assert (dataset_id, name, file_hash) == (3, "v.nii.gz", uploaded[1])
    assert meta["dimensionsIJK"] == {"x": 5, "y": 4, "z": 3} and meta["remote_path"] == "/a"

    with pytest.raises(ValueError, match=r"\.nii"):
        volumes.upload_nifti_path(3, "v.nrrd", path, log_progress=False)


def test_a_server_that_does_not_take_the_file_says_so(tmp_path):
    path = _nifti(tmp_path / "v.nii", _voxels(), np.eye(4))
    volumes = VolumeApi(_api())
    volumes.upload_hash = MagicMock(side_effect=RuntimeError("The following volumes with hashes were not found"))

    with pytest.raises(RuntimeError, match="does not store NIfTI"):
        volumes.upload_nifti_path(3, "v.nii", path, log_progress=False)


def test_a_dicom_series_is_uploaded_as_one_zip_in_slice_order(tmp_path):
    paths = _series(tmp_path)
    volumes = VolumeApi(_api())
    uploaded = {}

    def keep(func, items):
        (item,) = list(items)
        with zipfile.ZipFile(item[0]) as zipped:
            uploaded["z"] = [pydicom.dcmread(io.BytesIO(zipped.read(i))).ImagePositionPatient[2] for i in zipped.infolist()]

    volumes._api.image._upload_data_bulk.side_effect = keep
    volumes.upload_hash = MagicMock(return_value="info")
    volumes.upload_dicom_serie_paths(3, "s.zip", [paths[2], paths[0], paths[1]], log_progress=False)

    assert uploaded["z"] == [0.0, 2.5, 5.0]


def test_a_dicom_series_with_a_nrrd_name_is_uploaded_converted_as_before(tmp_path):
    paths = _series(tmp_path)
    volumes = VolumeApi(_api())
    volumes.upload_np = MagicMock()
    volumes.get_info_by_name = MagicMock(return_value="info")

    assert volumes.upload_dicom_serie_paths(3, "s.nrrd", paths, log_progress=False) == "info"

    dataset_id, name, array, meta = volumes.upload_np.call_args.args[:4]
    assert (dataset_id, name, array.shape) == (3, "s.nrrd", (6, 4, 3))
    volumes._api.image._upload_data_bulk.assert_not_called()


def _instance(capabilities):
    api = Api("http://localhost", "x" * 128)
    api.post = MagicMock()
    api.post.return_value.json.return_value = {"version": "6.7.21", **({} if capabilities is None else {"capabilities": capabilities})}
    return api


@pytest.mark.parametrize(
    "capabilities, nifti, dicom",
    [
        (None, False, False),  # an older release: no capabilities at all
        ({"clientIds": True}, False, False),
        ({"nativeVolumeFormats": ["nifti"]}, True, False),
        ({"nativeVolumeFormats": ["nifti", "dicom-series"]}, True, True),
    ],
)
def test_the_server_says_which_volume_formats_it_stores_as_they_are(capabilities, nifti, dicom):
    volumes = VolumeApi(_instance(capabilities))

    assert volumes.is_native_format_supported("nifti") is nifti
    assert volumes.is_native_format_supported("dicom-series") is dicom


def test_a_server_that_cannot_be_asked_has_no_capabilities():
    api = Api("http://localhost", "x" * 128)
    api.post = MagicMock(side_effect=RuntimeError("down"))

    assert api.instance_capabilities == {}


def _uploading_api(capabilities):
    api = _instance(capabilities)
    api.volume = MagicMock(wraps=VolumeApi(api))
    api.volume.get_list.return_value = []
    api.volume.upload_nifti_path.return_value = MagicMock(id=7, meta={"dimensionsIJK": {"x": 5, "y": 4, "z": 3}})
    api.volume.upload_np.return_value = None
    api.volume.get_info_by_name.return_value = MagicMock(id=8, meta={"from": "nrrd"})
    api.volume.upload_dicom_serie_paths.return_value = None
    return api


def _nifti_converter(tmp_path):
    from supervisely.convert.volume.nii.nii_volume_converter import NiiConverter

    path = _nifti(tmp_path / "chest.nii.gz", _voxels(), np.eye(4))
    converter = NiiConverter(str(tmp_path))
    converter._items = [converter.Item(item_path=path, volume_meta=volume.read_nifti_volume_meta(path))]
    converter.merge_metas_with_conflicts = MagicMock(return_value=(None, {}, None))
    return converter


def test_a_nifti_goes_up_as_it_is_to_a_server_that_stores_it_so(tmp_path):
    api = _uploading_api({"nativeVolumeFormats": ["nifti", "dicom-series"]})
    converter = _nifti_converter(tmp_path)
    converter.upload_dataset(api, 3, log_progress=False)

    api.volume.upload_nifti_path.assert_called_once()
    assert api.volume.upload_nifti_path.call_args.args[1] == "chest.nii.gz"
    api.volume.upload_np.assert_not_called()
    (item,) = converter._items
    assert converter.mask_grid(item) == item.volume_meta


def test_a_nifti_is_converted_to_nrrd_for_a_server_that_does_not_store_it_so(tmp_path):
    api = _uploading_api(None)
    converter = _nifti_converter(tmp_path)
    converter.upload_dataset(api, 3, log_progress=False)

    api.volume.upload_nifti_path.assert_not_called()
    api.volume.upload_np.assert_called_once()
    assert api.volume.upload_np.call_args.args[1].endswith(".nrrd")
    (item,) = converter._items
    assert item.name.endswith(".nrrd") and converter.mask_grid(item) is None  # masks go to the RAS-ordered voxels


@pytest.mark.parametrize("capabilities, extension", [(None, "nrrd"), ({"nativeVolumeFormats": ["dicom-series"]}, "zip")])
def test_a_dicom_series_is_named_for_what_the_server_stores(tmp_path, capabilities, extension):
    from supervisely.convert.volume.dicom.dicom_converter import DICOMConverter

    api = _uploading_api(capabilities)
    converter = DICOMConverter(str(tmp_path))
    converter._items = [converter.Item(serie_id="1.2.3", item_paths=_series(tmp_path), volume_meta={"dimensionsIJK": {"x": 6, "y": 4, "z": 3}})]
    converter.upload_dataset(api, 3, log_progress=False)

    assert api.volume.upload_dicom_serie_paths.call_args.kwargs["name"] == f"1.2.3.{extension}"


def test_a_volume_project_holds_the_stored_files_as_they_are(tmp_path):
    from supervisely.project.volume_project import VolumeDataset

    for name in ("a.nii", "a.NII.GZ", "series.zip", "a.nrrd"):
        assert VolumeDataset._has_valid_ext(name), name

    paths = _series(tmp_path)
    archive = volume.write_dicom_series_archive(paths, str(tmp_path / "series.zip"), anonymize=False)
    assert volume.read_dicom_series_archive_meta(archive) == volume.read_dicom_series_meta(paths, anonymize=False)[0]

    volumes = VolumeApi(_api())
    volumes.upload_hash = MagicMock(return_value="info")
    assert volumes.upload_dicom_series_archive_path(3, "series.zip", archive, log_progress=False) == "info"
    (uploaded,) = volumes._api.image._upload_data_bulk.call_args.args[1]
    assert uploaded[0] == archive
    with pytest.raises(ValueError, match=r"\.zip"):
        volumes.upload_dicom_series_archive_path(3, "series.nrrd", archive, log_progress=False)
