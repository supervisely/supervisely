"""Static video figures: figures that belong to the whole video and have no frame.

Offline tests: no server, the API's ``post`` is mocked.
"""

import copy
import uuid
from unittest import mock

import pytest

import supervisely as sly
from supervisely.api.module_api import ApiField
from supervisely.api.video.video_annotation_api import VideoAnnotationAPI
from supervisely.api.video.video_figure_api import VideoFigureApi
from supervisely.video_annotation.constants import STATIC_FIGURES
from supervisely.video_annotation.video_figure import OutOfImageBoundsException

SIZE = (100, 200)


def _meta():
    return sly.ProjectMeta(obj_classes=[sly.ObjClass("zone", sly.Rectangle)])


def _ann_json(static=None, with_key=True):
    obj_key = uuid.uuid4().hex
    data = {
        "size": {"height": SIZE[0], "width": SIZE[1]},
        "description": "",
        "tags": [],
        "objects": [{"key": obj_key, "classTitle": "zone", "tags": []}],
        "frames": [],
        "framesCount": 5,
    }
    if static is not None:
        data[STATIC_FIGURES] = [
            {
                "key": uuid.uuid4().hex,
                "objectKey": obj_key,
                "geometryType": "rectangle",
                "geometry": {"points": {"exterior": [[0, 0], [10, 10]], "interior": []}},
                **extra,
            }
            for extra in static
        ]
    return data


def test_json_without_static_figures_is_unchanged():
    data = _ann_json()
    ann = sly.VideoAnnotation.from_json(copy.deepcopy(data), _meta())
    assert ann.static_figures == []
    assert STATIC_FIGURES not in ann.to_json()
    assert ann.clone().static_figures == []


def test_from_json_to_json_round_trip():
    data = _ann_json(static=[{"labelerLogin": "alice"}])
    ann = sly.VideoAnnotation.from_json(data, _meta())
    assert len(ann.static_figures) == 1
    assert len(ann.figures) == 0  # `figures` stays frame-only
    fig = ann.static_figures[0]
    assert fig.frame_index is None
    assert fig.labeler_login == "alice"
    assert fig.get_meta() == {}

    out = ann.to_json()
    assert len(out[STATIC_FIGURES]) == 1
    assert out[STATIC_FIGURES][0]["objectKey"] == data["objects"][0]["key"]
    assert out[STATIC_FIGURES][0]["geometryType"] == "rectangle"

    again = sly.VideoAnnotation.from_json(out, _meta())
    assert again.to_json()[STATIC_FIGURES] == out[STATIC_FIGURES]


def test_from_json_resolves_object_by_id_via_key_id_map():
    data = _ann_json(static=[{"id": 77}])
    data["objects"][0]["id"] = 5
    key_id_map = sly.KeyIdMap()
    ann = sly.VideoAnnotation.from_json(data, _meta(), key_id_map)
    assert key_id_map.get_figure_id(ann.static_figures[0].key()) == 77
    assert ann.to_json(key_id_map)[STATIC_FIGURES][0]["id"] == 77


def test_clone_keeps_and_overrides_static_figures():
    ann = sly.VideoAnnotation.from_json(_ann_json(static=[{}]), _meta())
    assert len(ann.clone().static_figures) == 1
    assert ann.clone(static_figures=[]).static_figures == []


def test_meta_reconciliation_keeps_static_figures_on_the_renamed_object():
    # The model's "zone" conflicts with the project's (another shape): the object moves to a suffixed class, and
    # its static figure goes with it (`clone(objects=[...])` gets a plain list there).
    from supervisely.nn.inference.inference import update_meta_and_ann_for_video_annotation

    ann = sly.VideoAnnotation.from_json(_ann_json(static=[{}]), _meta())
    project_meta = sly.ProjectMeta(obj_classes=[sly.ObjClass("zone", sly.Polygon)])
    _, updated, _ = update_meta_and_ann_for_video_annotation(project_meta, ann, "-model")
    assert len(updated.static_figures) == 1
    assert updated.static_figures[0].parent_object.obj_class.name == "zone-model"


def test_unknown_object_is_rejected():
    obj = sly.VideoObject(sly.ObjClass("zone", sly.Rectangle))
    fig = sly.VideoFigure(obj, sly.Rectangle(0, 0, 10, 10), None)
    with pytest.raises(ValueError, match="not in the annotation objects"):
        sly.VideoAnnotation(SIZE, 5, static_figures=[fig])

    data = _ann_json(static=[{}])
    data[STATIC_FIGURES][0]["objectKey"] = uuid.uuid4().hex
    with pytest.raises(RuntimeError, match="not found"):
        sly.VideoAnnotation.from_json(data, _meta())


def test_static_figure_with_frame_index_is_rejected():
    obj = sly.VideoObject(sly.ObjClass("zone", sly.Rectangle))
    fig = sly.VideoFigure(obj, sly.Rectangle(0, 0, 10, 10), 3)
    with pytest.raises(ValueError, match="frame_index=None"):
        sly.VideoAnnotation(SIZE, 5, sly.VideoObjectCollection([obj]), static_figures=[fig])


def test_bounds_are_validated_for_static_figures():
    obj = sly.VideoObject(sly.ObjClass("zone", sly.Rectangle))
    fig = sly.VideoFigure(obj, sly.Rectangle(0, 0, 500, 500), None)
    with pytest.raises(OutOfImageBoundsException, match="frame_index=static"):
        sly.VideoAnnotation(SIZE, 5, sly.VideoObjectCollection([obj]), static_figures=[fig])


def _api():
    api = mock.MagicMock()
    api.post.side_effect = lambda method, data: mock.MagicMock(
        json=lambda: [{ApiField.ID: 1000 + i} for i in range(len(data[ApiField.FIGURES]))]
    )
    return api


def test_append_bulk_sends_static_figure_without_frame():
    ann = sly.VideoAnnotation.from_json(_ann_json(static=[{}]), _meta())
    frame_fig = sly.VideoFigure(ann.objects.items()[0], sly.Rectangle(1, 1, 5, 5), 2)
    api = _api()
    key_id_map = sly.KeyIdMap()
    VideoFigureApi(api).append_bulk(
        7, [frame_fig, *ann.static_figures], key_id_map
    )

    (method, payload), _ = api.post.call_args
    assert method == "figures.bulk.add"
    metas = [f[ApiField.META] for f in payload[ApiField.FIGURES]]
    assert metas == [{ApiField.FRAME: 2}, {}]
    assert key_id_map.get_figure_id(ann.static_figures[0].key()) == 1001


def test_annotation_append_uploads_static_figures():
    ann = sly.VideoAnnotation.from_json(_ann_json(static=[{}, {}]), _meta())
    api = _api()
    ann_api = VideoAnnotationAPI(api)
    figure_api = VideoFigureApi(api)
    api.video.figure = figure_api
    api.video.object._append_bulk = mock.MagicMock()
    ann_api._append = mock.MagicMock()

    ann_api.append(7, ann, video_info=mock.MagicMock(project_id=1, dataset_id=2))
    figures_arg = ann_api._append.call_args[0][8]
    assert figures_arg == ann.static_figures
    assert len(figures_arg) == 2


def test_figure_create_without_frame_has_no_frame_in_meta():
    api = mock.MagicMock()
    api.post.return_value.json.return_value = [{ApiField.ID: 5}]
    figure_api = VideoFigureApi(api)
    geometry = {"points": {"exterior": [[0, 0], [5, 5]], "interior": []}}

    figure_api.create(1, 2, None, geometry, "rectangle")
    assert api.post.call_args[0][1][ApiField.FIGURES][0][ApiField.META] == {}

    figure_api.create(1, 2, 3, geometry, "rectangle", meta={"x": 1})
    assert api.post.call_args[0][1][ApiField.FIGURES][0][ApiField.META] == {"x": 1, ApiField.FRAME: 3}


def _no_meta_ann_file(tmp_path, static_only_class=True):
    obj_frame, obj_static = uuid.uuid4().hex, uuid.uuid4().hex
    rect = {"points": {"exterior": [[0, 0], [5, 5]], "interior": []}}
    data = {
        "size": {"height": SIZE[0], "width": SIZE[1]},
        "description": "",
        "tags": [],
        "objects": [
            {"key": obj_frame, "classTitle": "on-frame", "tags": []},
            {"key": obj_static, "classTitle": "zone", "tags": []},
        ],
        "frames": [
            {
                "index": 1,
                "figures": [
                    {
                        "key": uuid.uuid4().hex,
                        "objectKey": obj_frame,
                        "geometryType": "rectangle",
                        "geometry": rect,
                    }
                ],
            }
        ],
        STATIC_FIGURES: [
            {
                "key": uuid.uuid4().hex,
                "objectKey": obj_static,
                "geometryType": "rectangle",
                "geometry": rect,
            }
        ],
        "framesCount": 5,
    }
    path = tmp_path / "ann.json"
    path.write_text(__import__("json").dumps(data))
    return str(path)


def test_no_meta_import_takes_classes_from_static_figures(tmp_path):
    from supervisely.convert.video.sly.sly_video_helper import get_meta_from_annotation

    meta = get_meta_from_annotation(_no_meta_ann_file(tmp_path), sly.ProjectMeta())
    assert meta.get_obj_class("zone").geometry_type is sly.Rectangle
    assert meta.get_obj_class("on-frame") is not None
    sly.VideoAnnotation.from_json(
        __import__("json").loads(open(tmp_path / "ann.json").read()), meta
    )


def test_snapshot_rows_keep_static_figure():
    pytest.importorskip("pyarrow")
    from supervisely.project.versioning.video_schema import (
        VideoSnapshotSchema,
        annotation_json_from_rows,
    )

    schema = VideoSnapshotSchema(schema_version="v2.1.0")
    geometry = {"points": {"exterior": [[0, 0], [5, 5]], "interior": []}}
    object_rows = [
        schema.object_row_from_json(
            {"id": 7, "classTitle": "zone"}, src_video_id=1
        )
    ]
    figure_rows = [
        schema.figure_row_from_json(
            {"id": 11, "objectId": 7, "geometryType": "rectangle", "geometry": geometry},
            src_video_id=1,
            frame_index=frame_index,
        )
        for frame_index in (3, None)
    ]
    video_row = {"frame_height": SIZE[0], "frame_width": SIZE[1], "frames_count": 5}
    ann = annotation_json_from_rows(video_row, object_rows, figure_rows)
    assert [f["index"] for f in ann["frames"]] == [3]
    assert len(ann[STATIC_FIGURES]) == 1
    assert ann[STATIC_FIGURES][0]["objectKey"] == ann["objects"][0]["key"]
    assert "index" not in ann[STATIC_FIGURES][0]
    restored = sly.VideoAnnotation.from_json(ann, _meta())
    assert len(restored.static_figures) == 1
