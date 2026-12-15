# coding: utf-8

"""Object tags the server refuses as repeats in one annotation-objects.tags.bulk.add payload.

An object can end up holding the same tag twice without a frame range (two adds racing on
the server). Uploading that annotation again - a version restore, a copy - sends both, and
the server refuses the whole payload, so the video lost all its object tags. Exact copies
are now dropped and the rest is sent again. Anything else the server refuses still fails.
"""

import json
from unittest import mock

import pytest
import requests

from supervisely.annotation.tag_meta import TagMeta, TagValueType
from supervisely.api.entity_annotation import tag_api
from supervisely.api.video.video_tag_api import VideoTagApi
from supervisely.annotation.obj_class import ObjClass
from supervisely.geometry.rectangle import Rectangle
from supervisely.video_annotation.key_id_map import KeyIdMap
from supervisely.video_annotation.video_object import VideoObject
from supervisely.video_annotation.video_tag import VideoTag
from supervisely.video_annotation.video_tag_collection import VideoTagCollection

TAG_IDS = {"color": 11, "flag": 12, "label": 13}
COLOR = TagMeta("color", TagValueType.ANY_STRING)
FLAG = TagMeta("flag", TagValueType.NONE)
LABEL = TagMeta("label", TagValueType.ANY_STRING)
CLS = ObjClass("thing", Rectangle)


def _server_check(tags, allow_duplication=False):
    """
    The server's payload check of annotation-objects.tags.bulk.add (videos project):
    a tag without a frame range may appear once per (tagId, objectId), unless the server
    sets ALLOW_VIDEO_ANNOTATION_TAGS_DUPLICATION. Value and custom data are not compared.
    """
    seen = {}
    duplicates = False
    for tag in tags:
        if not tag.get("frameRange"):
            key = f"{tag['tagId']}-{tag['objectId']}"
            if key not in seen:
                seen[key] = []
            elif not allow_duplication:
                duplicates = True
            seen[key].append(tag)
    if duplicates:
        return {
            "error": "Bad Request",
            "details": {
                "message": "Some tags have duplicates in payload",
                "tags": [t for ts in seen.values() if len(ts) > 1 for t in ts],
            },
        }
    return None


class _FakeApi:
    def __init__(self, allow_duplication=False, refuse_with=None):
        self.optimization_context = {}
        self.payloads = []
        self.allow_duplication = allow_duplication
        self.refuse_with = refuse_with
        self._next_id = 100

    def post(self, method, data):
        assert method == "annotation-objects.tags.bulk.add"
        tags = data["tags"]
        self.payloads.append(json.loads(json.dumps(tags)))
        error = self.refuse_with or _server_check(tags, self.allow_duplication)
        response = requests.Response()
        response.url = method
        if error is not None:
            response.status_code = 400
            response._content = json.dumps(error).encode()
            raise requests.exceptions.HTTPError("400 Client Error", response=response)
        response.status_code = 200
        ids = list(range(self._next_id, self._next_id + len(tags)))
        self._next_id += len(tags)
        response._content = json.dumps([{"id": i} for i in ids]).encode()
        return response


def _tag_api(fake):
    api = VideoTagApi.__new__(VideoTagApi)
    api._api = fake
    api._name_to_id_map_covering = lambda project_id, names: TAG_IDS
    return api


def _object(*tags):
    return VideoObject(CLS, tags=VideoTagCollection(list(tags)))


def _upload(fake, objects):
    key_id_map = KeyIdMap()
    for i, obj in enumerate(objects):
        key_id_map.add_object(obj.key(), 1000 + i)
    ids = _tag_api(fake).append_to_objects(5, 1, objects, key_id_map)
    return ids, key_id_map


def test_an_exact_copy_is_dropped_and_the_rest_is_uploaded():
    kept = VideoTag(COLOR, "red")
    copy = VideoTag(COLOR, "red")
    other = VideoTag(FLAG)
    ranged = VideoTag(COLOR, "red", frame_range=[0, 3])
    obj = _object(kept, copy, other, ranged)
    fake = _FakeApi()

    ids, key_id_map = _upload(fake, [obj])

    assert len(fake.payloads) == 2
    assert len(fake.payloads[0]) == 4
    assert [t["key"] for t in fake.payloads[1]] == [kept.key().hex, other.key().hex, ranged.key().hex]
    assert ids == [100, 101, 102]
    assert key_id_map.get_tag_id(kept.key()) == 100
    assert key_id_map.get_tag_id(other.key()) == 101
    assert key_id_map.get_tag_id(ranged.key()) == 102
    # KeyIdMap holds one key per id, so the copy has none.
    assert key_id_map.get_tag_id(copy.key()) is None


def test_the_dropped_copy_is_named_in_the_warning():
    obj = _object(VideoTag(COLOR, "red"), VideoTag(COLOR, "red"), VideoTag(FLAG))
    fake = _FakeApi()

    with mock.patch.object(tag_api.logger, "warning") as warning:
        _upload(fake, [obj])

    warning.assert_called_once()
    assert "without 1 exact copies" in warning.call_args.args[0]
    assert warning.call_args.kwargs["extra"] == {"dropped": [{"objectId": 1000, "tagId": 11}]}


def test_the_same_value_under_another_tag_meta_is_not_a_copy():
    obj = _object(VideoTag(COLOR, "red"), VideoTag(COLOR, "red"), VideoTag(LABEL, "red"))
    fake = _FakeApi()

    ids, _ = _upload(fake, [obj])

    assert [(t["tagId"], t["value"]) for t in fake.payloads[1]] == [(11, "red"), (13, "red")]
    assert ids == [100, 101]


def test_the_same_tag_on_two_objects_is_not_a_copy():
    a = _object(VideoTag(COLOR, "red"), VideoTag(COLOR, "red"))
    b = _object(VideoTag(COLOR, "red"))
    fake = _FakeApi()

    ids, _ = _upload(fake, [a, b])

    assert len(ids) == 2
    assert [t["objectId"] for t in fake.payloads[1]] == [1000, 1001]


def test_custom_data_with_int_and_str_keys_does_not_stop_the_copy_being_dropped():
    """Such keys cannot be sorted as given; on the wire they are all strings."""
    obj = _object(
        VideoTag(COLOR, "red", custom_data={1: "a", "b": 2}),
        VideoTag(COLOR, "red", custom_data={1: "a", "b": 2}),
        VideoTag(FLAG, custom_data={1: "a", "b": 2}),
    )
    fake = _FakeApi()

    ids, _ = _upload(fake, [obj])

    assert len(fake.payloads) == 2
    assert [t["tagId"] for t in fake.payloads[1]] == [11, 12]
    assert ids == [100, 101]


@pytest.mark.parametrize(
    "first, second",
    [
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
        ({1: "x"}, {"1": "x"}),
    ],
)
def test_custom_data_that_is_the_same_on_the_wire_is_a_copy(first, second):
    obj = _object(
        VideoTag(COLOR, "red", custom_data=first), VideoTag(COLOR, "red", custom_data=second)
    )
    fake = _FakeApi()

    ids, _ = _upload(fake, [obj])

    assert len(fake.payloads[1]) == 1
    assert ids == [100]


def test_nothing_is_dropped_while_the_server_accepts_the_payload():
    """A server that allows repeats on videos keeps every one of them."""
    obj = _object(VideoTag(COLOR, "red"), VideoTag(COLOR, "red"))
    fake = _FakeApi(allow_duplication=True)

    ids, _ = _upload(fake, [obj])

    assert len(fake.payloads) == 1
    assert ids == [100, 101]


@pytest.mark.parametrize(
    "first, second",
    [
        (VideoTag(COLOR, "red"), VideoTag(COLOR, "blue")),
        (
            VideoTag(COLOR, "red", custom_data={"a": 1}),
            VideoTag(COLOR, "red", custom_data={"a": 2}),
        ),
        # A frameless tag cannot be unfinished on its own: a non final value is what sets it.
        (VideoTag(COLOR, "red"), VideoTag(COLOR, "red", non_final_value=True)),
    ],
)
def test_a_repeat_that_is_not_a_copy_is_still_refused(first, second):
    """Dropping either would lose what the other does not hold."""
    fake = _FakeApi()

    with pytest.raises(requests.exceptions.HTTPError):
        _upload(fake, [_object(first, second)])
    assert len(fake.payloads) == 1


def test_a_copy_next_to_a_repeat_that_is_not_one_still_raises():
    """The copy goes, the second post is refused for the other repeat, and nothing is mapped."""
    a = _object(VideoTag(COLOR, "red"), VideoTag(COLOR, "red"))
    b = _object(VideoTag(COLOR, "red"), VideoTag(COLOR, "blue"))
    fake = _FakeApi()

    with pytest.raises(requests.exceptions.HTTPError):
        _upload(fake, [a, b])
    assert [len(p) for p in fake.payloads] == [4, 3]


def test_a_refusal_that_is_not_json_is_not_retried():
    class _HtmlRefusal(_FakeApi):
        def post(self, method, data):
            self.payloads.append(data["tags"])
            response = requests.Response()
            response.status_code = 400
            response._content = b"<html>Bad Request</html>"
            raise requests.exceptions.HTTPError("400 Client Error", response=response)

    fake = _HtmlRefusal()

    with pytest.raises(requests.exceptions.HTTPError):
        _upload(fake, [_object(VideoTag(COLOR, "red"), VideoTag(COLOR, "red"))])
    assert len(fake.payloads) == 1


def test_another_refusal_is_not_retried():
    fake = _FakeApi(refuse_with={"error": "Bad Request", "details": {"message": "Other"}})

    with pytest.raises(requests.exceptions.HTTPError):
        _upload(fake, [_object(VideoTag(COLOR, "red"), VideoTag(COLOR, "red"))])
    assert len(fake.payloads) == 1


def test_frame_range_copies_are_never_dropped():
    """The server refuses no frame range tag as a repeat, so none is ever dropped."""
    from supervisely.api.entity_annotation.tag_api import _indices_without_exact_copies

    tags = [
        {"objectId": 1, "tagId": 11, "value": "red", "frameRange": [0, 3]},
        {"objectId": 1, "tagId": 11, "value": "red", "frameRange": [0, 3]},
        {"objectId": 1, "tagId": 11, "value": "red"},
        {"objectId": 1, "tagId": 11, "value": "red"},
    ]

    assert _indices_without_exact_copies(tags) == [0, 1, 2]


def test_a_tag_plain_json_cannot_send_is_never_dropped():
    """requests sends a Decimal as a number when simplejson is installed; it is not "1.5"."""
    from decimal import Decimal

    from supervisely.api.entity_annotation.tag_api import _indices_without_exact_copies

    tags = [
        {"objectId": 1, "tagId": 11, "value": "red", "customData": {"x": Decimal("1.5")}},
        {"objectId": 1, "tagId": 11, "value": "red", "customData": {"x": "1.5"}},
        {"objectId": 1, "tagId": 11, "value": "red", "customData": {"x": Decimal("1.5")}},
    ]

    assert _indices_without_exact_copies(tags) == [0, 1, 2]
