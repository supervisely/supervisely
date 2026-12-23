# coding: utf-8
"""Files converted from a ROS bag stay in the folder named after the bag."""

import sys
from collections import defaultdict
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import supervisely as sly
from supervisely.convert.pointcloud.bag import bag_helper
from supervisely.convert.pointcloud.bag.bag_converter import BagConverter
from supervisely.geometry.cuboid_3d import Cuboid3d

TIME = "100.5"


def _meta():
    return sly.ProjectMeta(obj_classes=[sly.ObjClass("object", Cuboid3d)])


def _vectors(frame_id):
    vector = SimpleNamespace(x=1.0, y=1.0, z=1.0)
    header = SimpleNamespace(frame_id=frame_id)
    return [SimpleNamespace(vector=vector, header=header) for _ in range(3)]


@pytest.fixture
def ros(monkeypatch):
    """Stand-ins for the ROS packages and Open3D, which the SDK does not depend on."""
    point_cloud2 = ModuleType("sensor_msgs.point_cloud2")
    point_cloud2.read_points = lambda msg, **kwargs: iter([(0.0, 0.0, 0.0)])
    sensor_msgs = ModuleType("sensor_msgs")
    sensor_msgs.point_cloud2 = point_cloud2
    monkeypatch.setitem(sys.modules, "sensor_msgs", sensor_msgs)
    monkeypatch.setitem(sys.modules, "sensor_msgs.point_cloud2", point_cloud2)
    monkeypatch.setattr(bag_helper, "pc2_to_pcd", lambda points, path: Path(path).touch())


@pytest.mark.parametrize(
    "topic, folder",
    [
        ("/velodyne/points", "velodyne/points"),
        ("points", "points"),
        ("/../../outside", "outside"),
        ("a/../../../outside", "a/outside"),
        ("/", "."),
    ],
)
def test_topic_name_cannot_leave_the_bag_folder(tmp_path, ros, topic, folder):
    bag_path = tmp_path / "input" / "rec.bag"
    data = defaultdict(dict)
    msg = SimpleNamespace(header=SimpleNamespace(frame_id="lidar"))
    bag_helper.process_pc2_msg(
        data, msg, SimpleNamespace(secs=100, nsecs=5), bag_path, topic, _meta()
    )
    bag_helper.process_vector3_msg(
        data, {TIME: _vectors(TIME)}, bag_path, _meta(), topic, lambda count: None
    )

    expected = tmp_path / "input" / "rec" / folder
    assert data[TIME]["pcd"] == expected / f"{TIME}.pcd"
    assert data[TIME]["ann"] == expected / TIME
    written = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()}
    assert written == {data[TIME][key].relative_to(tmp_path) for key in ("pcd", "ann")}


def test_annotation_frame_id_must_be_a_time(tmp_path, ros, monkeypatch):
    class Bag:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get_message_count(self, topic_filters=None):
            return 3

        def get_type_and_topic_info(self, topic_filters=None):
            return None, {"/SlyAnnotations": ("geometry_msgs/Vector3Stamped", 3)}

        def read_messages(self, topics):
            if topics == ["/points"]:
                msg = SimpleNamespace(header=SimpleNamespace(frame_id="lidar"))
                return [("/points", msg, SimpleNamespace(secs=100, nsecs=5))]
            messages = _vectors(TIME) + _vectors(f"{TIME}/../../../outside.json")
            return [("/SlyAnnotations", msg, None) for msg in messages]

    rosbag = ModuleType("rosbag")
    rosbag.Bag = Bag
    monkeypatch.setitem(sys.modules, "rosbag", rosbag)
    item = SimpleNamespace(
        path=str(tmp_path / "input" / "rec.bag"), topic="/points", ann_data="/SlyAnnotations"
    )
    data = BagConverter(str(tmp_path), None, False).convert(item, _meta())

    assert list(data) == [TIME]
    assert data[TIME]["ann"] == tmp_path / "input" / "rec" / "SlyAnnotations" / TIME
    assert not list(tmp_path.rglob("outside*"))
