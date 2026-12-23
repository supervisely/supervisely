"""
Regression tests for the prediction matching of MAPMetric.

As in PASCAL VOC and COCO, every class is matched on its own, and predictions take
ground truth objects in descending order of confidence.
"""

import pytest

import supervisely as sly

CONFIDENCE = sly.TagMeta("confidence", sly.TagValueType.ANY_NUMBER)
CAT = sly.ObjClass("cat", sly.Rectangle)
DOG = sly.ObjClass("dog", sly.Rectangle)
BOX = sly.Rectangle(0, 0, 99, 99)


def _prediction(obj_class, rect, confidence):
    return sly.Label(rect, obj_class).add_tag(sly.Tag(CONFIDENCE, confidence))


@pytest.mark.parametrize(
    "predictions",
    [
        [_prediction(CAT, sly.Rectangle(0, 0, 99, 79), 0.9)],
        [
            _prediction(CAT, sly.Rectangle(0, 0, 99, 79), 0.9),
            _prediction(DOG, BOX, 0.1),
        ],
        [
            _prediction(CAT, sly.Rectangle(0, 0, 99, 59), 0.9),
            _prediction(CAT, BOX, 0.1),
        ],
    ],
    ids=["one_detection", "other_class_on_same_object", "second_detection_with_higher_iou"],
)
def test_average_precision_of_detected_object(predictions):
    metric = sly.MAPMetric({"cat": "cat", "dog": "dog"}, 0.5)
    metric.add_pair(
        sly.Annotation((200, 200), [sly.Label(BOX, CAT)]),
        sly.Annotation((200, 200), predictions),
    )

    assert metric.get_metrics()["cat"]["average-precision"] == pytest.approx(1.0)
