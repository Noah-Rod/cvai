from types import SimpleNamespace

import numpy as np
from PIL import Image

from jass_cv.cards import CLASS_NAMES
from jass_cv.detector import YoloObjectDetector


class FakeYoloModel:
    names = dict(enumerate(CLASS_NAMES))

    def __init__(self, result):
        self.result = result

    def predict(self, image, **kwargs):
        assert kwargs["conf"] == 0.25
        assert kwargs["iou"] == 0.45
        return [self.result]


def _detector(result):
    detector = YoloObjectDetector.__new__(YoloObjectDetector)
    detector.model = FakeYoloModel(result)
    detector.device = "cpu"
    detector.img_size = 640
    detector.names = FakeYoloModel.names
    return detector


def test_yolo_aabb_results_become_deduplicated_card_detections():
    result = SimpleNamespace(
        obb=None,
        boxes=SimpleNamespace(
            cls=np.array([0, 0, 1]),
            conf=np.array([0.4, 0.8, 0.7]),
            xyxy=np.array([[10, 20, 30, 40], [12, 22, 32, 42], [50, 60, 80, 90]]),
        ),
    )

    detections = _detector(result).predict(Image.new("RGB", (100, 100)))

    assert [d.label for d in detections] == ["eicheln_6", "eicheln_7"]
    assert detections[0].confidence == 0.8
    assert detections[0].bbox.x1 == 12


def test_yolo_obb_results_preserve_polygon_and_bounds():
    result = SimpleNamespace(
        boxes=None,
        obb=SimpleNamespace(
            cls=np.array([18]),
            conf=np.array([0.91]),
            xyxyxyxy=np.array([[[10, 15], [40, 10], [45, 80], [15, 85]]]),
        ),
    )

    detections = _detector(result).predict(Image.new("RGB", (100, 100)))

    assert len(detections) == 1
    assert detections[0].label == "rosen_6"
    assert detections[0].bbox.x1 == 10
    assert detections[0].bbox.y2 == 85
    assert detections[0].polygon == [(10.0, 15.0), (40.0, 10.0), (45.0, 80.0), (15.0, 85.0)]
