"""Occupancy counting from raw detections. The vision source is faked, so no Roboflow call is made."""

import pytest

from config import Settings
from schemas import ParkingAvailability
from vision.parking_detector import ParkingDetector
from vision.roboflow_client import ParkingVisionSource, VisionError


class FakeSource(ParkingVisionSource):
    def __init__(self, predictions):
        self._predictions = predictions

    def detect(self):
        return {"predictions": self._predictions}


def detector(predictions, total_spots=10):
    return ParkingDetector(source=FakeSource(predictions), settings=Settings(total_spots=total_spots))


def preds(**counts):
    return [{"class": label.replace("_", "-")} for label, n in counts.items() for _ in range(n)]


def test_model_that_labels_both_empty_and_occupied_spots_is_trusted():
    result = detector(preds(space_occupied=3, space_empty=2), total_spots=50).get_availability()
    assert (result.total_spots, result.occupied_spots, result.free_spots) == (5, 3, 2)


def test_car_only_model_derives_free_spots_from_the_configured_total():
    result = detector(preds(car=4), total_spots=10).get_availability()
    assert (result.total_spots, result.occupied_spots, result.free_spots) == (10, 4, 6)


def test_more_cars_than_configured_spots_never_gives_negative_free_spots():
    result = detector(preds(car=12), total_spots=10).get_availability()
    assert result.free_spots == 0
    assert result.total_spots == 12


def test_labels_are_case_insensitive_and_unknown_labels_are_ignored():
    raw = [{"class": "CAR"}, {"label": "Space-Empty"}, {"class": "bicycle"}]
    result = detector(raw).get_availability()
    assert (result.occupied_spots, result.free_spots) == (1, 1)


def test_no_detections_means_an_empty_lot():
    result = detector([], total_spots=8).get_availability()
    assert (result.occupied_spots, result.free_spots) == (0, 8)


def test_malformed_predictions_raise():
    class Broken(ParkingVisionSource):
        def detect(self):
            return {"predictions": "not a list"}

    with pytest.raises(VisionError):
        ParkingDetector(source=Broken(), settings=Settings()).get_availability()


def test_occupancy_rate_is_a_fraction():
    availability = ParkingAvailability.from_counts(total=10, occupied=4, free=6)
    assert availability.occupancy_rate == pytest.approx(0.4)
