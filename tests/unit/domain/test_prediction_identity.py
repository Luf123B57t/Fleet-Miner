from __future__ import annotations

from fleet_miner.domain.enums import BBoxFormat, BBoxUnit
from fleet_miner.domain.identity import assign_prediction_ids
from fleet_miner.domain.models import PredictionRecord


def _prediction() -> PredictionRecord:
    return PredictionRecord(
        class_id=1,
        class_name="car",
        confidence=0.8,
        bbox=(1, 2, 3, 4),
        bbox_format=BBoxFormat.XYXY,
        bbox_unit=BBoxUnit.PIXEL,
    )


def test_prediction_ids_are_stable_and_distinguish_duplicates() -> None:
    first = assign_prediction_ids(frame_id="f", model_identity="m", predictions=[_prediction(), _prediction()])
    second = assign_prediction_ids(frame_id="f", model_identity="m", predictions=[_prediction(), _prediction()])
    assert first[0].prediction_id == second[0].prediction_id
    assert first[1].prediction_id == second[1].prediction_id
    assert first[0].prediction_id != first[1].prediction_id


def test_prediction_identity_changes_with_frame_or_model() -> None:
    base = assign_prediction_ids(frame_id="f", model_identity="m", predictions=[_prediction()])[0].prediction_id
    assert assign_prediction_ids(frame_id="other", model_identity="m", predictions=[_prediction()])[0].prediction_id != base
    assert assign_prediction_ids(frame_id="f", model_identity="other", predictions=[_prediction()])[0].prediction_id != base
