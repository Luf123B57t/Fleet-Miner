from __future__ import annotations

import hashlib
import json

from fleet_miner.domain.enums import BBoxFormat, BBoxUnit, PerceptionTask
from fleet_miner.domain.models import DetectionOutput, PredictionRecord
from fleet_miner.scoring.model_risk.pre_nms import ArtifactPreNMSProvider, PreNMSArtifact, PreNMSArtifactStore


def test_pre_nms_artifact_reloads_and_joins_prediction_id(tmp_path) -> None:
    payload = {
        "schema_version": "fleet-miner/pre-nms/1",
        "run_id": "run",
        "dataset_id": "dataset",
        "frame_id": "frame",
        "model_identity_hash": "model",
        "matching_config": {"pre_nms_score_threshold": 0.3, "pre_nms_max_boxes": 1000, "tau_match": 0.5},
        "entries": {"pred-a": 2},
        "raw_proposal_digest": "raw",
    }
    checksum = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    store = PreNMSArtifactStore(tmp_path)
    ref = store.write(PreNMSArtifact(**payload, checksum=checksum))
    prediction = PredictionRecord(
        class_id=1, class_name="car", confidence=0.9, bbox=(0, 0, 10, 10),
        bbox_format=BBoxFormat.XYXY, bbox_unit=BBoxUnit.PIXEL, prediction_id="pred-a",
    )
    class Frame:
        frame_id = "frame"
    batch = ArtifactPreNMSProvider(store, {"frame": ref}).collect(
        Frame(), DetectionOutput(task_type=PerceptionTask.DETECTION, instances=[prediction])
    )
    assert batch.evidence[0].prediction_id == "pred-a"
    assert batch.evidence[0].pre_nms_count == 2
