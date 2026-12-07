from __future__ import annotations

from fleet_miner.evaluation.reproducibility import evaluation_config_hash


def _payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "task": "detection",
        "dataset_id": "dataset-a",
        "split_identity": "eval/1",
        "top_k": 10,
        "seed": 11,
        "candidate_multiplier": 3.0,
        "strategy": "Hybrid",
        "model_id": "model-a",
        "model_family": "YOLO",
        "model_version": "1",
        "checkpoint_ref": "memory://checkpoint",
        "model_config": {"device": "CPU", "batch_size": 1},
        "uncertainty_method": "lius",
        "uncertainty_config": {"tau_tp": 0.5},
        "uncertainty_config_version": "lius/1",
        "encoder_name": "encoder",
        "encoder_version": "1",
        "constraints": {"candidate_multiplier": 3.0, "scene_cap": 2},
    }
    payload.update(overrides)
    return payload


def _hash(payload: dict[str, object]) -> str:
    return evaluation_config_hash(**payload)  # type: ignore[arg-type]


def test_canonical_hash_is_stable_for_mapping_order_and_excludes_runtime_fields() -> None:
    first = _hash(_payload(model_config={"batch_size": 1, "device": "CPU"}))
    second = _hash(_payload(model_config={"device": "CPU", "batch_size": 1}))
    assert first == second


def test_canonical_hash_changes_for_reproducibility_inputs() -> None:
    baseline = _hash(_payload())
    assert _hash(_payload(top_k=11)) != baseline
    assert _hash(_payload(seed=12)) != baseline
    assert _hash(_payload(candidate_multiplier=4.0)) != baseline
    assert _hash(_payload(split_identity="eval/2")) != baseline
    assert _hash(_payload(checkpoint_ref="memory://other")) != baseline
    assert _hash(_payload(uncertainty_config={"tau_tp": 0.6})) != baseline
    assert _hash(_payload(constraints={"candidate_multiplier": 3.0, "scene_cap": 3})) != baseline
