"""Composition-root regression checks for the production graph."""

from __future__ import annotations

from pathlib import Path

import pytest

import fleet_miner.application.model_factory as model_factory
from fleet_miner.application.bootstrap import build_application_services
from fleet_miner.application.production_stages import ProductionPipelineStages
from fleet_miner.config import Settings


def test_build_application_services_wires_real_seven_stage_graph(tmp_path: Path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'run.db'}",
        artifact_dir=str(tmp_path / "artifacts"),
        calibration_dir=str(tmp_path / "calibration"),
        embedding_checkpoint_ref="",
    )
    services = build_application_services(
        settings,
        stage_overrides={"embedding_service": object()},
    )
    stages = services.run_service._orchestrator._stages  # type: ignore[attr-defined]
    assert isinstance(stages, ProductionPipelineStages)
    assert stages.pre_nms_store is not None
    assert stages.scoring_fn is not None
    assert stages.selection_fn is not None
    assert services.dispatcher is not None


@pytest.mark.parametrize(("cuda_available", "expected_device"), ((True, "cuda"), (False, "cpu")))
def test_bootstrap_resolves_auto_for_openclip_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cuda_available: bool, expected_device: str
) -> None:
    checkpoint = tmp_path / "embedding.pt"
    checkpoint.write_bytes(b"weights")
    monkeypatch.setattr(model_factory, "cuda_is_available", lambda: cuda_available)
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'run.db'}",
        artifact_dir=str(tmp_path / "artifacts"),
        calibration_dir=str(tmp_path / "calibration"),
        embedding_checkpoint_ref=str(checkpoint),
        device="auto",
    )

    services = build_application_services(settings)

    stages = services.run_service._orchestrator._stages  # type: ignore[attr-defined]
    assert stages.embedding_extractor.backend._device == expected_device
