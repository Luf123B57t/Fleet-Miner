"""Read-only collector for canonical run and artifact evidence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from fleet_miner.application.production_profiles import validate_production_profile  # noqa: E402
from fleet_miner.config import Settings  # noqa: E402
from fleet_miner.domain.enums import PerceptionTask, RunStatus, UncertaintyStatus  # noqa: E402
from fleet_miner.storage.artifacts import PipelineArtifactWriter  # noqa: E402
from fleet_miner.storage.checkpoints import SQLiteRunCheckpointRepository  # noqa: E402
from fleet_miner.storage.database import close_database, connect_database_readonly  # noqa: E402
from fleet_miner.storage.repositories import AIOutputRepository, RunRepository  # noqa: E402


def collect(run_id: str, output: Path, *, settings: Settings | None = None) -> dict[str, object]:
    configured = settings or Settings()
    database_path = Path(configured.database_url.removeprefix("sqlite:///"))
    connection = connect_database_readonly(database_path)
    try:
        runs = RunRepository(connection)
        outputs = AIOutputRepository(connection)
        run = runs.get_run(run_id)
        if run is None:
            raise ValueError(f"run '{run_id}' does not exist")
        if str(run["status"]) != RunStatus.COMPLETED.value.upper():
            raise ValueError("run is not COMPLETED")
        checkpoint = SQLiteRunCheckpointRepository(database_path, read_only=True).get(run_id)
        if checkpoint.state is not RunStatus.COMPLETED:
            raise ValueError("checkpoint is not COMPLETED")
        command = checkpoint.command
        config_version = command.schema_version
        profile = validate_production_profile(
            task=command.model.perception_task,
            model_family=command.model.model_family,
            model_id=command.model.model_id,
            declared_uncertainty_method=command.model.uncertainty_method,
        )
        writer = PipelineArtifactWriter(Path(configured.artifact_dir) / "pipeline")
        jsonl_path, csv_path = writer.artifact_paths(run_id, config_version)
        selected = outputs.list_selected_outputs(run_id)
        verified = writer.verify_artifact_pair(
            jsonl_path,
            csv_path,
            expected_run_id=run_id,
            expected_config_version=config_version,
            expected_records=selected,
        )
        records = writer.read_jsonl(jsonl_path)
        for record in records:
            if record.provenance.run_id != run_id or record.frame.dataset_id != command.dataset_id:
                raise ValueError("artifact frame identity mismatch")
            if record.perception_output.task_type is not command.model.perception_task:
                raise ValueError("artifact task mismatch")
            provenance = record.provenance
            for field, expected in (
                ("model_id", command.model.model_id), ("model_family", command.model.model_family),
                ("model_version", command.model.model_version), ("checkpoint_ref", command.model.checkpoint_ref),
                ("config_hash", command.model.config_hash), ("encoder_name", command.encoder.encoder_name),
                ("encoder_version", command.encoder.encoder_version), ("config_version", command.schema_version),
            ):
                if getattr(provenance, field) != expected:
                    raise ValueError(f"artifact provenance {field} mismatch")
            result = record.uncertainty_result
            if result is None or result.method != profile.uncertainty_method:
                raise ValueError("artifact uncertainty route mismatch")
            if result.status is UncertaintyStatus.NO_DETECTION:
                if command.model.perception_task is not PerceptionTask.DETECTION or result.frame_score_raw is not None or result.frame_score_normalized is not None or record.scores.uncertainty is not None:
                    raise ValueError("invalid NO_DETECTION uncertainty semantics")
            elif result.status is not UncertaintyStatus.OK:
                raise ValueError(f"artifact uncertainty status is not accepted: {result.status.value}")
        if len(records) != command.selection.top_k:
            raise ValueError("fixed-K selected output count does not match requested top_k")
        evidence = {
            "schema_version": "sprint3-e2e-evidence/1.0",
            "run_id": run_id,
            "status": RunStatus.COMPLETED.value,
            "task": command.model.perception_task.value,
            "dataset_id": command.dataset_id,
            "model": {"model_id": command.model.model_id, "model_family": command.model.model_family, "model_version": command.model.model_version, "checkpoint_ref": command.model.checkpoint_ref, "config_hash": command.model.config_hash},
            "encoder": {"encoder_name": command.encoder.encoder_name, "encoder_version": command.encoder.encoder_version},
            "uncertainty_method": profile.uncertainty_method,
            "requested_top_k": command.selection.top_k,
            "seed": command.selection.seed,
            "selected_count": len(records),
            "artifact": {
                "jsonl_path": str(jsonl_path),
                "csv_path": str(csv_path),
                "jsonl_sha256": verified.jsonl_sha256,
                "csv_sha256": verified.csv_sha256,
                "round_trip_validated": verified.round_trip_validated,
                "csv_projection_validated": verified.csv_projection_validated,
                "db_semantic_match": verified.semantic_records_validated,
            },
            "config_version": config_version,
            "encoder_lock": checkpoint.encoder_identity,
            "model_checkpoint_lock": checkpoint.model_checkpoint_identity,
        }
        return evidence
    finally:
        close_database(connection)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        evidence = collect(args.run_id, args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    except Exception as error:
        print(f"SPRINT3_E2E_EVIDENCE: FAIL\n{error}", file=sys.stderr)
        return 1
    print(f"SPRINT3_E2E_EVIDENCE: PASS\n{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
