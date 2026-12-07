"""Validate externally produced end-to-end and benchmark evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from fleet_miner.application.production_profiles import validate_production_profile  # noqa: E402
from fleet_miner.domain.enums import PerceptionTask, RunStatus, UncertaintyStatus  # noqa: E402
from fleet_miner.storage.artifacts import PipelineArtifactError, PipelineArtifactWriter  # noqa: E402
from fleet_miner.storage.checkpoints import SQLiteRunCheckpointRepository  # noqa: E402
from fleet_miner.storage.database import close_database, connect_database_readonly  # noqa: E402
from fleet_miner.storage.repositories import AIOutputRepository, RunRepository  # noqa: E402

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_RESOURCES = {"ram_mb", "peak_ram_mb", "peak_vram_mb", "gpu_util_percent"}


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(float(value))


def _is_non_negative_number(value: object) -> bool:
    return _is_finite_number(value) and float(value) >= 0


def _is_positive_number(value: object) -> bool:
    return _is_finite_number(value) and float(value) > 0


def _is_non_negative_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _is_positive_int(value: object) -> bool:
    return type(value) is int and value >= 1


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def _valid_run_id_list(value: object, *, expected_length: int) -> bool:
    return isinstance(value, list) and len(value) == expected_length and all(isinstance(item, str) and bool(item.strip()) for item in value) and len(set(value)) == len(value)


def _selected_output_errors(*, run_id: str, command, selected, expected_method: str) -> list[str]:
    errors: list[str] = []
    if len(selected) != command.selection.top_k:
        errors.append("live selected output count does not satisfy Fixed-K")
    for index, record in enumerate(selected):
        prefix = f"selected[{index}]"
        if record.provenance.run_id != run_id or record.frame.dataset_id != command.dataset_id:
            errors.append(f"{prefix} frame identity mismatch")
        if record.perception_output.task_type is not command.model.perception_task:
            errors.append(f"{prefix} task mismatch")
        for field, expected in {
            "model_id": command.model.model_id, "model_family": command.model.model_family,
            "model_version": command.model.model_version, "checkpoint_ref": command.model.checkpoint_ref,
            "config_hash": command.model.config_hash, "encoder_name": command.encoder.encoder_name,
            "encoder_version": command.encoder.encoder_version, "config_version": command.schema_version,
        }.items():
            if getattr(record.provenance, field) != expected:
                errors.append(f"{prefix} provenance.{field} mismatch")
        uncertainty = record.uncertainty_result
        if uncertainty is None or uncertainty.method != expected_method:
            errors.append(f"{prefix} uncertainty method/result mismatch")
        elif uncertainty.status is UncertaintyStatus.NO_DETECTION:
            if command.model.perception_task is not PerceptionTask.DETECTION or uncertainty.frame_score_raw is not None or uncertainty.frame_score_normalized is not None or record.scores is None or record.scores.uncertainty is not None:
                errors.append(f"{prefix} invalid NO_DETECTION semantics")
        elif uncertainty.status is not UncertaintyStatus.OK:
            errors.append(f"{prefix} unacceptable uncertainty status {uncertainty.status.value}")
    return errors


def _load(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"evidence must be an object: {path}")
    return value


class LiveRunVerifier:
    """Read-only cross-check of evidence against both durable run stores."""

    def __init__(self, database_path: Path) -> None:
        self._database_path = database_path

    def _load_live_run(self, run_id: str):
        try:
            connection = connect_database_readonly(self._database_path)
            try:
                run = RunRepository(connection).get_run(run_id)
                selected = AIOutputRepository(connection).list_selected_outputs(run_id)
            finally:
                close_database(connection)
            checkpoint = SQLiteRunCheckpointRepository(self._database_path, read_only=True).get(run_id)
        except Exception as error:
            raise ValueError(f"live run unavailable: {error}") from error
        return run, checkpoint, checkpoint.command, selected

    @staticmethod
    def _completed_errors(run, checkpoint) -> list[str]:
        errors: list[str] = []
        if run is None or str(run["status"]) != RunStatus.COMPLETED.value.upper():
            errors.append("legacy run is not COMPLETED")
        if checkpoint.state is not RunStatus.COMPLETED:
            errors.append("checkpoint is not COMPLETED")
        return errors

    def verify_e2e(self, *, run_id: str, row: dict) -> list[str]:
        try:
            run, checkpoint, command, selected = self._load_live_run(run_id)
        except ValueError as error:
            return [str(error)]
        errors = self._completed_errors(run, checkpoint)
        model = row.get("model") if isinstance(row.get("model"), dict) else {}
        encoder = row.get("encoder") if isinstance(row.get("encoder"), dict) else {}
        expected = {
            "dataset_id": command.dataset_id, "task": command.model.perception_task.value,
            "requested_top_k": command.selection.top_k, "seed": command.selection.seed,
            "config_version": command.schema_version,
        }
        for key, value in expected.items():
            if row.get(key) != value:
                errors.append(f"live E2E {key} mismatch")
        for key, value in {
            "model_id": command.model.model_id, "model_family": command.model.model_family,
            "model_version": command.model.model_version, "checkpoint_ref": command.model.checkpoint_ref,
            "config_hash": command.model.config_hash,
        }.items():
            if model.get(key) != value:
                errors.append(f"live E2E model.{key} mismatch")
        for key, value in {"encoder_name": command.encoder.encoder_name, "encoder_version": command.encoder.encoder_version}.items():
            if encoder.get(key) != value:
                errors.append(f"live E2E encoder.{key} mismatch")
        try:
            profile = validate_production_profile(task=command.model.perception_task, model_family=command.model.model_family, model_id=command.model.model_id, declared_uncertainty_method=command.model.uncertainty_method)
        except ValueError as error:
            return [*errors, f"live E2E production route invalid: {error}"]
        errors.extend(_selected_output_errors(run_id=run_id, command=command, selected=selected, expected_method=profile.uncertainty_method))
        artifact = row.get("artifact") if isinstance(row.get("artifact"), dict) else {}
        try:
            jsonl_path, csv_path = Path(str(artifact["jsonl_path"])), Path(str(artifact["csv_path"]))
            PipelineArtifactWriter(jsonl_path.parent).verify_artifact_pair(jsonl_path, csv_path, expected_records=selected, expected_run_id=run_id, expected_config_version=command.schema_version)
        except Exception as error:
            errors.append(f"live E2E artifact/DB mismatch: {error}")
        return errors

    def verify_benchmark(self, *, run_id: str, row: dict) -> list[str]:
        try:
            run, checkpoint, command, selected = self._load_live_run(run_id)
        except ValueError as error:
            return [str(error)]
        errors = self._completed_errors(run, checkpoint)
        command = checkpoint.command
        expected = {
            "dataset_id": command.dataset_id,
            "task": command.model.perception_task.value,
            "model_id": command.model.model_id,
            "model_family": command.model.model_family,
            "model_version": command.model.model_version,
            "checkpoint_ref": command.model.checkpoint_ref,
            "top_k": command.selection.top_k,
            "seed": command.selection.seed,
        }
        for key, value in expected.items():
            if row.get(key) != value:
                errors.append(f"live run {key} mismatch")
        if row.get("config_version") != command.schema_version:
            errors.append("live run config_version mismatch")
        if row.get("encoder_name") != command.encoder.encoder_name or row.get("encoder_version") != command.encoder.encoder_version:
            errors.append("live run encoder identity mismatch")
        try:
            profile = validate_production_profile(task=command.model.perception_task, model_family=command.model.model_family, model_id=command.model.model_id, declared_uncertainty_method=command.model.uncertainty_method)
        except ValueError as error:
            return [*errors, f"live benchmark production route invalid: {error}"]
        errors.extend(_selected_output_errors(run_id=run_id, command=command, selected=selected, expected_method=profile.uncertainty_method))
        if row.get("reference_set_hash") != command.reference_set_hash:
            errors.append("live run reference_set_hash mismatch")
        return errors


def validate_structure(e2e_paths: dict[str, Path], benchmark_paths: dict[str, Path]) -> list[str]:
    errors: list[str] = []
    for task, path in e2e_paths.items():
        try:
            row = _load(path)
        except Exception as exc:
            errors.append(f"{task} E2E: {exc}")
            continue
        if row.get("schema_version") != "sprint3-e2e-evidence/1.0":
            errors.append(f"{task} E2E schema is not sprint3-e2e-evidence/1.0")
        if row.get("status") != RunStatus.COMPLETED.value:
            errors.append(f"{task} E2E status is not completed")
        if row.get("selected_count") != row.get("requested_top_k"):
            errors.append(f"{task} E2E selected_count does not satisfy requested_top_k")
        artifact = row.get("artifact") if isinstance(row.get("artifact"), dict) else {}
        for key in ("jsonl_path", "csv_path", "jsonl_sha256", "csv_sha256"):
            if not artifact.get(key):
                errors.append(f"{task} E2E missing artifact {key}")
        if artifact.get("round_trip_validated") is not True or artifact.get("csv_projection_validated") is not True or artifact.get("db_semantic_match") is not True:
            errors.append(f"{task} E2E artifact verification booleans are not validated")
        else:
            try:
                jsonl = Path(str(artifact["jsonl_path"]))
                csv = Path(str(artifact["csv_path"]))
                if hashlib.sha256(jsonl.read_bytes()).hexdigest() != artifact["jsonl_sha256"]:
                    raise PipelineArtifactError("JSONL checksum mismatch")
                if hashlib.sha256(csv.read_bytes()).hexdigest() != artifact["csv_sha256"]:
                    raise PipelineArtifactError("CSV checksum mismatch")
                verified = PipelineArtifactWriter(jsonl.parent).verify_artifact_pair(
                    jsonl,
                    csv,
                    expected_run_id=str(row.get("run_id")),
                    expected_config_version=str(row.get("config_version", "")),
                )
                if verified.record_count != row.get("selected_count"):
                    raise PipelineArtifactError("artifact selected count mismatch")
                records = PipelineArtifactWriter(jsonl.parent).read_jsonl(jsonl)
                if row.get("task") != task:
                    raise PipelineArtifactError("evidence slot task mismatch")
                for record in records:
                    if record.frame.dataset_id != row.get("dataset_id") or record.perception_output.task_type.value != task:
                        raise PipelineArtifactError("artifact task/dataset mismatch")
                    model = row.get("model") if isinstance(row.get("model"), dict) else {}
                    profile = validate_production_profile(
                        task=PerceptionTask(task), model_family=str(model.get("model_family")),
                        model_id=str(model.get("model_id")),
                        declared_uncertainty_method=str(row.get("uncertainty_method")),
                    )
                    encoder = row.get("encoder") if isinstance(row.get("encoder"), dict) else {}
                    if (record.provenance.model_id != model.get("model_id") or record.provenance.model_family != model.get("model_family") or record.provenance.model_version != model.get("model_version") or record.provenance.checkpoint_ref != model.get("checkpoint_ref") or record.provenance.config_hash != model.get("config_hash") or record.provenance.encoder_name != encoder.get("encoder_name") or record.provenance.encoder_version != encoder.get("encoder_version") or record.provenance.config_version != row.get("config_version") or record.uncertainty_result is None or record.uncertainty_result.method != profile.uncertainty_method):
                        raise PipelineArtifactError("artifact model/uncertainty identity mismatch")
            except Exception as exc:
                errors.append(f"{task} E2E artifact verification failed: {exc}")
    for task, path in benchmark_paths.items():
        try:
            payload = _load(path)
            if payload.get("schema_version") != "s3-benchmark-report/1.0":
                raise ValueError("benchmark schema is not s3-benchmark-report/1.0")
            rows = payload.get("rows")
            if not isinstance(rows, list):
                raise ValueError("benchmark report rows must be a list")
            production = [candidate for candidate in rows if isinstance(candidate, dict) and candidate.get("benchmark_mode") == "production_pipeline" and candidate.get("evidence_level") == "REAL" and candidate.get("task") == task]
            if len(production) != 1:
                raise ValueError("benchmark report must contain exactly one production_pipeline row")
            row = production[0]
        except Exception as exc:
            errors.append(f"{task} benchmark: {exc}")
            continue
        if row.get("benchmark_mode") != "production_pipeline" or row.get("evidence_level") != "REAL":
            errors.append(f"{task} benchmark is not production_pipeline")
        for key in ("dataset_loaded", "model_inference_executed", "uncertainty_executed"):
            if row.get(key) is not True:
                errors.append(f"{task} benchmark {key} is not true")
        if str(row.get("uncertainty_method", "")).upper() == "MC_DROPOUT":
            errors.append(f"{task} benchmark uses legacy MC_DROPOUT")
        try:
            validate_production_profile(
                task=PerceptionTask(task), model_family=str(row.get("model_family")),
                model_id=str(row.get("model_id")), declared_uncertainty_method=str(row.get("uncertainty_method")),
            )
        except ValueError as error:
            errors.append(f"{task} benchmark uncertainty route is not authoritative: {error}")
        for key in ("dataset_id", "model_id", "seed", "top_k", "repeats", "run_ids", "warmup_run_ids"):
            if key not in row:
                errors.append(f"{task} benchmark missing {key}")
        stage_timing = row.get("stage_timing")
        required_stages = {"INGESTION", "QUALITY", "PERCEPTION", "EMBEDDING", "SCORING", "SELECTION", "PERSISTENCE"}
        if not isinstance(stage_timing, dict) or set(stage_timing) != required_stages:
            errors.append(f"{task} benchmark stage_timing must contain exactly seven stages")
        else:
            for stage, values in stage_timing.items():
                if not isinstance(values, dict) or any(
                    not _is_non_negative_number(values.get(key)) for key in ("mean", "median", "p95")
                ) or type(values.get("sample_count")) is not int or values.get("sample_count") != row.get("repeats") or values.get("sample_count") < 1:
                    errors.append(f"{task} benchmark stage timing invalid for {stage}")
        repeats, warmup = row.get("repeats"), row.get("warmup")
        if not _is_positive_int(repeats):
            errors.append(f"{task} benchmark repeats must be an integer >= 1")
        if not _is_non_negative_int(warmup):
            errors.append(f"{task} benchmark warmup must be an integer >= 0")
        run_ids, warmup_ids = row.get("run_ids"), row.get("warmup_run_ids")
        if _is_positive_int(repeats) and not _valid_run_id_list(run_ids, expected_length=repeats):
            errors.append(f"{task} benchmark run_ids are not unique measured repeats")
        if _is_non_negative_int(warmup) and not _valid_run_id_list(warmup_ids, expected_length=warmup):
            errors.append(f"{task} benchmark warmup_run_ids are invalid")
        if isinstance(run_ids, list) and isinstance(warmup_ids, list) and set(run_ids) & set(warmup_ids):
            errors.append(f"{task} benchmark measured and warmup run IDs overlap")
        if not _is_sha256(row.get("config_hash")):
            errors.append(f"{task} benchmark config_hash is not SHA-256")
        if not _is_sha256(row.get("uncertainty_config_hash")):
            errors.append(f"{task} benchmark uncertainty_config_hash is not SHA-256")
        for metric in ("fps", "runtime_per_1000_frames_seconds"):
            if not _is_positive_number(row.get(metric)):
                errors.append(f"{task} benchmark invalid {metric}")
        if not _is_positive_int(row.get("frame_count")):
            errors.append(f"{task} benchmark invalid frame_count")
        total_timing = row.get("total_timing")
        if not isinstance(total_timing, dict):
            errors.append(f"{task} benchmark missing total_timing")
        elif any(not _is_non_negative_number(total_timing.get(key)) for key in ("mean", "median", "p95")):
            errors.append(f"{task} benchmark invalid total_timing")
        resources = row.get("resources")
        if not isinstance(resources, dict) or set(resources) != _REQUIRED_RESOURCES:
            errors.append(f"{task} benchmark resources must contain exactly {sorted(_REQUIRED_RESOURCES)}")
        else:
            for name, resource in resources.items():
                if not isinstance(resource, dict):
                    errors.append(f"{task} benchmark invalid resource {name}")
                elif resource.get("measurement_status") == "MEASURED" and not _is_non_negative_number(resource.get("value")):
                    errors.append(f"{task} benchmark measured resource {name} is invalid")
                elif resource.get("measurement_status") == "NOT_MEASURED" and resource.get("value") is not None:
                    errors.append(f"{task} benchmark unavailable resource {name} has a value")
                elif resource.get("measurement_status") not in {"MEASURED", "NOT_MEASURED"}:
                    errors.append(f"{task} benchmark resource {name} has invalid measurement_status")
    return errors


def validate_final(
    e2e_paths: dict[str, Path], benchmark_paths: dict[str, Path], *, live_run_verifier: LiveRunVerifier
) -> list[str]:
    errors = validate_structure(e2e_paths, benchmark_paths)
    for task, path in e2e_paths.items():
        try:
            row = _load(path)
            errors.extend(f"{task} E2E {error}" for error in live_run_verifier.verify_e2e(run_id=str(row.get("run_id")), row=row))
        except Exception as error:
            errors.append(f"{task} E2E live verification failed: {error}")
    for task, path in benchmark_paths.items():
        try:
            payload = _load(path)
            rows = payload.get("rows", [])
            candidates = [row for row in rows if isinstance(row, dict) and row.get("benchmark_mode") == "production_pipeline" and row.get("evidence_level") == "REAL" and row.get("task") == task]
            if len(candidates) == 1:
                for run_id in candidates[0].get("run_ids", []):
                    errors.extend(f"{task} benchmark {error}" for error in live_run_verifier.verify_benchmark(run_id=str(run_id), row=candidates[0]))
        except Exception as error:
            errors.append(f"{task} benchmark live verification failed: {error}")
    return errors


def validate(e2e_paths: dict[str, Path], benchmark_paths: dict[str, Path]) -> list[str]:
    """Backward-compatible structural validator; CLI always uses final validation."""
    return validate_structure(e2e_paths, benchmark_paths)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("detection", "segmentation", "depth"):
        parser.add_argument(f"--{name}-e2e", required=True, type=Path)
        parser.add_argument(f"--{name}-benchmark", required=True, type=Path)
    parser.add_argument("--database", required=True, type=Path)
    args = parser.parse_args(argv)
    e2e = {name: getattr(args, f"{name}_e2e") for name in ("detection", "segmentation", "depth")}
    benchmarks = {name: getattr(args, f"{name}_benchmark") for name in ("detection", "segmentation", "depth")}
    errors = validate_final(e2e, benchmarks, live_run_verifier=LiveRunVerifier(args.database))
    if errors:
        print("SPRINT3_EXIT_GATE: FAIL")
        print("\n".join(f"- {error}" for error in errors))
        return 1
    print("SPRINT3_EXIT_GATE: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
