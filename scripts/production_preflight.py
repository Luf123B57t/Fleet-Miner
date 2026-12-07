"""Run the create-run validation checks without loading models or performing inference."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from fleet_miner.api.schemas import CreateRunRequest  # noqa: E402
from fleet_miner.application.preflight import build_production_run_preflight_validator  # noqa: E402
from fleet_miner.config import Settings  # noqa: E402
from fleet_miner.storage.database import connect_database_readonly  # noqa: E402
from fleet_miner.storage.repositories import DatasetRepository  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-config", type=Path)
    parser.add_argument("--check-cuda", action="store_true")
    args = parser.parse_args(argv)
    try:
        settings = Settings()
        database_path = Path(settings.database_url.removeprefix("sqlite:///"))
        print(f"python={platform.python_version()}")
        print(f"repo={REPO_ROOT}")
        print(f"database={database_path}")
        print(f"artifact_dir={settings.artifact_dir}")
        print(f"calibration_dir={settings.calibration_dir}")
        print(f"embedding_checkpoint={settings.embedding_checkpoint_ref}")
        print(f"device={settings.device}")
        if not database_path.exists():
            raise ValueError(f"database does not exist (read-only preflight): {database_path}")
        checkpoint = Path(settings.embedding_checkpoint_ref).expanduser()
        if not checkpoint.is_file():
            raise ValueError("EMBEDDING_CHECKPOINT_REF must point to a local file")
        if args.run_config:
            payload = json.loads(args.run_config.read_text(encoding="utf-8"))
            try:
                request = CreateRunRequest.model_validate(payload)
            except Exception:
                print("run_config_shape=FAIL")
                raise
            print("run_config_shape=PASS")
            database = Path(settings.database_url.removeprefix("sqlite:///"))
            connection = connect_database_readonly(str(database))
            validator = build_production_run_preflight_validator(
                datasets=DatasetRepository(connection), settings=settings
            )
            try:
                validator(request.to_command())
            except Exception as error:
                print("production_preflight=FAIL")
                raise error
            finally:
                connection.close()
            print("production_preflight=PASS")
        if args.check_cuda and settings.device == "cuda":
            import torch

            if not torch.cuda.is_available():
                raise ValueError("configured CUDA device is unavailable")
            print(f"cuda_device={torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"SPRINT3_PREFLIGHT: FAIL\n{exc}", file=sys.stderr)
        return 1
    print("SPRINT3_PREFLIGHT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
