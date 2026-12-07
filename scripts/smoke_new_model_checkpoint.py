"""Run one local production prediction for an available newly integrated model.

No checkpoint downloads or calibration writes are performed.  The command is
intended for a user-provided local checkpoint before portable release.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from fleet_miner.application.model_factory import ProductionModelFactoryRegistry  # noqa: E402
from fleet_miner.application.model_verification import ModelVerificationService  # noqa: E402
from fleet_miner.application.ports import ModelConfigCommand, VerifyModelCommand  # noqa: E402
from fleet_miner.application.production_profiles import get_production_profile_by_model_id  # noqa: E402
from fleet_miner.application.production_services import ProductionCalibrationResolver, ProductionUncertaintyResolver  # noqa: E402
from fleet_miner.domain.models import FrameRecord  # noqa: E402


_AVAILABLE_NEW_MODELS = frozenset({
    "segformer-b1-ade512", "segformer-b2-ade512", "segformer-b3-ade512", "segformer-b4-ade512",
    "depth-anything-v2-base", "depth-anything-v2-large",
    "deeplabv3-resnet50", "deeplabv3-resnet101", "deeplabv3-mobilenet-v3-large",
})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True, choices=sorted(_AVAILABLE_NEW_MODELS))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--device", default="CPU", choices=("CPU", "CUDA", "MPS", "AUTO"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts") / "smoke-new-model")
    args = parser.parse_args(argv)
    try:
        checkpoint = args.checkpoint.expanduser().resolve()
        image = args.image.expanduser().resolve()
        if not image.is_file():
            raise ValueError(f"image does not exist: {image}")
        profile = get_production_profile_by_model_id(args.model_id)
        if args.model_id not in _AVAILABLE_NEW_MODELS or not profile.available:
            raise ValueError(f"model is not an available new profile: {args.model_id}")
        verification = ModelVerificationService(default_device=args.device).verify(
            VerifyModelCommand(args.model_id, str(checkpoint), args.device, profile.task)
        )
        if not verification.verified:
            raise ValueError(f"verification failed [{verification.blocker_code}]: {verification.blocker_reason}")
        model = ModelConfigCommand(
            model_version=profile.version, device=args.device, batch_size=1,
            perception_task=profile.task, model_id=args.model_id, model_family=profile.model_family,
            checkpoint_ref=str(checkpoint), uncertainty_method=profile.uncertainty_method,
        )
        adapter = ProductionModelFactoryRegistry(artifact_root=args.artifact_dir, default_device=args.device).resolve(model)
        if adapter.model_id != args.model_id or adapter.capabilities.task_type is not profile.task:
            raise ValueError("factory did not resolve the exact canonical perception adapter")
        frame = FrameRecord(dataset_id="smoke", frame_id="smoke-1", native_id="smoke-1", image_uri=image.as_uri())
        output = adapter.predict(frame)
        if output.task_type is not profile.task:
            raise ValueError("perception output does not satisfy the canonical task contract")
        risk = ProductionUncertaintyResolver().resolve(model=model, capabilities=adapter.capabilities, perception_adapter=adapter)
        calibration, _ = ProductionCalibrationResolver().resolve(model=model, method=profile.uncertainty_method or "")
        calibration_status = "ready" if calibration is not None else "uncalibrated (no local L calibration configured)"
        print(f"model_id={args.model_id}")
        print(f"output_task={output.task_type.value}")
        print(f"risk_method={risk.method}")
        print(f"calibration_status={calibration_status}")
    except Exception as error:
        print(f"NEW_MODEL_CHECKPOINT_SMOKE: FAIL\n{error}", file=sys.stderr)
        return 1
    print("NEW_MODEL_CHECKPOINT_SMOKE: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
