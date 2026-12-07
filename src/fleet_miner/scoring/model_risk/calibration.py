"""Explicit, local MVP calibration artifact lifecycle for model-risk methods."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean
from typing import Literal

from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.scoring.model_risk.contracts import CalibrationIdentity, LIUSClassParameters, ModelRiskIdentity
from fleet_miner.scoring.normalization import FrozenECDFNormalizer


class CalibrationArtifactError(ValueError):
    """Raised for incompatible, missing, or malformed calibration artifacts."""


@dataclass(frozen=True, slots=True)
class CalibrationArtifactIdentity:
    task: PerceptionTask
    dataset_id: str
    method: str
    model: ModelRiskIdentity
    checkpoint_ref: str | None
    split_hash: str
    calibration_config_version: str
    calibration_config_hash: str | None = None
    checkpoint_fingerprint: str | None = None
    artifact_version: str = "fleet-miner-calibration/1"

    def __post_init__(self) -> None:
        if not isinstance(self.task, PerceptionTask):
            raise TypeError("task must be a PerceptionTask")
        for field_name in (
            "dataset_id",
            "method",
            "split_hash",
            "calibration_config_version",
            "artifact_version",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if self.checkpoint_ref is not None and (
            not isinstance(self.checkpoint_ref, str) or not self.checkpoint_ref.strip()
        ):
            raise ValueError("checkpoint_ref must be a non-empty string when provided")
        if self.calibration_config_hash is not None and (
            not isinstance(self.calibration_config_hash, str)
            or not self.calibration_config_hash.strip()
        ):
            raise ValueError("calibration_config_hash must be a non-empty string when provided")
        if self.checkpoint_fingerprint is not None and (
            not isinstance(self.checkpoint_fingerprint, str)
            or not self.checkpoint_fingerprint.strip()
        ):
            raise ValueError("checkpoint_fingerprint must be a non-empty string when provided")
        if not isinstance(self.model, ModelRiskIdentity):
            raise TypeError("model must be a ModelRiskIdentity")

    @property
    def artifact_id(self) -> str:
        return hashlib.sha256(_canonical(self._payload()).encode()).hexdigest()

    def to_model_risk_identity(self) -> CalibrationIdentity:
        return CalibrationIdentity(self.artifact_id, self.dataset_id, self.method, self.model)

    def with_fit_parameters(
        self,
        parameters: Mapping[str, object],
    ) -> CalibrationArtifactIdentity:
        """Bind a builder's material fit configuration into the artifact identity."""

        return replace(
            self,
            calibration_config_hash=hashlib.sha256(_canonical(dict(parameters)).encode()).hexdigest(),
        )

    def _payload(self) -> dict[str, object]:
        return {
            "task": self.task.value,
            "dataset_id": self.dataset_id,
            "method": self.method,
            "model_id": self.model.model_id,
            "model_version": self.model.model_version,
            "model_config_hash": self.model.config_hash,
            "method_config_version": self.model.method_config_version,
            "checkpoint_ref": self.checkpoint_ref,
            "checkpoint_fingerprint": self.checkpoint_fingerprint,
            "split_hash": self.split_hash,
            "calibration_config_version": self.calibration_config_version,
            "calibration_config_hash": self.calibration_config_hash,
            "artifact_version": self.artifact_version,
        }


@dataclass(frozen=True, slots=True)
class CalibrationArtifact:
    identity: CalibrationArtifactIdentity
    kind: Literal["lius", "segmentation_gmm", "depth_ecdf"]
    payload: dict[str, object]
    split_manifest: dict[str, object] | None = None


class LocalCalibrationRepository:
    """Safe JSON repository: loads only an artifact matching its full identity."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def save(self, artifact: CalibrationArtifact) -> Path:
        self._root.mkdir(parents=True, exist_ok=True)
        path = self._root / f"{artifact.identity.artifact_id}.json"
        payload = _canonical_artifact(artifact)
        if path.exists():
            try:
                existing = path.read_text(encoding="utf-8")
            except OSError as error:
                raise CalibrationArtifactError("unable to read existing calibration artifact") from error
            if existing != payload:
                raise CalibrationArtifactError("calibration artifact conflicts with immutable identity")
            return path
        path.write_text(payload, encoding="utf-8")
        return path

    def load(self, identity: CalibrationArtifactIdentity) -> CalibrationArtifact | None:
        path = self._root / f"{identity.artifact_id}.json"
        if not path.exists():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if value.get("artifact_id") != identity.artifact_id or value.get("identity") != identity._payload():
                raise CalibrationArtifactError("calibration artifact identity mismatch")
            kind = value.get("kind")
            if kind not in {"lius", "segmentation_gmm", "depth_ecdf"}:
                raise CalibrationArtifactError("unsupported calibration artifact kind")
            artifact = CalibrationArtifact(
                identity=identity,
                kind=kind,
                payload=_restore_payload(value["payload"]),
                split_manifest=_restore_mapping(value.get("split_manifest")),
            )
            validate_calibration_artifact(artifact)
            return artifact
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            if isinstance(error, CalibrationArtifactError):
                raise
            raise CalibrationArtifactError("malformed calibration artifact") from error

    def find_compatible(
        self,
        *,
        task: PerceptionTask,
        method: str,
        model: ModelRiskIdentity,
        checkpoint_ref: str | None,
        calibration_config_version: str,
        calibration_config_hash: str | None = None,
    ) -> tuple[CalibrationArtifact, ...]:
        """Discover compatible immutable artifacts without guessing split_hash."""
        return tuple(
            artifact
            for artifact in self.find_candidates(
                task=task,
                method=method,
                model_id=model.model_id,
                model_version=model.model_version,
                method_config_version=model.method_config_version,
                checkpoint_ref=checkpoint_ref,
                calibration_config_version=calibration_config_version,
                calibration_config_hash=calibration_config_hash,
            )
            if artifact.identity.model == model
        )

    def find_candidates(
        self,
        *,
        task: PerceptionTask,
        method: str,
        model_id: str,
        model_version: str,
        method_config_version: str,
        checkpoint_ref: str | None,
        calibration_config_version: str,
        calibration_config_hash: str | None = None,
    ) -> tuple[CalibrationArtifact, ...]:
        """Find valid artifacts using stable identity fields except model config hash."""
        if not self._root.is_dir():
            return ()
        matches: list[CalibrationArtifact] = []
        for path in sorted(self._root.glob("*.json")):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                raw = value.get("identity")
                if not isinstance(raw, dict):
                    continue
                candidate_model = ModelRiskIdentity(
                    model_id=str(raw["model_id"]),
                    model_version=str(raw["model_version"]),
                    config_hash=str(raw["model_config_hash"]),
                    method_config_version=str(raw["method_config_version"]),
                )
                if (
                    raw.get("task") != task.value
                    or raw.get("method") != method
                    or raw.get("checkpoint_ref") != checkpoint_ref
                    or raw.get("calibration_config_version") != calibration_config_version
                    or candidate_model.model_id != model_id
                    or candidate_model.model_version != model_version
                    or candidate_model.method_config_version != method_config_version
                    or (
                        calibration_config_hash is not None
                        and raw.get("calibration_config_hash") != calibration_config_hash
                    )
                ):
                    continue
                identity = CalibrationArtifactIdentity(
                    task=task,
                    dataset_id=str(raw["dataset_id"]),
                    method=method,
                    model=candidate_model,
                    checkpoint_ref=checkpoint_ref,
                    split_hash=str(raw["split_hash"]),
                    calibration_config_version=calibration_config_version,
                    calibration_config_hash=raw.get("calibration_config_hash"),
                    checkpoint_fingerprint=raw.get("checkpoint_fingerprint"),
                    artifact_version=str(raw.get("artifact_version", "fleet-miner-calibration/1")),
                )
                if value.get("artifact_id") != identity.artifact_id or path.stem != identity.artifact_id:
                    continue
                kind = value.get("kind")
                if kind not in {"lius", "segmentation_gmm", "depth_ecdf"}:
                    continue
                matches.append(
                    CalibrationArtifact(
                        identity=identity,
                        kind=kind,
                        payload=_restore_payload(value["payload"]),
                        split_manifest=_restore_mapping(value.get("split_manifest")),
                    )
                )
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
        return tuple(matches)


class CalibrationService:
    """Explicit fit/persist boundary; normal uncertainty scoring only loads artifacts."""

    def __init__(self, repository: LocalCalibrationRepository) -> None:
        self._repository = repository

    def save(
        self,
        artifact: CalibrationArtifact,
        *,
        split_manifest: Mapping[str, object],
    ) -> Path:
        if split_manifest.get("dataset_id") != artifact.identity.dataset_id:
            raise CalibrationArtifactError("split manifest dataset does not match calibration artifact")
        if split_manifest.get("split_hash") != artifact.identity.split_hash:
            raise CalibrationArtifactError("split manifest hash does not match calibration artifact")
        return self._repository.save(
            replace(artifact, split_manifest=dict(split_manifest))
        )

    def load(self, identity: CalibrationArtifactIdentity) -> CalibrationArtifact | None:
        return self._repository.load(identity)


@dataclass(frozen=True, slots=True)
class LIUSCalibrationExample:
    class_id: int
    confidence: float
    pre_nms_count: int
    matched_iou: float


class LIUSCalibrationBuilder:
    """Fits the scorer's three logistic coefficients only from calibration examples."""

    def fit(self, *, identity: CalibrationArtifactIdentity, examples: tuple[LIUSCalibrationExample, ...], tau_tp: float, minimum_samples: int = 2) -> CalibrationArtifact:
        if identity.method != "lius" or identity.task is not PerceptionTask.DETECTION:
            raise CalibrationArtifactError("LIUS identity must be detection/lius")
        if not 0 <= tau_tp <= 1 or minimum_samples < 2:
            raise CalibrationArtifactError("invalid LIUS calibration configuration")
        identity = self.expected_identity(identity, tau_tp=tau_tp, minimum_samples=minimum_samples)
        classes: dict[str, object] = {}
        for class_id in sorted({item.class_id for item in examples}):
            values = [item for item in examples if item.class_id == class_id]
            labels = [item.matched_iou >= tau_tp for item in values]
            if len(values) < minimum_samples or len(set(labels)) < 2:
                continue
            beta = _fit_logistic(tuple((_lius_features(item), float(label)) for item, label in zip(values, labels, strict=True)))
            classes[str(class_id)] = {"class_id": class_id, "sample_count": len(values), "positive_count": sum(labels), "negative_count": len(values) - sum(labels), "beta0": beta[0], "beta1": beta[1], "beta2": beta[2], "tau_tp": tau_tp, "feature_version": "lius-log1p-count-logit-confidence-v1"}
        return CalibrationArtifact(identity=identity, kind="lius", payload={"classes": classes})

    @staticmethod
    def expected_identity(
        identity: CalibrationArtifactIdentity, *, tau_tp: float = 0.5, minimum_samples: int = 2
    ) -> CalibrationArtifactIdentity:
        return identity.with_fit_parameters(
            {
                "feature_version": "lius-log1p-count-logit-confidence-v1",
                "minimum_samples": minimum_samples,
                "tau_tp": tau_tp,
            }
        )


class FrozenCalibrationProviders:
    """Adapters from persisted artifacts to existing LIUS/GMM/ECDF provider protocols."""

    def __init__(self, artifact: CalibrationArtifact) -> None:
        self.artifact = artifact

    def get(self, calibration: CalibrationIdentity, class_id: int | None = None) -> object | None:
        if calibration != self.artifact.identity.to_model_risk_identity():
            return None
        if self.artifact.kind == "lius":
            if class_id is None:
                return None
            raw = self.artifact.payload.get("classes", {}).get(str(class_id))
            if not isinstance(raw, dict):
                return None
            return LIUSClassParameters(class_id=int(raw["class_id"]), beta0=float(raw["beta0"]), beta1=float(raw["beta1"]), beta2=float(raw["beta2"]), ontology_version="calibration-v1", calibration=calibration)
        if self.artifact.kind == "depth_ecdf":
            values = tuple(float(value) for value in self.artifact.payload["reference_scores"])
            return FrozenECDFNormalizer(calibration_id=calibration.calibration_id, sorted_reference_scores=tuple(sorted(values)), method=self.artifact.kind)
        if self.artifact.kind == "segmentation_gmm":
            values = tuple(float(value) for value in self.artifact.payload["reference_nll"])
            return FrozenECDFNormalizer(calibration_id=calibration.calibration_id, sorted_reference_scores=tuple(sorted(values)), method=self.artifact.kind)
        return None

    def score_nll(self, features: tuple[float, ...], calibration: CalibrationIdentity) -> float | None:
        if calibration != self.artifact.identity.to_model_risk_identity() or self.artifact.kind != "segmentation_gmm":
            return None
        payload = self.artifact.payload
        if payload.get("feature_schema_version") != "SEG_GMM_ALL_SCHEMA_V1":
            means = payload.get("means")
            variances = payload.get("variances")
            if not isinstance(means, list | tuple) or not isinstance(variances, list | tuple) or len(features) != len(means):
                return None
            return 0.5 * sum(
                math.log(2 * math.pi * max(float(variance), 1e-12))
                + ((float(value) - float(center)) ** 2 / max(float(variance), 1e-12))
                for value, center, variance in zip(features, means, variances, strict=True)
            )
        means = payload.get("means")
        covariances = payload.get("covariances")
        weights = payload.get("weights")
        scaler_mean = payload.get("scaler_mean")
        scaler_scale = payload.get("scaler_scale")
        if not all(isinstance(item, list | tuple) for item in (means, covariances, weights, scaler_mean, scaler_scale)):
            return None
        if len(features) != 16 or len(scaler_mean) != 16 or len(scaler_scale) != 16:
            return None
        if len(means) != len(covariances) or len(means) != len(weights) or not means:
            return None
        standardized = [
            (float(value) - float(center)) / (float(scale) if float(scale) != 0 else 1.0)
            for value, center, scale in zip(features, scaler_mean, scaler_scale, strict=True)
        ]
        log_terms: list[float] = []
        for weight, center, variance in zip(weights, means, covariances, strict=True):
            if len(center) != 16 or len(variance) != 16 or float(weight) <= 0:
                return None
            log_density = math.log(float(weight))
            for value, mean_value, variance_value in zip(standardized, center, variance, strict=True):
                variance_float = max(float(variance_value), 1e-12)
                log_density += -0.5 * (math.log(2 * math.pi * variance_float) + ((value - float(mean_value)) ** 2 / variance_float))
            log_terms.append(log_density)
        maximum = max(log_terms)
        return -(maximum + math.log(sum(math.exp(value - maximum) for value in log_terms)))


class SegmentationCalibrationBuilder:
    def fit(
        self,
        *,
        identity: CalibrationArtifactIdentity,
        features: tuple[tuple[float, ...], ...],
        feature_config: Mapping[str, object] | None = None,
    ) -> CalibrationArtifact:
        if identity.method != "pixel_entropy_gmm_all" or identity.task is not PerceptionTask.SEGMENTATION or not features:
            raise CalibrationArtifactError("segmentation calibration requires non-empty segmentation features")
        dimension = len(features[0])
        if not dimension or any(len(item) != dimension for item in features):
            raise CalibrationArtifactError("segmentation feature dimensions must match")
        if any(not math.isfinite(value) for item in features for value in item):
            raise CalibrationArtifactError("segmentation calibration features must be finite")
        if dimension != 16:
            # Preserve the legacy builder contract for existing callers.  The
            # production GMM-All path is selected only for the canonical 16-D
            # schema below; legacy artifacts remain incompatible at runtime.
            means = tuple(mean(item[index] for item in features) for index in range(dimension))
            variances = tuple(max(1e-12, sum((item[index] - means[index]) ** 2 for item in features) / len(features)) for index in range(dimension))
            nll = tuple(0.5 * sum(math.log(2 * math.pi * variance) + ((value - center) ** 2 / variance) for value, center, variance in zip(item, means, variances, strict=True)) for item in features)
            identity = identity.with_fit_parameters({"component_count": 1, "feature_schema_version": "spatial-entropy-v1"})
            return CalibrationArtifact(identity=identity, kind="segmentation_gmm", payload={"component_count": 1, "feature_schema_version": "spatial-entropy-v1", "means": means, "variances": variances, "reference_nll": nll})
        configured_features = dict(feature_config or {"ignore_class_ids": [], "background_class_ids": []})
        fit_config = self.fit_parameters(configured_features)
        identity = identity.with_fit_parameters(fit_config)
        try:
            from sklearn.mixture import GaussianMixture
            from sklearn.preprocessing import StandardScaler
        except ImportError as exc:
            raise CalibrationArtifactError("scikit-learn is required for offline segmentation GMM fitting") from exc
        scaler = StandardScaler()
        scaled = scaler.fit_transform(features)
        candidates = [k for k in (1, 2, 3, 4, 5) if k <= len(features)]
        if not candidates:
            raise CalibrationArtifactError("segmentation calibration requires at least one sample")
        fitted = []
        for component_count in candidates:
            estimator = GaussianMixture(
                n_components=component_count,
                covariance_type="diag",
                random_state=42,
                n_init=5,
                reg_covar=1e-6,
                max_iter=500,
            )
            estimator.fit(scaled)
            fitted.append((estimator.bic(scaled), component_count, estimator))
        _, _, best = min(fitted, key=lambda item: (item[0], item[1]))
        reference_nll = tuple(float(-best.score(sample.reshape(1, -1))) for sample in scaled)
        payload = {
            **fit_config,
            "feature_config": configured_features,
            "feature_config_hash": identity.calibration_config_hash,
            "scaler_mean": [float(value) for value in scaler.mean_],
            "scaler_scale": [float(value) for value in scaler.scale_],
            "component_count": int(best.n_components),
            "weights": [float(value) for value in best.weights_],
            "means": [[float(value) for value in row] for row in best.means_],
            "covariances": [[float(value) for value in row] for row in best.covariances_],
            "reference_nll": list(reference_nll),
        }
        return CalibrationArtifact(identity=identity, kind="segmentation_gmm", payload=payload)

    @staticmethod
    def fit_parameters(configured_features: Mapping[str, object] | None = None) -> dict[str, object]:
        configured_features = dict(configured_features or {"ignore_class_ids": [], "background_class_ids": []})
        return {
            "feature_schema_version": "SEG_GMM_ALL_SCHEMA_V1",
            "feature_names": [
                "AVG", "PLM_10", "PLM_20", "PLM_50", "ATA_0_3", "ATA_0_5", "ATA_0_7",
                "AQA_0.60", "AQA_0.75", "AQA_0.90", "BCA", "ICA", "QFR", "MOR", "EDS", "ENT",
            ],
            "candidate_k": [1, 2, 3, 4, 5],
            "covariance_type": "diag",
            "random_state": 42,
            "n_init": 5,
            "reg_covar": 1e-6,
            "max_iter": 500,
            "feature_config": configured_features,
        }


class DepthCalibrationBuilder:
    def fit(self, *, identity: CalibrationArtifactIdentity, raw_scores: tuple[float, ...]) -> CalibrationArtifact:
        if identity.method != "tta_relative_disagreement" or identity.task is not PerceptionTask.DEPTH or not raw_scores:
            raise CalibrationArtifactError("depth calibration requires non-empty raw scores")
        if any(not math.isfinite(item) for item in raw_scores):
            raise CalibrationArtifactError("depth calibration scores must be finite")
        identity = self.expected_identity(identity)
        return CalibrationArtifact(identity=identity, kind="depth_ecdf", payload={"reference_scores": tuple(sorted(raw_scores))})

    @staticmethod
    def expected_identity(identity: CalibrationArtifactIdentity) -> CalibrationArtifactIdentity:
        return identity.with_fit_parameters({"normalization": "ecdf-v1"})


def _lius_features(item: LIUSCalibrationExample) -> tuple[float, float]:
    confidence = min(max(float(item.confidence), 1e-6), 1 - 1e-6)
    return math.log1p(item.pre_nms_count), math.log(confidence / (1 - confidence))


def _fit_logistic(samples: tuple[tuple[tuple[float, float], float], ...]) -> tuple[float, float, float]:
    beta = [0.0, 0.0, 0.0]
    for _ in range(200):
        gradient = [0.0, 0.0, 0.0]
        for (x1, x2), label in samples:
            probability = 1 / (1 + math.exp(-max(-30.0, min(30.0, beta[0] + beta[1] * x1 + beta[2] * x2))))
            error = probability - label
            for index, value in enumerate((1.0, x1, x2)):
                gradient[index] += error * value
        for index in range(3):
            beta[index] -= 0.1 * gradient[index] / len(samples)
    return tuple(beta)  # type: ignore[return-value]


def _canonical(value: object) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _canonical_artifact(artifact: CalibrationArtifact) -> str:
    return _canonical(
        {
            "identity": artifact.identity._payload(),
            "artifact_id": artifact.identity.artifact_id,
            "kind": artifact.kind,
            "payload": artifact.payload,
            "split_manifest": artifact.split_manifest,
        }
    )


def validate_calibration_artifact(artifact: CalibrationArtifact) -> None:
    expected = {
        "lius": (PerceptionTask.DETECTION, "lius"),
        "segmentation_gmm": (PerceptionTask.SEGMENTATION, "pixel_entropy_gmm_all"),
        "depth_ecdf": (PerceptionTask.DEPTH, "tta_relative_disagreement"),
    }
    task_method = expected.get(artifact.kind)
    if task_method != (artifact.identity.task, artifact.identity.method):
        raise CalibrationArtifactError("calibration artifact kind does not match identity")
    if artifact.kind == "lius" and not isinstance(artifact.payload.get("classes"), dict):
        raise CalibrationArtifactError("LIUS calibration artifact has invalid classes")
    if artifact.kind == "segmentation_gmm" and not isinstance(artifact.payload.get("reference_nll"), tuple):
        raise CalibrationArtifactError("segmentation calibration artifact has invalid reference scores")
    if artifact.kind == "depth_ecdf" and not isinstance(artifact.payload.get("reference_scores"), tuple):
        raise CalibrationArtifactError("depth calibration artifact has invalid reference scores")


def _restore_payload(value: object) -> dict[str, object]:
    """Restore immutable numeric sequences after JSON's list conversion."""

    if not isinstance(value, dict):
        raise CalibrationArtifactError("calibration artifact payload must be an object")
    payload = dict(value)
    for key in ("means", "variances", "reference_nll", "reference_scores"):
        if key in payload:
            raw = payload[key]
            if not isinstance(raw, list):
                raise CalibrationArtifactError(f"calibration artifact {key} must be an array")
            payload[key] = tuple(raw)
    return payload


def _restore_mapping(value: object) -> dict[str, object] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise CalibrationArtifactError("calibration split_manifest must be an object")
    return dict(value)
