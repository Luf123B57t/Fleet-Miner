"""Domain enum values shared by Foundation and the canonical AI contract."""

from enum import StrEnum


class CameraChannel(StrEnum):
    FRONT = "front"
    FRONT_LEFT = "front_left"
    FRONT_RIGHT = "front_right"
    BACK = "back"
    BACK_LEFT = "back_left"
    BACK_RIGHT = "back_right"


class ReviewDecision(StrEnum):
    PENDING = "PENDING"
    APPROVE = "APPROVE"
    REJECT = "REJECT"


class SelectionStrategy(StrEnum):
    RANDOM = "random"
    TEMPORAL = "temporal"
    UNCERTAINTY = "uncertainty"
    HYBRID = "hybrid"


class RunStatus(StrEnum):
    CREATED = "created"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class BatchStatus(StrEnum):
    """The complete MVP batch lifecycle."""

    DRAFT = "DRAFT"
    LOCKED = "LOCKED"


class IntegrationStatus(StrEnum):
    ENABLED = "enabled"
    DISABLED = "disabled"
    NOT_CONFIGURED = "not_configured"


class QualityStatus(StrEnum):
    PASS = "PASS"
    DROP = "DROP"
    UNKNOWN = "UNKNOWN"


class ProcessingStatus(StrEnum):
    SUCCESS = "SUCCESS"
    NO_DETECTION = "NO_DETECTION"
    QUALITY_REJECTED = "QUALITY_REJECTED"
    SELECTION_REJECTED = "SELECTION_REJECTED"
    FAILED = "FAILED"


class UncertaintyMethod(StrEnum):
    MC_DROPOUT = "MC_DROPOUT"
    # Production model-risk routes. MC_DROPOUT remains for legacy evaluation
    # compatibility but is not a production benchmark default.
    LIUS = "lius"
    DETECTION_TTA = "tta_detection_disagreement"
    SEGMENTATION_GMM_ALL = "pixel_entropy_gmm_all"
    DEPTH_TTA = "tta_relative_disagreement"


class ModelRiskMethod(StrEnum):
    """Approved task-specific uncertainty routes."""

    LIUS = "lius"
    DETECTION_TTA = "tta_detection_disagreement"
    SEGMENTATION_GMM_ALL = "pixel_entropy_gmm_all"
    DEPTH_TTA = "tta_relative_disagreement"


class PerceptionTask(StrEnum):
    """Supported perception outputs; model families are metadata, not task types."""

    DETECTION = "detection"
    SEGMENTATION = "segmentation"
    DEPTH = "depth"


class AnnotationStatus(StrEnum):
    """User declaration for label availability; validation remains backend-owned."""

    UNLABELED = "UNLABELED"
    PARTIALLY_LABELED = "PARTIALLY_LABELED"
    LABELED = "LABELED"


class AnnotationResolutionOutcome(StrEnum):
    """Canonical outcome of task-aware ground-truth resolution."""

    VALID = "VALID"
    MISSING = "MISSING"
    INVALID = "INVALID"
    AMBIGUOUS = "AMBIGUOUS"


class DatasetOrganization(StrEnum):
    """How labeled and unlabeled frames are organized before a run."""

    MIXED = "MIXED"
    SEPARATE = "SEPARATE"


class CalibrationBuildStatus(StrEnum):
    IDLE = "idle"
    VALIDATING_SOURCE = "validating_source"
    READY_TO_BUILD = "ready_to_build"
    BUILDING = "building"
    SUCCESS = "success"
    FAILED = "failed"
    STALE = "stale"


class DepthType(StrEnum):
    RELATIVE = "relative"
    METRIC = "metric"


class UncertaintyStatus(StrEnum):
    OK = "ok"
    UNSUPPORTED = "unsupported"
    UNCALIBRATED = "uncalibrated"
    NO_PREDICTION = "no_prediction"
    NO_DETECTION = "no_detection"
    ERROR = "error"


class MemoryScoreStatus(StrEnum):
    OK = "ok"
    UNCALIBRATED = "uncalibrated"
    UNAVAILABLE = "unavailable"


class UncertaintyCapabilityStatus(StrEnum):
    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    FAILED = "FAILED"


class BBoxFormat(StrEnum):
    XYXY = "XYXY"


class BBoxUnit(StrEnum):
    PIXEL = "pixel"
    NORMALIZED = "normalized"


class SelectionStatus(StrEnum):
    SELECTED = "SELECTED"
    NOT_SELECTED = "NOT_SELECTED"
    REJECTED = "REJECTED"


class SelectionReasonCode(StrEnum):
    RANDOM_BASELINE = "RANDOM_BASELINE"
    HYBRID_SCORE = "HYBRID_SCORE"
    HIGH_UNCERTAINTY = "HIGH_UNCERTAINTY"
    HIGH_NOVELTY = "HIGH_NOVELTY"
    RARE_CLASS = "RARE_CLASS"
    DIVERSITY_GAIN = "DIVERSITY_GAIN"
    QUALITY_PASS = "QUALITY_PASS"
    TEMPORAL_REPRESENTATIVE = "TEMPORAL_REPRESENTATIVE"
    SOFT_QUOTA_CLASS = "SOFT_QUOTA_CLASS"
    SOFT_QUOTA_CLUSTER = "SOFT_QUOTA_CLUSTER"
