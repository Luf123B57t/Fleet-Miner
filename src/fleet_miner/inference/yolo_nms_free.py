"""Fail-closed Ultralytics seam for end-to-end YOLO class distributions."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from fleet_miner.inference.models import DetectorOutputError


class UltralyticsNMSFreeProbabilityCaptureError(DetectorOutputError):
    """Raised when the pinned Ultralytics end-to-end layout cannot be proven."""


def normalized_class_distribution(
    raw_scores: Sequence[float], names: Mapping[int, str] | Sequence[str]
) -> dict[str, float]:
    """Normalize one hypothesis's sigmoid class scores into TTA's categorical view.

    Ultralytics v10/26 one-to-one heads use independent sigmoid scores.  Fleet
    Miner needs a categorical distribution for disagreement, so it normalizes
    positive scores from the *same* selected hypothesis; it never fabricates
    scores from the winning confidence alone.
    """

    values = [float(value) for value in raw_scores]
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise UltralyticsNMSFreeProbabilityCaptureError("invalid NMS-free class score vector")
    total = sum(values)
    if not math.isfinite(total) or total <= 0:
        raise UltralyticsNMSFreeProbabilityCaptureError("NMS-free class score vector has no positive mass")
    distribution: dict[str, float] = {}
    for class_id, score in enumerate(values):
        try:
            name = names[class_id]
        except (KeyError, IndexError, TypeError) as error:
            raise UltralyticsNMSFreeProbabilityCaptureError(
                f"missing class name for NMS-free class id {class_id}"
            ) from error
        if not isinstance(name, str) or not name.strip():
            raise UltralyticsNMSFreeProbabilityCaptureError("invalid NMS-free class ontology")
        distribution[name] = score / total
    return distribution


def _capture_distributions(preds: Any, *, names: Mapping[int, str] | Sequence[str], max_det: int, confidence: float):
    """Extract distributions in the exact selected-row order of Ultralytics 8.4.57.

    The pinned ``Detect.postprocess`` first chooses anchor candidates then
    class scores.  This mirrors that selection with the raw one-to-one logits,
    validates it against emitted end-to-end rows, and only then returns the
    per-hypothesis categorical conversion.
    """

    try:
        import torch
    except ImportError as error:  # pragma: no cover - the runtime itself needs torch
        raise UltralyticsNMSFreeProbabilityCaptureError("torch is required for NMS-free probability capture") from error
    if not isinstance(preds, tuple | list) or len(preds) != 2:
        raise UltralyticsNMSFreeProbabilityCaptureError("unsupported Ultralytics NMS-free prediction container")
    emitted, auxiliary = preds
    if not isinstance(auxiliary, Mapping) or not isinstance(auxiliary.get("one2one"), Mapping):
        raise UltralyticsNMSFreeProbabilityCaptureError("missing Ultralytics one-to-one head outputs")
    logits = auxiliary["one2one"].get("scores")
    if not isinstance(emitted, torch.Tensor) or not isinstance(logits, torch.Tensor):
        raise UltralyticsNMSFreeProbabilityCaptureError("NMS-free outputs must be torch tensors")
    if emitted.ndim != 3 or emitted.shape[-1] != 6 or logits.ndim != 3:
        raise UltralyticsNMSFreeProbabilityCaptureError("unsupported Ultralytics NMS-free tensor rank/layout")
    batch, selected, _ = emitted.shape
    raw_batch, classes, hypotheses = logits.shape
    if batch != raw_batch or not classes or not hypotheses or selected != min(max_det, hypotheses):
        raise UltralyticsNMSFreeProbabilityCaptureError("inconsistent Ultralytics NMS-free tensor dimensions")
    if len(names) != classes or not torch.isfinite(emitted).all() or not torch.isfinite(logits).all():
        raise UltralyticsNMSFreeProbabilityCaptureError("invalid NMS-free values or class ontology")

    scores = logits.sigmoid().transpose(1, 2)  # B, hypotheses, classes
    candidate_indices = scores.max(dim=-1).values.topk(selected, dim=1).indices
    candidates = scores.gather(1, candidate_indices.unsqueeze(-1).expand(-1, -1, classes))
    flat_scores, flat_indices = candidates.flatten(1).topk(selected, dim=1)
    class_ids = flat_indices.remainder(classes)
    hypothesis_indices = candidate_indices.gather(1, flat_indices.div(classes, rounding_mode="floor"))
    _ = hypothesis_indices  # Retained to document that selected identity is anchor+class, not geometry.

    captured: list[tuple[dict[str, float], ...]] = []
    for index in range(batch):
        rows = emitted[index]
        row_scores = rows[:, 4]
        row_classes = rows[:, 5]
        if not torch.allclose(row_scores, flat_scores[index], atol=1e-5, rtol=1e-4):
            raise UltralyticsNMSFreeProbabilityCaptureError("NMS-free score selection does not match pinned runtime")
        if not torch.equal(row_classes.long(), class_ids[index]):
            raise UltralyticsNMSFreeProbabilityCaptureError("NMS-free class selection does not match pinned runtime")
        keep = row_scores > confidence
        captured.append(
            tuple(normalized_class_distribution(scores[index, hypothesis].tolist(), names) for hypothesis in hypothesis_indices[index][keep])
        )
    return tuple(captured)


class NMSFreeProbabilityPredictor:
    """Private predictor subclass for the pinned Ultralytics 8.4.57 seam."""

    @staticmethod
    def factory(*, capture: Callable[[tuple[tuple[dict[str, float], ...], ...], Any], None]) -> type:
        from ultralytics.models.yolo.detect.predict import DetectionPredictor

        class _Predictor(DetectionPredictor):
            def postprocess(self, preds, img, orig_imgs, **kwargs):
                distributions = _capture_distributions(
                    preds,
                    names=getattr(self.model, "names", {}),
                    max_det=int(self.args.max_det),
                    confidence=float(self.args.conf),
                )
                results = super().postprocess(preds, img, orig_imgs, **kwargs)
                if len(results) != len(distributions) or any(
                    len(result.boxes) != len(values) for result, values in zip(results, distributions, strict=True)
                ):
                    raise UltralyticsNMSFreeProbabilityCaptureError(
                        "NMS-free final detections cannot be associated one-to-one with raw hypotheses"
                    )
                capture(distributions, results)
                return results

        return _Predictor
