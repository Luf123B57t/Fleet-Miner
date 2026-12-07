"""Ultralytics predictor seam for one-forward PAL evidence capture."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fleet_miner.inference.models import DetectorOutputError
from fleet_miner.scoring.model_risk.pre_nms import PreNMSConfig, associate_pre_nms_counts


class PALDetectionPredictor:
    """Factory for an Ultralytics DetectionPredictor subclass.

    The subclass captures decoded candidates before delegating to the normal
    Ultralytics postprocess/NMS implementation. It never performs a second
    model forward or replaces canonical Results construction.
    """

    @staticmethod
    def factory(
        *,
        config: PreNMSConfig,
        capture: Callable[[tuple[tuple[tuple[tuple[float, float, float, float], float], ...], ...], Any], None],
    ) -> type:
        from ultralytics.models.yolo.detect.predict import DetectionPredictor
        from ultralytics.utils import ops

        class _Predictor(DetectionPredictor):
            def postprocess(self, preds, img, orig_imgs, **kwargs):
                raw = preds[0] if isinstance(preds, list | tuple) else preds
                if getattr(raw, "ndim", 0) != 3:
                    raise DetectorOutputError("unsupported Ultralytics pre-NMS tensor rank")
                nc = len(getattr(self.model, "names", {}))
                if raw.shape[0] <= 0 or raw.shape[1] < 4 + nc or raw.shape[2] <= 0:
                    raise DetectorOutputError("unsupported Ultralytics pre-NMS tensor layout")
                if nc <= 0:
                    raise DetectorOutputError("Ultralytics pre-NMS capture requires a class ontology")
                # Ultralytics decodes boxes in the letterboxed model-input
                # coordinate system.  PAL must join against the final Results
                # boxes, which are scaled back to the original image below.
                originals = orig_imgs if isinstance(orig_imgs, list) else [orig_imgs]
                if len(originals) != raw.shape[0]:
                    raise DetectorOutputError("Ultralytics pre-NMS images do not match batch dimension")
                proposal_batches = []
                for batch_index, original in enumerate(originals):
                    decoded = raw[batch_index].transpose(0, 1).clone()
                    boxes = ops.xywh2xyxy(decoded[:, :4])
                    scores = decoded[:, 4 : 4 + nc].amax(dim=1)
                    if not scores.isfinite().all() or not boxes.isfinite().all():
                        raise DetectorOutputError("Ultralytics pre-NMS tensor contains non-finite values")
                    if hasattr(original, "shape"):
                        boxes = ops.scale_boxes(img.shape[2:], boxes, original.shape)
                    # One bounded device-to-host transfer per image; never sync per proposal.
                    boxes_cpu = boxes.detach().cpu().tolist()
                    scores_cpu = scores.detach().cpu().tolist()
                    proposal_batches.append(tuple(
                        (tuple(float(value) for value in box), float(score))
                        for box, score in zip(boxes_cpu, scores_cpu, strict=True)
                    ))
                results = super().postprocess(preds, img, orig_imgs, **kwargs)
                if len(results) != len(proposal_batches):
                    raise DetectorOutputError("Ultralytics NMS results do not match pre-NMS batch dimension")
                capture(tuple(proposal_batches), results)
                # Exercise the locked association configuration at the seam;
                # the artifact writer receives the resulting counts downstream.
                for proposals, result in zip(proposal_batches, results, strict=True):
                    final_boxes = [tuple(float(value) for value in box) for box in result.boxes.xyxy.tolist()]
                    if final_boxes:
                        associate_pre_nms_counts(proposals, final_boxes, config)
                return results

        return _Predictor
