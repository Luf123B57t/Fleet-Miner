"""Production-only derivation of Soft Quota metadata from canonical runtime data."""

from __future__ import annotations

from collections import Counter

from fleet_miner.application.ports import SoftQuotaContextCommand
from fleet_miner.data.annotations.yolo_txt import parse_yolo_detection_rows
from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.local_uri import local_path_from_uri


class ProductionSoftQuotaContextBuilder:
    def __init__(self, *, datasets, partitions) -> None:
        self._datasets = datasets
        self._partitions = partitions

    def build(self, *, command, scoring) -> SoftQuotaContextCommand:
        task = command.model.perception_task
        class_ids_by_frame = self._predicted_classes(scoring) if task is PerceptionTask.DETECTION else None
        known_counts, known_total = self._known_labeled_coverage(command, task)
        return SoftQuotaContextCommand(
            perception_task=task,
            class_ids_by_frame=class_ids_by_frame,
            known_class_frame_counts=known_counts,
            known_class_frame_total=known_total,
            cluster_id_by_frame=None,
        )

    @staticmethod
    def _predicted_classes(scoring) -> dict[str, tuple[str, ...]]:
        return {
            item.frame.frame_id: tuple(sorted({str(instance.class_id) for instance in getattr(item.prediction, "instances", ())}))
            for item in scoring.frames
        }

    def _known_labeled_coverage(self, command, task):
        if task is not PerceptionTask.DETECTION:
            return None, None
        if not command.partition_id:
            raise ValueError("Soft Quota requires DatasetPartition")
        partition = self._partitions.get(command.partition_id)
        if partition is None or partition.perception_task is not task:
            raise ValueError("Soft Quota DatasetPartition is unavailable or task-incompatible")
        dataset_id = partition.labeled_source_dataset_id or partition.current_dataset_id
        records = {record.frame_id: record for record in self._datasets.list_frame_records(dataset_id)}
        counts: Counter[str] = Counter()
        for frame_id in partition.labeled_frame_ids:
            try:
                frame = records[frame_id]
            except KeyError as error:
                raise ValueError("Soft Quota DatasetPartition references an unavailable L frame") from error
            references = (frame.ground_truth_refs or {}).get(PerceptionTask.DETECTION, ())
            if len(references) != 1 or references[0].artifact_type != "detection_ground_truth" or references[0].format != "txt":
                raise ValueError("Soft Quota requires canonical YOLO detection ground-truth references for L")
            path = local_path_from_uri(references[0].uri)
            if not path.is_file():
                raise ValueError("Soft Quota labeled detection artifact is unavailable")
            counts.update({str(row.class_id) for row in parse_yolo_detection_rows(path.read_text(encoding="utf-8"))})
        return dict(sorted(counts.items())), len(partition.labeled_frame_ids)
