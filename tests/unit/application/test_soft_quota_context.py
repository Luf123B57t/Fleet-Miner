from pathlib import Path
from types import SimpleNamespace

import pytest

from fleet_miner.application import soft_quota_context
from fleet_miner.application.soft_quota_context import ProductionSoftQuotaContextBuilder
from fleet_miner.data.models import FrameRecord
from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.domain.models import ArtifactReference


class _Partitions:
    def __init__(self, partition):
        self.partition = partition
        self.calls: list[str] = []

    def get(self, partition_id: str):
        self.calls.append(partition_id)
        return self.partition


class _Datasets:
    def __init__(self, records):
        self.records = records
        self.calls: list[str] = []

    def list_frame_records(self, dataset_id: str):
        self.calls.append(dataset_id)
        return self.records


def _reference(path: Path) -> ArtifactReference:
    return ArtifactReference(uri=str(path), artifact_type="detection_ground_truth", format="txt")


def _frame(frame_id: str, refs=None) -> FrameRecord:
    return FrameRecord(dataset_id="dataset", frame_id=frame_id, native_id=frame_id, image_uri=f"{frame_id}.jpg", ground_truth_refs=refs or {})


def test_context_uses_prediction_u_and_partition_l_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    l1, l2, l3, u_gt = (tmp_path / name for name in ("l1.txt", "l2.txt", "l3.txt", "u.txt"))
    l1.write_text("1 .5 .5 .1 .1\n1 .4 .4 .1 .1\n2 .5 .5 .1 .1\n", encoding="utf-8")
    l2.write_text("2 .5 .5 .1 .1\n", encoding="utf-8")
    l3.write_text("", encoding="utf-8")
    u_gt.write_text("99 .5 .5 .1 .1\n", encoding="utf-8")
    refs = {PerceptionTask.DETECTION: (_reference(u_gt),)}
    records = [_frame("L1", {PerceptionTask.DETECTION: (_reference(l1),)}), _frame("L2", {PerceptionTask.DETECTION: (_reference(l2),)}), _frame("L3", {PerceptionTask.DETECTION: (_reference(l3),)}), _frame("U1", refs), _frame("U2", refs)]
    partition = SimpleNamespace(perception_task=PerceptionTask.DETECTION, labeled_source_dataset_id=None, current_dataset_id="dataset", labeled_frame_ids=("L1", "L2", "L3"), unlabeled_frame_ids=("U1", "U2"))
    prediction = lambda classes: SimpleNamespace(instances=tuple(SimpleNamespace(class_id=value) for value in classes))
    scoring = SimpleNamespace(frames=(SimpleNamespace(frame=records[3], prediction=prediction((2, 2, 7))), SimpleNamespace(frame=records[4], prediction=prediction(()))))
    command = SimpleNamespace(partition_id="partition", model=SimpleNamespace(perception_task=PerceptionTask.DETECTION))
    resolved_uris: list[str] = []
    local_path = soft_quota_context.local_path_from_uri
    monkeypatch.setattr(
        soft_quota_context,
        "local_path_from_uri",
        lambda uri: (resolved_uris.append(uri), local_path(uri))[1],
    )
    context = ProductionSoftQuotaContextBuilder(datasets=_Datasets(records), partitions=_Partitions(partition)).build(command=command, scoring=scoring)
    assert context.class_ids_by_frame == {"U1": ("2", "7"), "U2": ()}
    assert context.known_class_frame_counts == {"1": 1, "2": 2}
    assert context.known_class_frame_total == 3
    assert "99" not in context.known_class_frame_counts
    assert context.cluster_id_by_frame is None
    assert str(u_gt) not in resolved_uris


def test_context_fails_closed_when_l_annotation_is_unavailable(tmp_path: Path) -> None:
    missing = tmp_path / "missing.txt"
    record = _frame("L1", {PerceptionTask.DETECTION: (_reference(missing),)})
    partition = SimpleNamespace(perception_task=PerceptionTask.DETECTION, labeled_source_dataset_id=None, current_dataset_id="dataset", labeled_frame_ids=("L1",), unlabeled_frame_ids=("U1",))
    command = SimpleNamespace(partition_id="partition", model=SimpleNamespace(perception_task=PerceptionTask.DETECTION))
    with pytest.raises(ValueError, match="unavailable"):
        ProductionSoftQuotaContextBuilder(datasets=_Datasets([record]), partitions=_Partitions(partition)).build(command=command, scoring=SimpleNamespace(frames=()))
