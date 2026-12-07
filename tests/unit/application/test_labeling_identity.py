from __future__ import annotations

import json
from pathlib import Path

from fleet_miner.application.batch import BatchService
from fleet_miner.application.labeling import LabelingService
from fleet_miner.application.labeling_connectors import (
    CapabilitySnapshot,
    ConnectionSnapshot,
    ProjectSnapshot,
    ProviderAnnotation,
    ProviderJobResult,
    ProviderStatusSnapshot,
)
from fleet_miner.application.ports import ReviewDecisionCommand
from fleet_miner.application.review_artifacts import ReviewArtifactResolver
from fleet_miner.domain.enums import ReviewDecision
from fleet_miner.storage.repositories import (
    AIOutputRepository,
    BatchRepository,
    DatasetRepository,
    ExportRepository,
    ReviewRepository,
    RunRepository,
    StorageConflictError,
)
from tests.unit.application.test_review import _context


class _RecordingOutputs(AIOutputRepository):
    def __init__(self, connection):
        super().__init__(connection)
        self.run_ids: list[str] = []

    def get_ai_output(self, run_id: str, dataset_id: str, frame_id: str):
        self.run_ids.append(run_id)
        return super().get_ai_output(run_id, dataset_id, frame_id)


class _Connector:
    provider = "CVAT"

    def __init__(self) -> None:
        self.create_calls = 0
        self.asset_frame_ids: list[str] = []

    def test_connection(self):
        return ConnectionSnapshot(self.provider, True)

    def list_projects(self):
        return (ProjectSnapshot("1", "Fixture project", ("rectangle",)),)

    def validate_project(self, project_id: str):
        return ProjectSnapshot(project_id, "Fixture project", ("rectangle",))

    def capabilities(self, project_id: str):
        return (CapabilitySnapshot("detection", True),)

    def create_or_reconcile_job(self, spec, assets):
        self.create_calls += 1
        self.asset_frame_ids = [asset.frame_id for asset in assets]
        return ProviderJobResult(
            "external-task-1",
            mappings={asset.frame_id: f"external-{asset.frame_id}" for asset in assets},
        )

    def refresh_job(self, external_identity):
        return ProviderStatusSnapshot("COMPLETED")

    def fetch_annotations(self, external_identity, item_ids):
        return tuple(
            ProviderAnnotation(item_id, f"annotation-{item_id}", "1", {}, f"fingerprint-{item_id}")
            for item_id in item_ids
        )


class _SequenceConnector(_Connector):
    def __init__(self, responses):
        super().__init__()
        self.responses = list(responses)
        self.fetch_calls: list[tuple[str, ...]] = []

    def fetch_annotations(self, external_identity, item_ids):
        self.fetch_calls.append(tuple(item_ids))
        return self.responses.pop(0)


class _ZeroLabelConnector(_Connector):
    def validate_project(self, project_id: str):
        return ProjectSnapshot(project_id, "Empty project", raw={"labels": []})

    def capabilities(self, project_id: str):
        return (CapabilitySnapshot("detection", False, "Project has no labels", "PROJECT_LABELS_MISSING"),)


class _RuntimeConnector(_Connector):
    def __init__(self, url: str, token: str, **_: object) -> None:
        super().__init__()
        self.url = url.rstrip("/")
        self._reachable = token != "bad-token"

    def test_connection(self):
        return ConnectionSnapshot(self.provider, self._reachable, None if self._reachable else "provider is unreachable")


def _annotation(external_item_id: str, version: str = "1", *, changed: bool = False) -> ProviderAnnotation:
    payload = {"external_item_id": external_item_id, "version": version}
    if changed:
        payload["changed"] = True
    return ProviderAnnotation(
        external_item_id,
        f"annotation-{external_item_id}",
        version,
        payload,
        json.dumps(payload, sort_keys=True),
    )


def _labeling_with_two_items(tmp_path: Path, connector: _Connector):
    connection, review, run_id, dataset_id, first_frame_id = _context(tmp_path)
    second_frame_id = "frame-2"
    second_image = tmp_path / "frame-2.jpg"
    second_image.write_bytes(b"second-image")
    second_record = json.loads(Path("tests/fixtures/ai_output_valid.json").read_text(encoding="utf-8"))
    second_record["provenance"]["run_id"] = run_id
    second_record["frame"]["dataset_id"] = dataset_id
    second_record["frame"]["frame_id"] = second_frame_id
    second_record["frame"]["image_uri"] = str(second_image)
    second_record["selection"]["rank"] = 2
    AIOutputRepository(connection).save_ai_output(second_record)

    outputs = _RecordingOutputs(connection)
    batches = BatchRepository(connection)
    batch_service = BatchService(RunRepository(connection), outputs, ReviewRepository(connection), batches)
    labeling = LabelingService(
        batches=batches,
        exports=ExportRepository(connection),
        outputs=outputs,
        datasets=DatasetRepository(connection),
        batch_service=batch_service,
        artifacts=ReviewArtifactResolver(artifact_root=tmp_path, data_root=tmp_path),
        connectors={"CVAT": connector},
    )
    batch = batch_service.ensure_batch(run_id)
    for index, frame_id in enumerate((first_frame_id, second_frame_id)):
        review.save_decision(
            run_id=run_id,
            dataset_id=dataset_id,
            frame_id=frame_id,
            actor_id="reviewer",
            idempotency_key=f"approve-{index}",
            command=ReviewDecisionCommand(
                run_id=run_id,
                dataset_id=dataset_id,
                batch_id=batch.batch_id,
                decision=ReviewDecision.APPROVE,
                expected_version=0,
            ),
        )
    summary = batch_service.get_summary(batch.batch_id)
    batch_service.lock_batch(
        batch_id=batch.batch_id,
        actor_id="reviewer",
        expected_revision=summary.revision,
        idempotency_key="lock-two-items",
    )
    job = labeling.push(batch.batch_id, "CVAT", "1", "labeler", "push-two-items")
    return connection, labeling, job.labeling_job_id, first_frame_id, second_frame_id


def test_labeling_push_uses_batch_run_identity_and_preserves_idempotency(tmp_path: Path) -> None:
    connection, review, run_id, dataset_id, frame_id = _context(tmp_path)
    outputs = _RecordingOutputs(connection)
    batches = BatchRepository(connection)
    batch_service = BatchService(RunRepository(connection), outputs, ReviewRepository(connection), batches)
    connector = _Connector()
    labeling = LabelingService(
        batches=batches,
        exports=ExportRepository(connection),
        outputs=outputs,
        datasets=DatasetRepository(connection),
        batch_service=batch_service,
        artifacts=ReviewArtifactResolver(artifact_root=tmp_path, data_root=tmp_path),
        connectors={"CVAT": connector},
    )

    try:
        batch = batch_service.ensure_batch(run_id)
        review.save_decision(
            run_id=run_id,
            dataset_id=dataset_id,
            frame_id=frame_id,
            actor_id="reviewer",
            idempotency_key="approve-frame",
            command=ReviewDecisionCommand(
                run_id=run_id,
                dataset_id=dataset_id,
                batch_id=batch.batch_id,
                decision=ReviewDecision.APPROVE,
                expected_version=0,
            ),
        )
        summary = batch_service.get_summary(batch.batch_id)
        locked = batch_service.lock_batch(
            batch_id=batch.batch_id,
            actor_id="reviewer",
            expected_revision=summary.revision,
            idempotency_key="lock-batch",
        )

        job = labeling.push(batch.batch_id, "CVAT", "1", "labeler", "push-key")
        replay = labeling.push(batch.batch_id, "CVAT", "1", "labeler", "push-key")

        assert job.labeling_job_id == replay.labeling_job_id
        assert connector.create_calls == 1
        assert connector.asset_frame_ids == [frame_id]
        assert outputs.run_ids
        assert set(outputs.run_ids) == {run_id}
        assert all(mapping.dataset_id == dataset_id for mapping in labeling.mappings(job.labeling_job_id))
        assert locked.run_id == run_id
        discovered = labeling.locked_batches()
        assert len(discovered) == 1
        assert discovered[0].batch_id == batch.batch_id
        assert discovered[0].approved_count == 1
        assert discovered[0].eligible is True

        try:
            labeling.push(batch.batch_id, "CVAT", "2", "labeler", "push-key")
        except StorageConflictError:
            pass
        else:
            raise AssertionError("same idempotency key with a different request must conflict")
        assert connector.create_calls == 1
    finally:
        connection.close()


def test_zero_label_cvat_project_is_push_ready_but_not_annotation_ready(tmp_path: Path) -> None:
    connector = _ZeroLabelConnector()
    connection, labeling, job_id, _, _ = _labeling_with_two_items(tmp_path, connector)
    try:
        job = labeling.get_job(job_id)
        preflight = labeling.preflight(job.batch_id, "CVAT", "1")
        assert preflight.can_push is True
        assert preflight.ready is True
        assert preflight.annotation_ready is False
        assert {item["code"] for item in preflight.warnings} == {"PROJECT_LABELS_MISSING"}
        assert preflight.blockers == ()
        assert connector.create_calls == 1
        assert len(labeling.mappings(job_id)) == 2
    finally:
        connection.close()


def test_runtime_provider_configuration_is_safe_and_does_not_replace_working_connector(tmp_path: Path, monkeypatch) -> None:
    connection, _, run_id, _, _ = _context(tmp_path)
    outputs = AIOutputRepository(connection)
    service = LabelingService(
        batches=BatchRepository(connection),
        exports=ExportRepository(connection),
        outputs=outputs,
        datasets=DatasetRepository(connection),
        batch_service=BatchService(RunRepository(connection), outputs, ReviewRepository(connection), BatchRepository(connection)),
        artifacts=ReviewArtifactResolver(artifact_root=tmp_path, data_root=tmp_path),
        connectors={"CVAT": _Connector()},
    )
    monkeypatch.setattr("fleet_miner.application.labeling.CvatConnector", _RuntimeConnector)
    try:
        result = service.configure_provider("CVAT", "https://cvat.example.test/", "secret-token", True)
        assert result == {
            "provider": "CVAT", "configured": True, "reachable": True,
            "base_url": "https://cvat.example.test", "message": None,
        }
        assert "secret-token" not in repr(result)
        provider = next(item for item in service.providers() if item.provider == "CVAT")
        assert provider.configuration_source == "RUNTIME"
        assert provider.base_url == "https://cvat.example.test"

        try:
            service.configure_provider("CVAT", "https://failed.example.test", "bad-token", True)
        except Exception as error:
            assert "bad-token" not in str(error)
        else:
            raise AssertionError("unreachable provider must not replace the runtime connector")
        assert next(item for item in service.providers() if item.provider == "CVAT").base_url == "https://cvat.example.test"
    finally:
        connection.close()


def test_failed_only_uses_latest_persisted_outcomes_and_noops_when_clear(tmp_path: Path) -> None:
    first = _annotation("external-frame_999")
    second = _annotation("external-frame-2")
    connector = _SequenceConnector(
        [
            (first, second),
            (second,),
            (_annotation("external-frame_999", "2", changed=True), second),
            (first,),
            (_annotation("external-frame-2", "2", changed=True),),
        ]
    )
    connection, labeling, job_id, first_frame_id, second_frame_id = _labeling_with_two_items(tmp_path, connector)
    try:
        imported = labeling.sync(job_id, "labeler", "sync-all-1")
        assert {item["frame_id"] for item in imported.items} == {first_frame_id, second_frame_id}

        first_failed = labeling.sync(job_id, "labeler", "sync-all-2")
        assert first_failed.items == ({"frame_id": first_frame_id, "result": "FAILED"}, {"frame_id": second_frame_id, "result": "UNCHANGED"})

        first_recovered = labeling.sync(job_id, "labeler", "sync-all-3")
        assert first_recovered.items == ({"frame_id": first_frame_id, "result": "IMPORTED"}, {"frame_id": second_frame_id, "result": "UNCHANGED"})

        second_failed = labeling.sync(job_id, "labeler", "sync-all-4")
        assert second_failed.items == ({"frame_id": first_frame_id, "result": "UNCHANGED"}, {"frame_id": second_frame_id, "result": "FAILED"})

        retried = labeling.sync(job_id, "labeler", "sync-failed-only-1", failed_only=True)
        assert retried.items == ({"frame_id": second_frame_id, "result": "IMPORTED"},)
        assert connector.fetch_calls[-1] == ("external-frame-2",)

        fetch_count = len(connector.fetch_calls)
        no_op = labeling.sync(job_id, "labeler", "sync-failed-only-2", failed_only=True)
        assert no_op.items == ()
        assert (no_op.imported_count, no_op.unchanged_count, no_op.warning_count, no_op.failed_count) == (0, 0, 0, 0)
        assert len(connector.fetch_calls) == fetch_count
    finally:
        connection.close()


def test_cvat_connector_fetches_detail_and_extracts_rectangle_labels(monkeypatch) -> None:
    from fleet_miner.application.labeling_connectors import CvatConnector

    class DummyResponse:
        def __init__(self, data: dict) -> None:
            self._data = data

        def json(self) -> dict:
            return self._data

        def raise_for_status(self) -> None:
            pass

    connector = CvatConnector("https://cvat.example.test", "secret-token")

    def mock_request(method: str, path: str, **_: object):
        if path == "/api/projects/437448":
            return DummyResponse({
                "id": 437448,
                "name": "test_api",
                "labels": [{"id": 1, "name": "rectangle", "type": "rectangle"}],
            })
        if path == "/api/projects":
            return DummyResponse({"results": [{"id": 437448, "name": "test_api"}]})
        raise ValueError(f"unexpected path: {path}")

    monkeypatch.setattr(connector, "_request", mock_request)
    project = connector.validate_project("437448")
    assert project.project_id == "437448"
    assert "rectangle" in project.capabilities
    caps = connector.capabilities("437448")
    detection_cap = next(c for c in caps if c.task == "detection")
    assert detection_cap.supported is True
    assert detection_cap.reason is None


def test_cvat_segmentation_requires_project_labels(monkeypatch) -> None:
    from fleet_miner.application.labeling_connectors import CvatConnector

    class DummyResponse:
        def json(self): return {"id": 1, "name": "empty", "labels": []}
        def raise_for_status(self): pass

    connector = CvatConnector("https://cvat.example.test", "secret-token")
    monkeypatch.setattr(connector, "_request", lambda *_args, **_kwargs: DummyResponse())
    segmentation = next(item for item in connector.capabilities("1") if item.task == "segmentation")
    depth = next(item for item in connector.capabilities("1") if item.task == "depth")
    assert (segmentation.supported, segmentation.code) == (False, "SEGMENTATION_PROJECT_LABELS_MISSING")
    assert depth.supported is False


def test_label_studio_capabilities_use_image_targeted_controls(monkeypatch) -> None:
    from fleet_miner.application.labeling_connectors import LabelStudioConnector

    connector = LabelStudioConnector("https://labelstudio.example.test", "secret-token")
    project = ProjectSnapshot(
        "1", "segmentation", raw={"id": 1, "label_config": "<View><Image name='image' value='$source'/><BrushLabels name='brush' toName='image'><Label value='road'/></BrushLabels><RectangleLabels name='box' toName='image'><Label value='car'/></RectangleLabels><Choices name='bad' toName='image'><Choice value='x'/></Choices></View>"}
    )
    monkeypatch.setattr(connector, "validate_project", lambda _project_id: project)
    caps = {item.task: item for item in connector.capabilities("1")}
    assert caps["detection"].supported is True
    assert caps["segmentation"].supported is True
    assert caps["depth"].supported is False
    assert connector._get_image_value_key("1") == "source"


def test_label_studio_detection_only_project_blocks_segmentation(monkeypatch) -> None:
    from fleet_miner.application.labeling_connectors import LabelStudioConnector

    connector = LabelStudioConnector("https://labelstudio.example.test", "secret-token")
    project = ProjectSnapshot("1", "detection", raw={"id": 1, "label_config": "<View><Image name='image' value='$image'/><RectangleLabels name='box' toName='image'><Label value='car'/></RectangleLabels></View>"})
    monkeypatch.setattr(connector, "validate_project", lambda _project_id: project)
    caps = {item.task: item for item in connector.capabilities("1")}
    assert caps["detection"].supported is True
    assert (caps["segmentation"].supported, caps["segmentation"].code) == (False, "SEGMENTATION_PROJECT_CONFIG_UNSUPPORTED")


def test_segmentation_canonicalization_uses_source_geometry_and_class_ids() -> None:
    from fleet_miner.application.segmentation_labeling import canonicalize

    result = canonicalize(
        "CVAT",
        {"shapes": [
            {"id": 1, "type": "polygon", "label_id": 5, "points": [0, 0, 3, 0, 3, 3], "z_order": 0},
            {"id": 2, "type": "polygon", "label_id": 7, "points": [2, 2, 4, 2, 4, 4], "z_order": 1},
        ]},
        width=5,
        height=5,
        mapping={"road": 5, "car": 7},
    )
    assert result.mask.shape == (5, 5)
    assert set(result.mask.flatten()) <= {0, 5, 7}
    assert result.mask[2, 2] == 7


def test_label_studio_brush_rle_is_decoded_to_source_sized_class_mask() -> None:
    import numpy as np
    from label_studio_sdk.converter.brush import encode_rle

    from fleet_miner.application.segmentation_labeling import canonicalize

    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    pixels[1, 0, 3] = 255
    result = canonicalize(
        "LABEL_STUDIO",
        {"annotations": [{"id": 1, "result": [{
            "type": "brushlabels",
            "original_width": 2,
            "original_height": 2,
            "value": {"brushlabels": ["road"], "rle": encode_rle(pixels.ravel())},
        }]}]},
        width=2,
        height=2,
        mapping={"road": 1},
    )
    assert result.mask.tolist() == [[0, 0], [1, 0]]

