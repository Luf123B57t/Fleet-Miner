"""Offline unit tests for generic embedding extraction and versioned cache."""

from __future__ import annotations

import builtins
import math
from collections.abc import Sequence
from typing import Any
import zipfile

import pytest
from PIL import Image

from fleet_miner.data.models import FrameRecord
from fleet_miner.domain.errors import OptionalDependencyMissingError, SchemaValidationError
from fleet_miner.domain.models import EmbeddingRecord
from fleet_miner.inference.cache import EmbeddingCacheKey, VersionedEmbeddingCache
from fleet_miner.inference.embedding import (
    OPENCLIP_IDENTITY_VERSION,
    PRODUCTION_ENCODER_NAME,
    EmbeddingExtractor,
    EmbeddingOutputError,
    EmbeddingResult,
    EncoderModelLoadError,
    EncoderMetadata,
    ImageEncoderBackend,
    OpenCLIPRuntimeUnavailableError,
    OpenCLIPCheckpointFormat,
    OpenCLIPViTB32Encoder,
    UnsupportedEncoderConfigurationError,
    load_openclip_runtime,
    classify_openclip_checkpoint,
    openclip_checkpoint_identity,
    resolve_production_image_encoder,
)


class FakeEncoder:
    def __init__(
        self,
        vectors: Sequence[Sequence[float]],
        *,
        expected_dimension: int | None = None,
        version: str = "test-1",
        config_hash: str = "config-a",
    ) -> None:
        self._vectors = vectors
        self.calls = 0
        self.metadata = EncoderMetadata(
            encoder_name="fake-encoder",
            encoder_version=version,
            config_hash=config_hash,
            expected_dimension=expected_dimension,
        )

    def encode_batch(self, images: Sequence[Image.Image]) -> Sequence[Sequence[float]]:
        self.calls += 1
        return self._vectors


def _frame(frame_id: str = "frame-1", dataset_id: str = "dataset-1") -> FrameRecord:
    return FrameRecord(dataset_id=dataset_id, frame_id=frame_id, native_id=frame_id, image_uri=f"{frame_id}.jpg")


def _image_loader(_frame: FrameRecord) -> Image.Image:
    return Image.new("RGB", (4, 4), color=(127, 127, 127))


def _checkpoint_archive(path, *names: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            archive.writestr(name, b"fixture")


class _FakeTensor:
    def __init__(self, values) -> None:
        self.values = values

    def to(self, _device): return self
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def tolist(self): return self.values


class _FakeTorch:
    def __init__(self, state) -> None:
        self.state = state
        self.loads: list[dict[str, object]] = []

    def load(self, path, **kwargs):
        self.loads.append({"path": path, **kwargs})
        return self.state

    def stack(self, values): return _FakeTensor(tuple(values))

    class no_grad:
        def __enter__(self): return self
        def __exit__(self, *_args): return False


class _FakeOpenCLIPModel:
    def __init__(self) -> None:
        self.loaded = None
        self.evaluated = False

    def load_state_dict(self, state, *, strict: bool) -> None:
        self.loaded = (state, strict)

    def eval(self) -> None: self.evaluated = True
    def encode_image(self, batch) -> _FakeTensor:
        return _FakeTensor([[float(index + 1) for index in range(512)] for _ in batch.values])


class _FakeOpenCLIP:
    def __init__(self, model: _FakeOpenCLIPModel) -> None: self.model = model

    def create_model_and_transforms(self, model_name, *, pretrained, device):
        assert (model_name, pretrained, device) == ("ViT-B-32", None, "cpu")
        return self.model, None, lambda image: image


def test_generic_encoder_protocol_and_single_frame_normalization() -> None:
    backend = FakeEncoder([[3, 4]], expected_dimension=2)
    extractor = EmbeddingExtractor(backend, _image_loader)

    result = extractor.encode(_frame())

    assert isinstance(backend, ImageEncoderBackend)
    assert result.vector == pytest.approx((0.6, 0.8))
    assert math.sqrt(sum(value * value for value in result.vector)) == pytest.approx(1.0)
    assert result.dataset_id == "dataset-1"
    assert result.frame_id == "frame-1"
    assert result.metadata is backend.metadata


def test_batch_without_expected_dimension_infers_consistency_and_preserves_order() -> None:
    backend = FakeEncoder([[1, 0, 0], [0, 2, 0]])
    frames = (_frame("frame-b"), _frame("frame-a"))

    results = EmbeddingExtractor(backend, _image_loader).encode_batch(frames)

    assert [result.frame_id for result in results] == ["frame-b", "frame-a"]
    assert results[0].vector == (1.0, 0.0, 0.0)
    assert results[1].vector == (0.0, 1.0, 0.0)


def test_empty_batch_does_not_call_backend() -> None:
    backend = FakeEncoder([])

    assert EmbeddingExtractor(backend, _image_loader).encode_batch(()) == ()
    assert backend.calls == 0


@pytest.mark.parametrize(
    ("vectors", "expected_dimension", "message"),
    [
        ([[1, 0]], 3, "does not match expected"),
        ([[1, 0], [1, 0, 0]], None, "inconsistent dimensions"),
        ([[0, 0]], 2, "zero or near zero"),
        ([[1e-13, 0]], 2, "zero or near zero"),
        ([[float("nan"), 1]], 2, "NaN or Inf"),
        ([[float("inf"), 1]], 2, "NaN or Inf"),
    ],
)
def test_invalid_backend_vectors_are_rejected(
    vectors: Sequence[Sequence[float]], expected_dimension: int | None, message: str
) -> None:
    backend = FakeEncoder(vectors, expected_dimension=expected_dimension)
    frames = tuple(_frame(f"frame-{index}") for index in range(len(vectors)))

    with pytest.raises(EmbeddingOutputError, match=message):
        EmbeddingExtractor(backend, _image_loader).encode_batch(frames)


def test_backend_result_count_must_match_frame_count() -> None:
    backend = FakeEncoder([[1, 0]])

    with pytest.raises(EmbeddingOutputError, match="output count"):
        EmbeddingExtractor(backend, _image_loader).encode_batch((_frame("a"), _frame("b")))


def test_result_converts_to_canonical_embedding_reference() -> None:
    result = EmbeddingExtractor(FakeEncoder([[1, 0]], expected_dimension=2), _image_loader).encode(_frame())

    record = result.to_record("numpy://run-1/frame-1")

    assert isinstance(record, EmbeddingRecord)
    assert record.embedding_uri == "numpy://run-1/frame-1"
    assert record.dimension == 2
    assert record.normalized is True
    assert record.encoder_name == "fake-encoder"


def _key(
    *,
    frame_id: str = "frame-1",
    version: str = "test-1",
    config_hash: str = "config-a",
) -> EmbeddingCacheKey:
    return EmbeddingCacheKey(
        dataset_id="dataset-1",
        frame_id=frame_id,
        encoder_name="fake-encoder",
        encoder_version=version,
        config_hash=config_hash,
    )


def _result(
    vector: tuple[float, ...] = (1.0, 0.0),
    *,
    frame_id: str = "frame-1",
    version: str = "test-1",
    config_hash: str = "config-a",
) -> EmbeddingResult:
    return EmbeddingResult(
        dataset_id="dataset-1",
        frame_id=frame_id,
        vector=vector,
        metadata=EncoderMetadata(
            encoder_name="fake-encoder",
            encoder_version=version,
            config_hash=config_hash,
            expected_dimension=2,
        ),
    )


def test_versioned_cache_hits_only_exact_identity() -> None:
    cache = VersionedEmbeddingCache()
    key = _key()
    result = _result()

    cache.put(key, result)

    assert cache.get(key) is result
    assert cache.get(_key(frame_id="frame-2")) is None
    assert cache.get(_key(version="test-2")) is None
    assert cache.get(_key(config_hash="config-b")) is None


@pytest.mark.parametrize(
    ("key", "result", "message"),
    [
        (_key(frame_id="other"), _result(), "frame identity"),
        (_key(version="other"), _result(), "encoder metadata"),
        (_key(), _result((2.0, 0.0)), "L2-normalized"),
        (_key(), _result((float("nan"), 0.0)), "non-empty and finite"),
        (_key(), _result(("invalid", 0.0)), "numeric values"),  # type: ignore[arg-type]
        (_key(), _result((1.0,)), "dimension"),
    ],
)
def test_cache_rejects_invalid_values(
    key: EmbeddingCacheKey, result: EmbeddingResult, message: str
) -> None:
    with pytest.raises(SchemaValidationError, match=message):
        VersionedEmbeddingCache().put(key, result)


def test_openclip_reference_metadata_and_hash_are_deterministic_without_loading() -> None:
    first = OpenCLIPViTB32Encoder(pretrained_tag="configured-tag", encoder_version="package-1")
    second = OpenCLIPViTB32Encoder(pretrained_tag="configured-tag", encoder_version="package-1")
    cuda = OpenCLIPViTB32Encoder(
        pretrained_tag="configured-tag",
        encoder_version="package-1",
        device="cuda",
    )

    assert first.metadata.encoder_name == "OpenCLIP-ViT-B-32"
    assert first.metadata.expected_dimension == 512
    assert first.metadata.config_hash == second.metadata.config_hash
    assert first.metadata.config_hash == cuda.metadata.config_hash
    assert len(first.metadata.config_hash) == 64


def test_production_resolver_selects_openclip_vit_b32_without_loading() -> None:
    encoder = resolve_production_image_encoder(
        encoder_name=" OpenCLIP-ViT-B-32 ",
        pretrained_tag=" configured-tag ",
        encoder_version=" package-1 ",
    )

    assert isinstance(encoder, OpenCLIPViTB32Encoder)
    assert encoder.metadata.encoder_name == PRODUCTION_ENCODER_NAME
    assert encoder.model_name == "ViT-B-32"
    assert encoder.metadata.expected_dimension == 512


@pytest.mark.parametrize(
    "encoder_name",
    [
        "builtin-placeholder-encoder",
        "fake-encoder",
        "OpenCLIP-ViT-L-14",
        "OpenCLIP-RN50",
    ],
)
def test_production_resolver_rejects_unsupported_encoder(encoder_name: str) -> None:
    with pytest.raises(UnsupportedEncoderConfigurationError, match="unsupported production encoder"):
        resolve_production_image_encoder(
            encoder_name=encoder_name,
            pretrained_tag="configured-tag",
            encoder_version="package-1",
        )


@pytest.mark.parametrize(
    ("pretrained_tag", "encoder_version", "message"),
    [
        ("", "package-1", "pretrained_tag"),
        ("   ", "package-1", "pretrained_tag"),
        ("configured-tag", "", "encoder_version"),
        ("configured-tag", "   ", "encoder_version"),
    ],
)
def test_production_resolver_rejects_missing_semantic_identity(
    pretrained_tag: str, encoder_version: str, message: str
) -> None:
    with pytest.raises(UnsupportedEncoderConfigurationError, match=message):
        resolve_production_image_encoder(
            encoder_name=PRODUCTION_ENCODER_NAME,
            pretrained_tag=pretrained_tag,
            encoder_version=encoder_version,
        )


def test_production_resolver_does_not_import_optional_runtime_packages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"open_clip", "torch"}:
            raise AssertionError(f"resolver imported optional package {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    encoder = resolve_production_image_encoder(
        encoder_name=PRODUCTION_ENCODER_NAME,
        pretrained_tag="configured-tag",
        encoder_version="package-1",
    )

    assert encoder.metadata.expected_dimension == 512


def test_openclip_semantic_hash_tracks_tag_and_version_but_not_device() -> None:
    baseline = OpenCLIPViTB32Encoder(pretrained_tag="tag-a", encoder_version="version-a")
    different_tag = OpenCLIPViTB32Encoder(pretrained_tag="tag-b", encoder_version="version-a")
    different_version = OpenCLIPViTB32Encoder(pretrained_tag="tag-a", encoder_version="version-b")
    different_device = OpenCLIPViTB32Encoder(
        pretrained_tag="tag-a",
        encoder_version="version-a",
        device="cuda",
    )

    assert baseline.metadata.config_hash != different_tag.metadata.config_hash
    assert baseline.metadata.config_hash != different_version.metadata.config_hash
    assert baseline.metadata.config_hash == different_device.metadata.config_hash


def test_openclip_local_checkpoint_identity_is_content_addressed(tmp_path) -> None:
    first_path = tmp_path / "first" / "ViT-B-32-openclip-state-dict.pth"
    moved_path = tmp_path / "second" / "open_clip_pytorch_model.bin"
    changed_path = tmp_path / "third" / "encoder.bin"
    for path, contents in (
        (first_path, b"identical checkpoint bytes"),
        (moved_path, b"identical checkpoint bytes"),
        (changed_path, b"different checkpoint bytes"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)

    first = resolve_production_image_encoder(
        encoder_name=PRODUCTION_ENCODER_NAME,
        pretrained_tag="local-checkpoint",
        encoder_version="v1",
        checkpoint_ref=str(first_path),
    )
    moved = resolve_production_image_encoder(
        encoder_name=PRODUCTION_ENCODER_NAME,
        pretrained_tag="local-checkpoint",
        encoder_version="v1",
        checkpoint_ref=str(moved_path),
    )
    changed = resolve_production_image_encoder(
        encoder_name=PRODUCTION_ENCODER_NAME,
        pretrained_tag="local-checkpoint",
        encoder_version="v1",
        checkpoint_ref=str(changed_path),
    )

    assert OPENCLIP_IDENTITY_VERSION == "content-sha256-v2"
    assert openclip_checkpoint_identity(first_path) == openclip_checkpoint_identity(moved_path)
    assert first.metadata.config_hash == moved.metadata.config_hash
    assert openclip_checkpoint_identity(first_path) != openclip_checkpoint_identity(changed_path)
    assert first.metadata.config_hash != changed.metadata.config_hash


def test_production_resolver_preserves_explicit_config_hash() -> None:
    encoder = resolve_production_image_encoder(
        encoder_name=PRODUCTION_ENCODER_NAME,
        pretrained_tag="configured-tag",
        encoder_version="package-1",
        config_hash="explicit-config-hash",
    )

    assert encoder.metadata.config_hash == "explicit-config-hash"


def test_openclip_checkpoint_format_detection_is_archive_based_and_fail_closed(tmp_path) -> None:
    state_dict = tmp_path / "canonical.pth"
    torchscript = tmp_path / "legacy.pt"
    corrupt = tmp_path / "corrupt.pth"
    _checkpoint_archive(state_dict, "checkpoint/data.pkl", "checkpoint/data/0", "checkpoint/version")
    _checkpoint_archive(torchscript, "checkpoint/data.pkl", "checkpoint/constants.pkl", "checkpoint/code/model.py")
    corrupt.write_bytes(b"not-a-zip")

    assert classify_openclip_checkpoint(state_dict) is OpenCLIPCheckpointFormat.SUPPORTED_STATE_DICT
    assert classify_openclip_checkpoint(torchscript) is OpenCLIPCheckpointFormat.UNSUPPORTED_TORCHSCRIPT
    assert classify_openclip_checkpoint(corrupt) is OpenCLIPCheckpointFormat.UNSUPPORTED_OR_CORRUPT


def test_openclip_canonical_state_dict_prepares_and_encodes_512_vectors(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = tmp_path / "canonical.pth"
    _checkpoint_archive(checkpoint, "checkpoint/data.pkl", "checkpoint/data/0")
    model = _FakeOpenCLIPModel()
    torch = _FakeTorch({"module.weight": object()})
    monkeypatch.setattr("fleet_miner.inference.embedding.load_openclip_runtime", lambda: (torch, _FakeOpenCLIP(model)))
    encoder = resolve_production_image_encoder(
        encoder_name=PRODUCTION_ENCODER_NAME, pretrained_tag="local-checkpoint", encoder_version="v1",
        device="cpu", checkpoint_ref=str(checkpoint),
    )

    encoder.prepare()
    vectors = encoder.encode_batch((Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4))))

    assert model.evaluated is True
    assert model.loaded == ({"weight": torch.state["module.weight"]}, True)
    assert torch.loads == [{"path": checkpoint, "map_location": "cpu", "weights_only": True}]
    assert len(vectors) == 2
    assert all(len(vector) == 512 for vector in vectors)


def test_openclip_torchscript_or_arbitrary_checkpoint_never_uses_unsafe_load(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    torchscript = tmp_path / "legacy.pt"
    arbitrary = tmp_path / "arbitrary.pth"
    _checkpoint_archive(torchscript, "checkpoint/data.pkl", "checkpoint/constants.pkl", "checkpoint/code/model.py")
    arbitrary.write_bytes(b"untrusted pickle-like bytes")
    torch = _FakeTorch({"weight": object()})
    monkeypatch.setattr(
        "fleet_miner.inference.embedding.load_openclip_runtime",
        lambda: (torch, _FakeOpenCLIP(_FakeOpenCLIPModel())),
    )

    for checkpoint in (torchscript, arbitrary):
        encoder = resolve_production_image_encoder(
            encoder_name=PRODUCTION_ENCODER_NAME, pretrained_tag="local-checkpoint", encoder_version="v1",
            checkpoint_ref=str(checkpoint),
        )
        with pytest.raises(EncoderModelLoadError, match="unsupported OpenCLIP local checkpoint format"):
            encoder.prepare()

    assert torch.loads == []


def test_openclip_optional_dependency_is_lazy_and_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    encoder = OpenCLIPViTB32Encoder(pretrained_tag="configured-tag", encoder_version="package-1")
    import fleet_miner.inference.embedding as embedding_module

    load_openclip_runtime.cache_clear()

    def unavailable(name: str) -> Any:
        raise ModuleNotFoundError(f"No module named '{name}'", name=name)

    monkeypatch.setattr(embedding_module.importlib, "import_module", unavailable)

    with pytest.raises(OptionalDependencyMissingError, match="open-clip-torch"):
        encoder.encode_batch([Image.new("RGB", (4, 4))])


def test_openclip_runtime_probe_is_cached_and_names_the_missing_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    import fleet_miner.inference.embedding as embedding_module

    load_openclip_runtime.cache_clear()
    calls: list[str] = []

    def available(name: str) -> object:
        calls.append(name)
        return object()

    monkeypatch.setattr(embedding_module.importlib, "import_module", available)
    assert load_openclip_runtime() == load_openclip_runtime()
    assert calls == ["torch", "open_clip"]

    load_openclip_runtime.cache_clear()
    monkeypatch.setattr(
        embedding_module.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(ModuleNotFoundError("missing", name="torchvision")),
    )
    with pytest.raises(OpenCLIPRuntimeUnavailableError, match="torchvision") as error:
        load_openclip_runtime()
    assert isinstance(error.value.__cause__, ModuleNotFoundError)
    load_openclip_runtime.cache_clear()
