from collections.abc import Sequence

from PIL import Image

from fleet_miner.domain.models import FrameRecord
from fleet_miner.inference.cache import CachedEmbeddingService, VersionedEmbeddingCache
from fleet_miner.inference.embedding import EmbeddingExtractor, EncoderMetadata


class FakeEncoder:
    def __init__(self, *, version: str = "v1", config_hash: str = "hash-a") -> None:
        self.metadata = EncoderMetadata("fake", version, config_hash, expected_dimension=2)
        self.calls = 0

    def encode_batch(self, images: Sequence[Image.Image]) -> Sequence[Sequence[float]]:
        self.calls += 1
        return tuple((3.0, 4.0) for _ in images)


def _frame(frame_id: str = "frame") -> FrameRecord:
    return FrameRecord(dataset_id="dataset", frame_id=frame_id, native_id="native", image_uri=f"{frame_id}.jpg")


def test_cached_embedding_hit_does_not_call_encoder() -> None:
    backend = FakeEncoder()
    service = CachedEmbeddingService(
        extractor=EmbeddingExtractor(backend, lambda _frame: Image.new("RGB", (4, 4))),
        cache=VersionedEmbeddingCache(),
    )

    first = service.get_or_compute(_frame())
    second = service.get_or_compute(_frame())

    assert first == second
    assert first.vector == (0.6, 0.8)
    assert backend.calls == 1


def test_encoder_identity_change_uses_a_new_cache_key() -> None:
    cache = VersionedEmbeddingCache()
    first_backend = FakeEncoder(version="v1")
    second_backend = FakeEncoder(version="v2")
    first = CachedEmbeddingService(
        extractor=EmbeddingExtractor(first_backend, lambda _frame: Image.new("RGB", (4, 4))),
        cache=cache,
    )
    second = CachedEmbeddingService(
        extractor=EmbeddingExtractor(second_backend, lambda _frame: Image.new("RGB", (4, 4))),
        cache=cache,
    )

    first.get_or_compute(_frame())
    second.get_or_compute(_frame())

    assert first_backend.calls == 1
    assert second_backend.calls == 1


def test_cache_misses_are_encoded_in_real_batches_and_input_order_is_preserved() -> None:
    backend = FakeEncoder()
    service = CachedEmbeddingService(
        extractor=EmbeddingExtractor(backend, lambda _frame: Image.new("RGB", (4, 4))),
        cache=VersionedEmbeddingCache(), batch_size=16,
    )
    frames = tuple(_frame(f"frame-{index}") for index in range(35))
    progress = []

    results = service.encode_batch_with_detailed_progress(frames, progress.append)

    assert backend.calls == 3
    assert [item.processed_frames for item in progress] == [16, 32, 35]
    assert [(item.batch_index, item.total_batches) for item in progress] == [(1, 3), (2, 3), (3, 3)]
    assert [result.frame_id for result in results] == [frame.frame_id for frame in frames]


def test_cached_results_skip_prepare_work_and_preserve_order() -> None:
    backend = FakeEncoder()
    service = CachedEmbeddingService(
        extractor=EmbeddingExtractor(backend, lambda _frame: Image.new("RGB", (4, 4))),
        cache=VersionedEmbeddingCache(), batch_size=16,
    )
    frames = (_frame("b"), _frame("a"))
    service.encode_batch(frames)
    progress = []

    results = service.encode_batch_with_detailed_progress(frames, progress.append)

    assert backend.calls == 1
    assert service.uncached_count(frames) == 0
    assert [result.frame_id for result in results] == ["b", "a"]
    assert [(item.processed_frames, item.batch_index, item.total_batches) for item in progress] == [(2, 0, 0)]


def test_cache_scan_reports_each_reference_frame() -> None:
    backend = FakeEncoder()
    service = CachedEmbeddingService(
        extractor=EmbeddingExtractor(backend, lambda _frame: Image.new("RGB", (4, 4))),
        cache=VersionedEmbeddingCache(),
    )
    frames = (_frame("cached"), _frame("missing-a"), _frame("missing-b"))
    service.get_or_compute(frames[0])
    progress = []

    assert service.scan_cache(frames, lambda processed, total, frame_id, cached: progress.append((processed, total, frame_id, cached))) == 2
    assert progress == [(1, 3, "cached", 1), (2, 3, "missing-a", 1), (3, 3, "missing-b", 1)]
