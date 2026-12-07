"""Application coordination for pre-review canonical pipeline artifacts."""

from __future__ import annotations

from typing import Protocol

from fleet_miner.storage.artifacts import (
    PipelineArtifactError,
    PipelineArtifactResult,
    PipelineArtifactWriter,
)


class SelectedOutputReader(Protocol):
    def list_selected_outputs(self, run_id: str) -> list[dict[str, object]]:
        """Return canonical pipeline records selected by the hybrid selection stage."""
        ...


class PipelineArtifactService:
    """Read persisted selection results and hand them to the canonical artifact writer."""

    def __init__(self, outputs: SelectedOutputReader, writer: PipelineArtifactWriter) -> None:
        self._outputs = outputs
        self._writer = writer

    def create_for_run(
        self,
        run_id: str,
        *,
        config_version: str | None = None,
        schema_version: str | None = None,
    ) -> PipelineArtifactResult:
        records = self._outputs.list_selected_outputs(run_id)
        if not records and (config_version is None or schema_version is None):
            raise PipelineArtifactError(
                "empty selected output requires explicit config_version and schema_version"
            )
        return self._writer.write(
            records,
            run_id=run_id,
            config_version=config_version,
            schema_version=schema_version,
        )
