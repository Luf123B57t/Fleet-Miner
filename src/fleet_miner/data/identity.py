"""Canonical Fleet Miner frame identity."""

from __future__ import annotations

import uuid

FRAME_ID_RULE = "fleet-miner-uuid5/v1"


def generate_frame_id(dataset_id: str, native_id: str, camera_channel: str | None) -> str:
    """Return the locked UUID5 identity for one source frame."""

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"fleet-miner/frame/{dataset_id}/{native_id}/{camera_channel or '-'}",
        )
    )
