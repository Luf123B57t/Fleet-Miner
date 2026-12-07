"""Canonical roots used by application features that write local files."""

from __future__ import annotations

import os
from pathlib import Path


RELEASE_ROOT_ENV = "FLEET_MINER_RELEASE_ROOT"


def project_root() -> Path:
    """Return the repository root independently of the process working directory."""

    return Path(__file__).resolve().parents[3]


def default_image_export_root() -> Path:
    """Return the parent directory of the release or development project."""

    release_root = os.environ.get(RELEASE_ROOT_ENV, "").strip()
    if release_root:
        return Path(release_root).expanduser().resolve().parent
    return project_root().parent
