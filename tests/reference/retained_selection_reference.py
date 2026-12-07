"""Load the pre-optimization selection implementation directly from Git HEAD."""

from __future__ import annotations

import subprocess
import sys
import types
from contextlib import contextmanager
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[2]
_NAMES = (
    "fleet_miner.selection.diversity",
    "fleet_miner.selection.dedup",
    "fleet_miner.selection.hybrid",
)


def _source(path: str) -> str:
    return subprocess.check_output(
        ["git", "show", f"HEAD:{path}"], cwd=_ROOT, text=True, encoding="utf-8"
    )


@contextmanager
def retained_selection_modules():
    """Expose an isolated Git-HEAD selection module graph for parity tests."""
    saved = {name: sys.modules.get(name) for name in _NAMES}
    modules: dict[str, types.ModuleType] = {}
    try:
        for name, path in zip(_NAMES, ("src/fleet_miner/selection/diversity.py", "src/fleet_miner/selection/dedup.py", "src/fleet_miner/selection/hybrid.py"), strict=True):
            module = types.ModuleType(name)
            module.__file__ = f"git-head:{path}"
            sys.modules[name] = module
            exec(compile(_source(path), module.__file__, "exec"), module.__dict__)
            modules[name] = module
        yield modules[_NAMES[-1]]
    finally:
        for name, module in saved.items():
            if module is None:
                del sys.modules[name]
            else:
                sys.modules[name] = module
