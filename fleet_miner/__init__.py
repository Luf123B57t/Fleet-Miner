"""Compatibility shim for repository-root import smoke tests.

The real package lives in src/fleet_miner. This shim only makes
`python -c "import fleet_miner"` work when the project has not been installed
and PYTHONPATH has not been set.
"""

from pathlib import Path

_SOURCE_PACKAGE = Path(__file__).resolve().parent.parent / "src" / "fleet_miner"
__path__ = [str(_SOURCE_PACKAGE)]
__version__ = "0.1.0"
