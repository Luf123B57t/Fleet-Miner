"""Profile the current 1500/K500 mostly-unique selection workload."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.benchmark_selection_fullscale import config_for, make_candidates, run_current  # noqa: E402

OUTPUT = ROOT / "runtime" / "benchmarks" / "selection_gate3_profile.json"


def main() -> None:
    candidates = make_candidates("mostly_unique")
    _, timings, cache = run_current(candidates, config_for(candidates))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({
        "workload": "mostly_unique",
        "timings_sec": timings,
        "pair_requests": cache.requests,
        "cache_hits": cache.hits,
        "unique_pair_computations": cache.misses,
        "norm_computations": 0,
        "dot_products": cache.misses,
        "cache_lookups": cache.requests,
        "profile_method": "stage timers with ExactCosineCache request counters; cProfile excluded because it changes a 57-second workload by more than a minute",
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
