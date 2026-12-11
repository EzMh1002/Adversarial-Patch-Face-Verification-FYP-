"""Re-run detect, reconstruct, defended and compare in one process.

Used after the tune stage changes the detector constants: everything from
localisation onwards depends on them, so all four stages have to be redone. The
earlier stages - pairs, baseline, patch files, the patched set - do not depend
on detector constants and are left alone.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fyp_ums import config, pipeline  # noqa: E402

STAGES = (
    ("detect", pipeline.stage_detect),
    ("reconstruct", pipeline.stage_reconstruct),
    ("defended", pipeline.stage_defended),
    ("compare", pipeline.stage_compare),
)


def main():
    config.reload_detector_params()
    if config.PARAMS_ARE_TUNED:
        print("Detector constants: selected on validation and frozen.")
        print(f"  entropy_inspired: {config.ENTROPY}")
        print(f"  pad_inspired:     {config.PAD}")
    else:
        print("Detector constants: config.py defaults (the tune stage has not run).")

    for name, run in STAGES:
        started = time.perf_counter()
        print(f"\n=== {name} ===", flush=True)
        run()
        print(f"--- {name} finished in {time.perf_counter() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
