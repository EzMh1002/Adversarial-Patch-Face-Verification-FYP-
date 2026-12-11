"""Stage-based command line interface for the experiment pipeline.

Usage:
    python -m fyp_ums.cli <stage> [options]

Stages, in the order they must first be run:
    make-pairs      scan the dataset, split identities 70/15/15, build pairs
    baseline        clean verification, select the decision threshold
    make-patches    render the patch image files
    tune            choose detector constants on the validation split
    apply-patches   paste patches onto test images, write ground-truth masks
    optimise-patches  optimise a patch against FaceNet for each pair (Chapter 5)
    attacked        verification on the patched pairs
    detect          entropy-inspired and PAD-inspired localisation
    reconstruct     inpaint the predicted region for combinations C1 to C4
    defended        verification on the reconstructed pairs
    compare         write the final comparison table
    all             run every stage in order
"""
from __future__ import annotations

import argparse
import sys
import time

from . import config, pipeline

STAGES = [
    "make-pairs", "baseline", "make-patches", "tune", "apply-patches",
    "optimise-patches", "attacked", "detect", "reconstruct", "defended", "compare",
]


def run_stage(name, args):
    started = time.perf_counter()
    print(f"\n=== {name} ===", flush=True)
    if name == "make-pairs":
        pipeline.stage_make_pairs(args.max_positive_per_identity)
    elif name == "baseline":
        pipeline.stage_baseline(args.limit_val, args.limit_test)
    elif name == "make-patches":
        pipeline.stage_make_patches()
    elif name == "tune":
        pipeline.stage_tune(args.tuning_pairs_per_condition)
    elif name == "apply-patches":
        pipeline.stage_apply_patches(args.pairs_per_condition)
    elif name == "optimise-patches":
        pipeline.stage_optimise_patches(resume=not args.fresh_attack)
    elif name == "attacked":
        pipeline.stage_attacked()
    elif name == "detect":
        pipeline.stage_detect()
    elif name == "reconstruct":
        chosen = ([c.strip().upper() for c in args.combinations.split(",")]
                  if args.combinations else None)
        pipeline.stage_reconstruct(combinations=chosen,
                                   reconstructor_override=args.reconstructor)
    elif name == "defended":
        pipeline.stage_defended()
    elif name == "compare":
        pipeline.stage_compare()
    else:
        raise SystemExit(f"Unknown stage {name!r}. Valid stages: {', '.join(STAGES)}")
    print(f"--- {name} finished in {time.perf_counter() - started:.1f}s", flush=True)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Adversarial patch detection and reconstruction pipeline "
                    "for face verification.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("stage", choices=STAGES + ["all"])
    parser.add_argument("--pairs-per-condition", type=int, default=None,
                        help=f"Default {config.PAIRS_PER_CONDITION} (Section 4.2).")
    parser.add_argument("--limit-val", type=int, default=None,
                        help="Score only the first N validation pairs.")
    parser.add_argument("--limit-test", type=int, default=None,
                        help="Score only the first N test pairs.")
    parser.add_argument("--tuning-pairs-per-condition", type=int, default=None,
                        help=f"Validation pairs per condition for the tune "
                             f"stage. Default {config.TUNING_PAIRS_PER_CONDITION}.")
    parser.add_argument("--max-positive-per-identity", type=int, default=None,
                        help="Cap positive pairs per identity when building pairs.")
    parser.add_argument("--combinations", default=None,
                        help="Comma-separated subset, e.g. C1,C3. Default: all four.")
    parser.add_argument("--reconstructor", default=None,
                        choices=["lama", "deepfill", "opencv_debug"],
                        help="Override the reconstruction backend. opencv_debug is "
                             "a pipeline smoke test and is never reported as a result.")
    parser.add_argument("--fresh-attack", action="store_true",
                        help="Re-optimise every patch instead of reusing the ones "
                             "an interrupted run already finished.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    stages = STAGES if args.stage == "all" else [args.stage]
    for name in stages:
        run_stage(name, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
