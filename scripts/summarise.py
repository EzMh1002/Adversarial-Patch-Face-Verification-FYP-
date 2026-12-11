"""Print the headline results as a readable report.

    .venv\\Scripts\\python.exe scripts\\summarise.py

Reads everything from outputs\\results and computes nothing new, so it is safe
to run at any time and its numbers always match the CSVs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fyp_ums import config  # noqa: E402

R = config.OUT_RESULTS


def rule(title):
    print(f"\n{title}")
    print("-" * max(60, len(title)))


def main():
    if not (R / "final_comparison.csv").exists():
        print("No final_comparison.csv yet. Run the pipeline first.")
        return 1

    rule("Detector constants")
    if config.TUNED_PARAMS_PATH.exists():
        tuned = json.loads(config.TUNED_PARAMS_PATH.read_text(encoding="utf-8"))
        print(f"selected on {tuned['selected_on']}, "
              f"{tuned['validation_images']} validation images, "
              f"criterion {tuned['criterion']}")
        for name in ("entropy_inspired", "pad_inspired"):
            block = tuned[name]
            print(f"  {name}: {block['parameters']}")
            by_type = ", ".join(f"{k} {v:.3f}" for k, v in
                                sorted(block["validation_iou_by_patch_type"].items()))
            print(f"    validation IoU {block['validation_mean_iou']:.4f}  ({by_type})")
            print(f"    searched {block['configurations_searched']} configurations")
        rule("PAD proxy ablation (validation)")
        frame = pd.DataFrame([
            {"proxy": r["proxy"], **r["iou_by_patch_type"], "mean": r["mean_iou"]}
            for r in tuned["pad_proxy_ablation"]])
        print(frame.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    else:
        print("NOT TUNED - running on the dataclass defaults in config.py.")
        print("Run the tune stage to select them on the validation split.")

    rule("Verification threshold")
    threshold = json.loads((R / "threshold.json").read_text(encoding="utf-8"))
    print(f"{threshold['threshold']:.6f}, selected on the {threshold['selected_on']}, "
          f"validation accuracy {threshold['validation_accuracy']:.4f}")

    rule("Localisation by patch type (test split)")
    detection = pd.read_csv(R / "detection.csv")
    table = detection.pivot_table(index=["detector", "patch_type"],
                                  values=["iou", "precision", "recall", "f1"],
                                  aggfunc="mean")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))

    rule("Localisation by patch type and size")
    table = detection.pivot_table(index=["patch_type", "patch_size"],
                                  columns="detector", values="iou", aggfunc="mean")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))

    rule("Final comparison")
    final = pd.read_csv(R / "final_comparison.csv")
    columns = [c for c in ["condition", "n_rows", "n_distinct_pairs",
                           "accuracy_percent", "accuracy_ci_low_percent",
                           "accuracy_ci_high_percent", "roc_auc",
                           "tar_at_far_0.01", "attack_success_rate"]
               if c in final.columns]
    print(final[columns].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    extra = [c for c in ["condition", "detection_iou", "localization_recall",
                         "ssim", "psnr", "pairs_corrected", "pairs_broken",
                         "avg_processing_seconds"] if c in final.columns]
    if len(extra) > 1:
        rule("Defense quality")
        print(final[extra].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if (R / "defended_pairs.csv").exists():
        rule("Accuracy by combination and patch type (test split)")
        defended = pd.read_csv(R / "defended_pairs.csv")
        if {"combination", "patch_type", "correct"} <= set(defended.columns):
            table = defended.pivot_table(index="combination", columns="patch_type",
                                         values="correct", aggfunc="mean") * 100
            print(table.to_string(float_format=lambda v: f"{v:.1f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
