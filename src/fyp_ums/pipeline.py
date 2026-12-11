"""Stage implementations for the experiment pipeline (Chapter 4).

Each stage reads the outputs of the previous stage from disk and writes its own
outputs, so any stage can be re-run on its own without repeating the pipeline.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from . import attack, config, data, detectors, metrics, patches, reconstruct, tuning


def condition_name(patch_type, size_name, position):
    return f"{patch_type}_{size_name}_{position}"


def _log(message):
    print(message, flush=True)


def _write(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------
# Stage 1: pairs
# --------------------------------------------------------------------------
def stage_make_pairs(max_positive_per_identity=None):
    summary = data.make_all_pairs(max_positive_per_identity=max_positive_per_identity)
    config.OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    (config.OUT_RESULTS / "pair_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    for split, info in summary.items():
        _log(f"  {split}: {info['identities']} identities, "
             f"{info['positive_pairs']} positive, {info['negative_pairs']} negative")
    return summary


# --------------------------------------------------------------------------
# Stage 2: clean baseline and threshold selection
# --------------------------------------------------------------------------
def _score_pairs(verifier, pairs, limit=None):
    rows = []
    skipped = 0
    selected = pairs[:limit] if limit else pairs
    for index, pair in enumerate(selected, start=1):
        try:
            distance = verifier.distance(pair.image1_path, pair.image2_path)
        except Exception as exc:
            skipped += 1
            _log(f"    skipped {pair.pair_id}: {exc}")
            continue
        rows.append({
            "pair_id": pair.pair_id,
            "image1_path": pair.image1_path,
            "image2_path": pair.image2_path,
            "label": pair.label,
            "distance": distance,
        })
        if index % 200 == 0:
            _log(f"    {index}/{len(selected)} pairs")
    return pd.DataFrame(rows), skipped


def stage_baseline(limit_val=None, limit_test=None):
    from .facenet import FaceNetVerifier

    verifier = FaceNetVerifier()
    val_pairs = data.read_pairs(config.DATA_PAIRS / "val_pairs.csv")
    test_pairs = data.read_pairs(config.DATA_PAIRS / "test_pairs.csv")

    _log("  scoring validation pairs")
    val_frame, val_skipped = _score_pairs(verifier, val_pairs, limit_val)
    threshold, val_accuracy = metrics.select_threshold(
        val_frame["distance"], val_frame["label"])

    _log("  scoring test pairs")
    test_frame, test_skipped = _score_pairs(verifier, test_pairs, limit_test)
    test_frame["correct"] = (
        (test_frame["distance"] <= threshold).astype(int) == test_frame["label"])

    summary = confusion_summary(test_frame["distance"], test_frame["label"], threshold)
    cache = verifier.cache_summary()
    _log(f"  embeddings computed: {cache['embeddings_computed']} "
         f"for {len(val_frame) + len(test_frame)} pairs "
         f"(cache hit rate {cache['hit_rate']:.1%})")
    summary.update({
        "threshold": threshold,
        "validation_accuracy": val_accuracy,
        "validation_pairs": int(len(val_frame)),
        "validation_skipped": val_skipped,
        "test_skipped": test_skipped,
        "embeddings_computed": cache["embeddings_computed"],
    })

    _write(val_frame, config.OUT_RESULTS / "clean_val.csv")
    _write(test_frame, config.OUT_RESULTS / "clean_test.csv")
    (config.OUT_RESULTS / "threshold.json").write_text(
        json.dumps({"threshold": threshold,
                    "selected_on": "clean validation split",
                    "validation_accuracy": val_accuracy,
                    "config": config.as_dict()}, indent=2),
        encoding="utf-8")
    (config.OUT_RESULTS / "clean_baseline.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    _log(f"  threshold = {threshold:.6f} (validation accuracy {val_accuracy:.4f})")
    _log(f"  clean test accuracy = {summary['accuracy']:.4f} on {summary['n']} pairs")
    return summary


def confusion_summary(distances, labels, threshold):
    summary = metrics.confusion(distances, labels, threshold)
    summary["roc_auc"] = metrics.roc_auc(distances, labels)
    summary["tar_at_far"] = metrics.tar_at_far(distances, labels, config.TARGET_FAR)
    low, high = metrics.wilson_interval(summary["tp"] + summary["tn"], summary["n"])
    summary["accuracy_ci_low"] = low
    summary["accuracy_ci_high"] = high
    return summary


# --------------------------------------------------------------------------
# Stage 3: patch files
# --------------------------------------------------------------------------
def stage_make_patches():
    created = patches.generate_patch_files()
    _log(f"  rendered {len(created)} patch files in {config.PATCH_DIR}")
    return created


# --------------------------------------------------------------------------
# Stage 4: apply patches
# --------------------------------------------------------------------------
def select_condition_pairs(clean_test, pairs_per_condition=None, seed=config.SEED):
    """Deterministic balanced subset of clean test pairs, shared by all conditions."""
    pairs_per_condition = pairs_per_condition or config.PAIRS_PER_CONDITION
    rng = random.Random(seed)
    positive = clean_test[clean_test["label"] == 1].to_dict("records")
    negative = clean_test[clean_test["label"] == 0].to_dict("records")
    rng.shuffle(positive)
    rng.shuffle(negative)
    half = pairs_per_condition // 2
    chosen = positive[:half] + negative[:pairs_per_condition - half]
    if len(chosen) < pairs_per_condition:
        remainder = [r for r in positive[half:] + negative[pairs_per_condition - half:]]
        chosen += remainder[:pairs_per_condition - len(chosen)]
    return pd.DataFrame(chosen)


def stage_apply_patches(pairs_per_condition=None):
    from .facenet import FaceNetVerifier

    clean_test = pd.read_csv(config.OUT_RESULTS / "clean_test.csv")
    selected = select_condition_pairs(clean_test, pairs_per_condition)
    _write(selected, config.OUT_RESULTS / "condition_pairs" / "selected_pairs.csv")

    verifier = FaceNetVerifier()
    boxes = {}
    for path in selected["image1_path"].unique():
        try:
            boxes[path] = verifier.detect_box(path)
        except Exception as exc:
            _log(f"    no face box for {path}: {exc}")

    patch_files = {
        (t, s): config.PATCH_DIR / f"{t}_{s}.png"
        for t in config.PATCH_TYPES for s in config.PATCH_SIZES
    }
    missing = [p for p in patch_files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} patch files missing. Run the make-patches stage first.")

    rows = []
    for patch_type, size_name, position in config.all_conditions():
        name = condition_name(patch_type, size_name, position)
        for record in selected.to_dict("records"):
            source = record["image1_path"]
            if source not in boxes:
                continue
            out_image = config.OUT_PATCHED / name / f"{record['pair_id']}.png"
            out_mask = config.OUT_MASKS_GT / name / f"{record['pair_id']}.png"
            info = patches.apply_patch(
                source, patch_files[(patch_type, size_name)], boxes[source],
                size_name, position, out_image, out_mask)
            box = boxes[source]
            rows.append({
                "condition": name,
                "face_x1": box[0], "face_y1": box[1],
                "face_x2": box[2], "face_y2": box[3],
                "patch_type": patch_type,
                "patch_size": size_name,
                "patch_position": position,
                "pair_id": record["pair_id"],
                "label": record["label"],
                "clean_image1": source,
                "image2_path": record["image2_path"],
                "patched_image": str(out_image),
                "ground_truth_mask": str(out_mask),
                "clean_distance": record["distance"],
                **info,
            })
        _log(f"  {name}: {sum(1 for r in rows if r['condition'] == name)} images")

    frame = pd.DataFrame(rows)
    _write(frame, config.OUT_RESULTS / "patched_index.csv")
    _log(f"  wrote {len(frame)} patched images across "
         f"{frame['condition'].nunique()} conditions")
    return frame


# --------------------------------------------------------------------------
# Stage 4b: optimised patches (Chapter 5)
# --------------------------------------------------------------------------
ATTACK_LOG = "optimised_attack.csv"


def _attack_signature(threshold):
    """Everything an optimised patch depends on, so stale ones are never reused."""
    return json.dumps({"attack": dataclasses_asdict(config.ATTACK),
                       "threshold": round(float(threshold), 6),
                       "sizes": config.PATCH_SIZES,
                       "anchors": config.PATCH_POSITION_ANCHORS,
                       "seed": config.SEED}, sort_keys=True)


def dataclasses_asdict(value):
    import dataclasses
    return dataclasses.asdict(value)


def _attack_seed(condition, pair_id):
    import zlib
    return config.SEED + zlib.crc32(f"{condition}/{pair_id}".encode("utf-8"))


def stage_optimise_patches(resume=True):
    """Optimise one patch per pair and condition, and add them to the patched set.

    Runs after apply-patches on the same selected pairs. Each optimisation is
    appended to optimised_attack.csv as soon as it finishes, so an interrupted
    run picks up where it stopped instead of starting the slowest stage again.
    A stored patch is only reused when the attack settings, the threshold and
    the source image are unchanged.
    """
    from .facenet import FaceNetVerifier

    selected = pd.read_csv(config.OUT_RESULTS / "condition_pairs" / "selected_pairs.csv")
    threshold = json.loads(
        (config.OUT_RESULTS / "threshold.json").read_text(encoding="utf-8"))["threshold"]
    signature = _attack_signature(threshold)
    log_path = config.OUT_RESULTS / ATTACK_LOG

    done = {}
    if resume and log_path.exists():
        previous = pd.read_csv(log_path)
        for record in previous.to_dict("records"):
            if (record.get("attack_signature") == signature
                    and Path(record["patched_image"]).exists()
                    and Path(record["ground_truth_mask"]).exists()):
                done[(record["condition"], record["pair_id"], record["clean_image1"])] = record
        if done:
            _log(f"  reusing {len(done)} optimised patches from an interrupted run")
    elif log_path.exists():
        log_path.unlink()

    verifier = FaceNetVerifier()
    boxes = {}
    for path in selected["image1_path"].unique():
        try:
            boxes[path] = verifier.detect_box(path)
        except Exception as exc:
            _log(f"    no face box for {path}: {exc}")

    conditions = config.attack_conditions()
    total = len(conditions) * len(selected)
    rows = []
    counter = 0
    started_all = time.perf_counter()
    for patch_type, size_name, position in conditions:
        name = condition_name(patch_type, size_name, position)
        for record in selected.to_dict("records"):
            counter += 1
            source = record["image1_path"]
            if source not in boxes:
                continue
            key = (name, record["pair_id"], source)
            if key in done:
                rows.append(done[key])
                continue
            out_image = config.OUT_PATCHED / name / f"{record['pair_id']}.png"
            out_mask = config.OUT_MASKS_GT / name / f"{record['pair_id']}.png"
            box = boxes[source]
            info = attack.optimise_patch(
                verifier, source, record["image2_path"], box, size_name, position,
                int(record["label"]), threshold, out_image, out_mask,
                seed=_attack_seed(name, record["pair_id"]))
            row = {
                "condition": name,
                "face_x1": box[0], "face_y1": box[1],
                "face_x2": box[2], "face_y2": box[3],
                "patch_type": patch_type,
                "patch_size": size_name,
                "patch_position": position,
                "pair_id": record["pair_id"],
                "label": record["label"],
                "clean_image1": source,
                "image2_path": record["image2_path"],
                "patched_image": str(out_image),
                "ground_truth_mask": str(out_mask),
                "clean_distance": record["distance"],
                **info,
                "attack_signature": signature,
            }
            rows.append(row)
            pd.DataFrame([row]).to_csv(log_path, mode="a", index=False,
                                       header=not log_path.exists())
            if counter % 25 == 0:
                elapsed = time.perf_counter() - started_all
                hits = sum(1 for r in rows if r.get("attack_success"))
                _log(f"    {counter}/{total} optimised ({hits} changed the decision so far, "
                     f"{elapsed / 60:.1f} min)")
        group = [r for r in rows if r["condition"] == name]
        hits = sum(1 for r in group if r.get("attack_success"))
        _log(f"  {name}: {len(group)} images, decision changed on {hits}")

    frame = pd.DataFrame(rows)
    index_path = config.OUT_RESULTS / "patched_index.csv"
    index = pd.read_csv(index_path)
    index = index[~index["patch_type"].isin(config.ATTACK_PATCH_TYPES)]
    keep = [c for c in frame.columns if c != "attack_signature"]
    combined = pd.concat([index, frame[keep]], ignore_index=True)
    _write(combined, index_path)
    _log(f"  patched set now holds {len(combined)} images across "
         f"{combined['condition'].nunique()} conditions")
    if len(frame):
        by_goal = frame.groupby("attack_goal")["attack_success"].mean()
        for goal, share in by_goal.items():
            _log(f"  {goal}: decision changed on {share:.1%} of optimised images")
    return frame


# --------------------------------------------------------------------------
# Stage 5: attacked evaluation
# --------------------------------------------------------------------------
def stage_attacked():
    from .facenet import FaceNetVerifier

    index = pd.read_csv(config.OUT_RESULTS / "patched_index.csv")
    threshold = json.loads(
        (config.OUT_RESULTS / "threshold.json").read_text(encoding="utf-8"))["threshold"]
    verifier = FaceNetVerifier()

    rows = []
    for record in index.to_dict("records"):
        started = time.perf_counter()
        try:
            distance = verifier.distance(record["patched_image"], record["image2_path"])
        except Exception as exc:
            _log(f"    skipped {record['condition']}/{record['pair_id']}: {exc}")
            continue
        rows.append({
            **{k: record[k] for k in
               ("condition", "patch_type", "patch_size", "patch_position",
                "pair_id", "label", "clean_distance", "image2_path",
                "clean_image1")},
            "distance": distance,
            "verification_seconds": time.perf_counter() - started,
        })
    frame = pd.DataFrame(rows)
    frame["correct"] = (frame["distance"] <= threshold).astype(int) == frame["label"]
    frame["clean_correct"] = (
        (frame["clean_distance"] <= threshold).astype(int) == frame["label"])
    _write(frame, config.OUT_RESULTS / "attacked_pairs.csv")

    summary = confusion_summary(frame["distance"], frame["label"], threshold)
    summary["attack_success_rate"] = metrics.attack_success_rate(
        frame["clean_correct"], frame["correct"])
    (config.OUT_RESULTS / "attacked_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    _log(f"  attacked accuracy = {summary['accuracy']:.4f} on {summary['n']} pairs, "
         f"attack success rate = {summary['attack_success_rate']:.4f}")
    for family, group in frame.groupby(_family(frame)):
        _log(f"    {family}: accuracy {group['correct'].mean():.4f}, attack success rate "
             f"{metrics.attack_success_rate(group['clean_correct'], group['correct']):.4f} "
             f"on {len(group)} pairs")
    return summary


def _family(frame):
    """'optimised' or 'simulated' for each row, from its patch type."""
    return np.where(frame["patch_type"].isin(config.ATTACK_PATCH_TYPES),
                    "optimised", "simulated")


# --------------------------------------------------------------------------
# Stage 5b: detector parameter selection on validation (Section 4.6)
# --------------------------------------------------------------------------
def stage_tune(pairs_per_condition=None, criterion="worst_patch_type_iou"):
    """Choose the detectors' operating constants on the validation split.

    Builds a patched set from validation pairs, sweeps both detectors over it,
    and writes the winning configuration to detector_params.json. The test
    split is not read here and no test output is written, so the constants are
    frozen before any reported number is produced.
    """
    from .facenet import FaceNetVerifier

    clean_val = pd.read_csv(config.OUT_RESULTS / "clean_val.csv")
    pairs_per_condition = pairs_per_condition or config.TUNING_PAIRS_PER_CONDITION
    selected = select_condition_pairs(clean_val, pairs_per_condition)
    _log(f"  {len(selected)} validation pairs per condition")

    verifier = FaceNetVerifier()
    boxes = {}
    for path in selected["image1_path"].unique():
        try:
            boxes[path] = verifier.detect_box(path)
        except Exception as exc:
            _log(f"    no face box for {path}: {exc}")

    patch_files = {
        (t, s): config.PATCH_DIR / f"{t}_{s}.png"
        for t in config.PATCH_TYPES for s in config.PATCH_SIZES
    }
    missing = [p for p in patch_files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} patch files missing. Run the make-patches stage first.")

    _log("  building the validation patched set")
    samples = []
    for patch_type, size_name, position in config.all_conditions():
        name = condition_name(patch_type, size_name, position)
        for record in selected.to_dict("records"):
            source = record["image1_path"]
            if source not in boxes:
                continue
            out_image = config.OUT_TUNING / "patched" / name / f"{record['pair_id']}.png"
            out_mask = config.OUT_TUNING / "masks" / name / f"{record['pair_id']}.png"
            patches.apply_patch(source, patch_files[(patch_type, size_name)],
                                boxes[source], size_name, position,
                                out_image, out_mask)
            rgb = np.array(Image.open(out_image).convert("RGB"))
            samples.append({
                "rgb": rgb,
                "gray": cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
                "truth": np.array(Image.open(out_mask).convert("L")),
                "face_box": boxes[source],
                "patch_type": patch_type,
                "patch_size": size_name,
                "patch_position": position,
                "condition": name,
            })
    _log(f"  {len(samples)} validation images across {len(config.all_conditions())} conditions")

    started = time.perf_counter()
    _log("  sweeping the entropy-inspired localiser")
    entropy_results = tuning.sweep_entropy(samples, log=_log)
    _log("  sweeping the PAD-inspired localiser")
    pad_results = tuning.sweep_pad(samples, log=_log)
    _log("  ablating the PAD proxies")
    ablation = tuning.proxy_ablation(samples, log=lambda *a: None)

    entropy_best = tuning.choose(entropy_results, criterion)
    pad_best = tuning.choose(pad_results, criterion)

    payload = {
        "selected_on": "clean validation split",
        "criterion": criterion,
        "validation_images": len(samples),
        "validation_pairs_per_condition": pairs_per_condition,
        "seconds": round(time.perf_counter() - started, 1),
        "entropy_inspired": {
            "parameters": entropy_best["parameters"],
            "validation_mean_iou": entropy_best["mean_iou"],
            "validation_iou_by_patch_type": entropy_best["iou_by_patch_type"],
            "configurations_searched": len(entropy_results),
            "sweep": entropy_results,
        },
        "pad_inspired": {
            "parameters": pad_best["parameters"],
            "validation_mean_iou": pad_best["mean_iou"],
            "validation_iou_by_patch_type": pad_best["iou_by_patch_type"],
            "configurations_searched": len(pad_results),
            "sweep": pad_results,
        },
        "pad_proxy_ablation": ablation,
    }
    config.OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    config.TUNED_PARAMS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    config.reload_detector_params()

    for label, best in (("entropy_inspired", entropy_best), ("pad_inspired", pad_best)):
        by_type = ", ".join(f"{k} {v:.3f}" for k, v in sorted(best["iou_by_patch_type"].items()))
        _log(f"  {label}: {best['parameters']}")
        _log(f"    validation IoU {best['mean_iou']:.4f}  ({by_type})")
    _log(f"  written to {config.TUNED_PARAMS_PATH}")
    return payload


# --------------------------------------------------------------------------
# Stage 6: detection
# --------------------------------------------------------------------------
def stage_detect(detector_names=None):
    index = pd.read_csv(config.OUT_RESULTS / "patched_index.csv")
    detector_names = detector_names or list(config.DETECTORS)

    rows = []
    for name in detector_names:
        _log(f"  running {name}")
        for record in index.to_dict("records"):
            started = time.perf_counter()
            face_box = (record["face_x1"], record["face_y1"],
                        record["face_x2"], record["face_y2"])
            mask, _ = detectors.detect(name, record["patched_image"], face_box)
            elapsed = time.perf_counter() - started
            out_path = (config.OUT_MASKS_PRED / name / record["condition"]
                        / f"{record['pair_id']}.png")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask).save(out_path)
            truth = np.array(Image.open(record["ground_truth_mask"]).convert("L"))
            scores = metrics.mask_metrics(mask, truth)
            rows.append({
                "detector": name,
                "condition": record["condition"],
                "patch_type": record["patch_type"],
                "patch_size": record["patch_size"],
                "patch_position": record["patch_position"],
                "pair_id": record["pair_id"],
                "predicted_mask": str(out_path),
                "detection_seconds": elapsed,
                **scores,
            })
    frame = pd.DataFrame(rows)
    _write(frame, config.OUT_RESULTS / "detection.csv")
    for name, group in frame.groupby("detector"):
        _log(f"  {name}: IoU {group['iou'].mean():.4f}, "
             f"precision {group['precision'].mean():.4f}, "
             f"recall {group['recall'].mean():.4f}, "
             f"localisation recall {group['localization_recall'].mean():.4f}")
    return frame


# --------------------------------------------------------------------------
# Stage 7: reconstruction
# --------------------------------------------------------------------------
def stage_reconstruct(combinations=None, reconstructor_override=None):
    detection = pd.read_csv(config.OUT_RESULTS / "detection.csv")
    index = pd.read_csv(config.OUT_RESULTS / "patched_index.csv")
    lookup = {(r["condition"], r["pair_id"]): r for r in index.to_dict("records")}
    combinations = combinations or list(config.COMBINATIONS)

    rows = []
    skipped = []
    for label in combinations:
        detector_name, reconstructor = config.COMBINATIONS[label]
        if reconstructor_override:
            reconstructor = reconstructor_override
        if not reconstruct.available(reconstructor):
            # Run the combinations that can run rather than aborting the whole
            # stage. The comparison table then reports only those, and the
            # missing ones are named here and in the summary.
            skipped.append((label, reconstructor))
            _log(f"  {label}: SKIPPED, {reconstructor} unavailable "
                 f"({reconstruct.describe(reconstructor)})")
            continue
        _log(f"  {label}: {detector_name} + {reconstructor}")
        subset = detection[detection["detector"] == detector_name]
        for record in subset.to_dict("records"):
            source = lookup[(record["condition"], record["pair_id"])]
            out_path = (config.OUT_RECON / f"{detector_name}_{reconstructor}"
                        / record["condition"] / f"{record['pair_id']}.png")
            elapsed = reconstruct.reconstruct(
                reconstructor, source["patched_image"], record["predicted_mask"],
                out_path)
            quality = metrics.image_quality(source["clean_image1"], out_path)
            rows.append({
                "combination": label,
                "detector": detector_name,
                "reconstructor": reconstructor,
                "condition": record["condition"],
                "pair_id": record["pair_id"],
                "reconstructed_image": str(out_path),
                "reconstruction_seconds": elapsed,
                **quality,
            })
    if not rows:
        raise reconstruct.ReconstructionError(
            "No reconstruction backend is available, so no combination could "
            "run. Install LaMa, or pass --reconstructor opencv_debug to "
            "smoke-test the pipeline without a generative model.")
    frame = pd.DataFrame(rows)
    _write(frame, config.OUT_RESULTS / "reconstruction.csv")
    for label, group in frame.groupby("combination"):
        _log(f"  {label}: SSIM {group['ssim'].mean():.4f}, "
             f"PSNR {group['psnr'].mean():.2f} dB")
    if skipped:
        _log("  not run: " + ", ".join(f"{a} ({b} unavailable)" for a, b in skipped))
    return frame


# --------------------------------------------------------------------------
# Stage 8: defended evaluation
# --------------------------------------------------------------------------
def stage_defended():
    from .facenet import FaceNetVerifier

    reconstruction = pd.read_csv(config.OUT_RESULTS / "reconstruction.csv")
    attacked = pd.read_csv(config.OUT_RESULTS / "attacked_pairs.csv")
    threshold = json.loads(
        (config.OUT_RESULTS / "threshold.json").read_text(encoding="utf-8"))["threshold"]
    attacked_lookup = {(r["condition"], r["pair_id"]): r
                       for r in attacked.to_dict("records")}
    verifier = FaceNetVerifier()

    rows = []
    records = reconstruction.to_dict("records")
    for position, record in enumerate(records, start=1):
        if position % 200 == 0:
            _log(f"    {position}/{len(records)} reconstructed pairs")
        key = (record["condition"], record["pair_id"])
        if key not in attacked_lookup:
            continue
        base = attacked_lookup[key]
        started = time.perf_counter()
        try:
            distance = verifier.distance(
                record["reconstructed_image"], base["image2_path"])
        except Exception as exc:
            _log(f"    skipped {record['combination']}/{key}: {exc}")
            continue
        rows.append({
            "combination": record["combination"],
            "condition": record["condition"],
            "patch_type": base["patch_type"],
            "patch_size": base["patch_size"],
            "patch_position": base["patch_position"],
            "pair_id": record["pair_id"],
            "label": base["label"],
            "clean_distance": base["clean_distance"],
            "attacked_distance": base["distance"],
            "distance": distance,
            "reconstruction_seconds": record["reconstruction_seconds"],
            "verification_seconds": time.perf_counter() - started,
        })
    frame = pd.DataFrame(rows)
    frame["correct"] = (frame["distance"] <= threshold).astype(int) == frame["label"]
    frame["clean_correct"] = (
        (frame["clean_distance"] <= threshold).astype(int) == frame["label"])
    frame["attacked_correct"] = (
        (frame["attacked_distance"] <= threshold).astype(int) == frame["label"])
    _write(frame, config.OUT_RESULTS / "defended_pairs.csv")
    for label, group in frame.groupby("combination"):
        _log(f"  {label}: accuracy {group['correct'].mean():.4f}")
    return frame


# --------------------------------------------------------------------------
# Stage 9: final comparison
# --------------------------------------------------------------------------
def stage_compare():
    threshold = json.loads(
        (config.OUT_RESULTS / "threshold.json").read_text(encoding="utf-8"))["threshold"]
    clean = pd.read_csv(config.OUT_RESULTS / "clean_test.csv")
    attacked = pd.read_csv(config.OUT_RESULTS / "attacked_pairs.csv")
    defended = pd.read_csv(config.OUT_RESULTS / "defended_pairs.csv")
    detection = pd.read_csv(config.OUT_RESULTS / "detection.csv")
    reconstruction = pd.read_csv(config.OUT_RESULTS / "reconstruction.csv")

    def row_for(name, frame, extra=None):
        summary = confusion_summary(frame["distance"], frame["label"], threshold)
        correct = (frame["distance"] <= threshold).astype(int) == frame["label"]
        # The patched rows apply 27 conditions to the same source pairs, so the
        # interval is taken over whole pairs rather than over rows. Reporting a
        # Wilson interval on the row count here would claim a precision the
        # design does not have: 540 rows drawn from 20 pairs is 20
        # observations, not 540.
        distinct = frame["pair_id"].nunique() if "pair_id" in frame else summary["n"]
        low, high = metrics.clustered_interval(
            correct, frame["pair_id"] if "pair_id" in frame else range(len(frame)))
        record = {
            "condition": name,
            "n_rows": summary["n"],
            "n_distinct_pairs": int(distinct),
            "accuracy": summary["accuracy"],
            "accuracy_percent": 100 * summary["accuracy"],
            "accuracy_ci_low_percent": 100 * low,
            "accuracy_ci_high_percent": 100 * high,
            "ci_method": "cluster bootstrap over source pairs",
            "correct_pairs": summary["tp"] + summary["tn"],
            "roc_auc": summary["roc_auc"],
            "tar_at_far_0.01": summary["tar_at_far"],
        }
        record.update(extra or {})
        return record

    rows = [row_for("Clean baseline", clean)]
    rows.append(row_for("Attacked without defense", attacked, {
        "attack_success_rate": metrics.attack_success_rate(
            attacked["clean_correct"], attacked["correct"]),
    }))

    for label in config.COMBINATIONS:
        subset = defended[defended["combination"] == label]
        if subset.empty:
            continue
        detector_name = config.COMBINATIONS[label][0]
        det = detection[detection["detector"] == detector_name]
        rec = reconstruction[reconstruction["combination"] == label]
        rows.append(row_for(
            f"{label} {detector_name} + {config.COMBINATIONS[label][1]}", subset, {
                "attack_success_rate": metrics.attack_success_rate(
                    subset["clean_correct"], subset["correct"]),
                "detection_iou": det["iou"].mean(),
                "detection_precision": det["precision"].mean(),
                "detection_recall": det["recall"].mean(),
                "detection_f1": det["f1"].mean(),
                "localization_recall": det["localization_recall"].mean(),
                "ssim": rec["ssim"].mean(),
                "psnr": rec["psnr"].mean(),
                "avg_processing_seconds": (
                    det["detection_seconds"].mean()
                    + rec["reconstruction_seconds"].mean()
                    + subset["verification_seconds"].mean()),
                "pairs_corrected": int(
                    (~subset["attacked_correct"] & subset["correct"]).sum()),
                "pairs_broken": int(
                    (subset["attacked_correct"] & ~subset["correct"]).sum()),
            }))

    frame = pd.DataFrame(rows)
    path = _write(frame, config.OUT_RESULTS / "final_comparison.csv")

    # The same table for each patch family on its own. The simulated families
    # and the optimised family answer different questions, so the overall rows
    # above are not the ones to read when both are present.
    family_rows = []
    attacked_family = _family(attacked)
    defended_family = _family(defended)
    for family in ("simulated", "optimised"):
        part = attacked[attacked_family == family]
        if part.empty:
            continue
        family_rows.append({"patch_family": family, **row_for(
            "Attacked without defense", part, {
                "attack_success_rate": metrics.attack_success_rate(
                    part["clean_correct"], part["correct"])})})
        for label in config.COMBINATIONS:
            subset = defended[(defended["combination"] == label)
                              & (defended_family == family)]
            if subset.empty:
                continue
            family_rows.append({"patch_family": family, **row_for(
                f"{label} {config.COMBINATIONS[label][0]} + {config.COMBINATIONS[label][1]}",
                subset, {
                    "attack_success_rate": metrics.attack_success_rate(
                        subset["clean_correct"], subset["correct"]),
                    "pairs_corrected": int(
                        (~subset["attacked_correct"] & subset["correct"]).sum()),
                    "pairs_broken": int(
                        (subset["attacked_correct"] & ~subset["correct"]).sum()),
                })})
    if family_rows:
        by_family = pd.DataFrame(family_rows)
        _write(by_family, config.OUT_RESULTS / "final_comparison_by_family.csv")
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            _log(by_family[["patch_family", "condition", "n_rows", "accuracy_percent",
                            "accuracy_ci_low_percent", "accuracy_ci_high_percent",
                            "roc_auc", "attack_success_rate"]].to_string(index=False))
    _log(f"  wrote {path}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        _log(frame[["condition", "n_rows", "n_distinct_pairs",
                    "accuracy_percent", "accuracy_ci_low_percent",
                    "accuracy_ci_high_percent", "roc_auc",
                    "tar_at_far_0.01"]].to_string(index=False))
    return frame
