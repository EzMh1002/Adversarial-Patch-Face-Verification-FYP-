"""Detector parameter selection on the validation split (Section 4.6).

Section 4.6 requires the detectors' operating constants to be chosen on the
validation split and frozen before the test split is used. This module does
that, and it is the only place any detector constant is chosen.

The sweep never touches the test split: it builds its own patched set from
validation-split pairs, scores every configuration on that set alone, and
writes the winner to outputs/results/detector_params.json. The detect stage
then reads that file and applies the frozen values to the test split.

Ordering matters for the argument in Section 3.7.1. Both localisers are
training-free in the sense that nothing is fitted by gradient descent, but a
constant chosen by looking at results is still a fitted constant. Choosing them
on validation data that never reappears in the reported numbers is what keeps
the evaluation honest.

The sweep is organised so the expensive part of each detector runs once per
image rather than once per configuration: the entropy map depends only on the
quantisation and radius, and the four PAD proxies depend only on their window
sizes, so thresholds and fusion weights are swept over cached intermediates.
"""
from __future__ import annotations

import itertools
import json
import time
from dataclasses import asdict, replace

import cv2
import numpy as np
from PIL import Image

from . import config, detectors, metrics

# --------------------------------------------------------------------------
# Search space
# --------------------------------------------------------------------------
# Deliberately small and readable: every value is one an examiner can ask about.
ENTROPY_GRID = {
    "quantisation_levels": (8, 16, 32),
    "disk_radius": (3, 5, 7, 9),
    "threshold_percentile": (90.0, 92.0, 94.0, 96.0, 98.0),
}

# Candidate fusion weightings for (recompression, variance, edge, contrast).
# The ablation in Section 4.6 shows the recompression residual is the only
# proxy that responds to all three patch types, so the candidates range from
# equal weighting to recompression alone rather than sweeping a full simplex.
PAD_WEIGHTINGS = (
    (0.25, 0.25, 0.25, 0.25),
    (0.40, 0.20, 0.20, 0.20),
    (0.55, 0.15, 0.15, 0.15),
    (0.70, 0.10, 0.10, 0.10),
    (0.50, 0.25, 0.25, 0.00),
    (0.60, 0.20, 0.20, 0.00),
    (0.50, 0.50, 0.00, 0.00),
    (1.00, 0.00, 0.00, 0.00),
)
PAD_GRID = {
    "fusion_weights": PAD_WEIGHTINGS,
    "threshold_percentile": (90.0, 92.0, 94.0, 96.0, 98.0),
}


def _combinations(grid):
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, values))


def _score(mask, truth):
    return metrics.mask_metrics(mask, truth)["iou"]


# --------------------------------------------------------------------------
# Entropy sweep
# --------------------------------------------------------------------------
def sweep_entropy(samples, base=None, grid=None, log=print):
    """Mean validation IoU for every entropy configuration in the grid."""
    base = base or config.ENTROPY_DEFAULTS
    grid = grid or ENTROPY_GRID

    heat_keys = ("quantisation_levels", "disk_radius")
    results = []
    heat_settings = list(itertools.product(*(grid[k] for k in heat_keys)))

    for position, values in enumerate(heat_settings, start=1):
        settings = dict(zip(heat_keys, values))
        params = replace(base, **settings)
        log(f"    entropy {position}/{len(heat_settings)}: {settings}")
        cached = [
            (detectors.entropy_heatmap(sample["gray"], params),
             detectors.search_region(sample["gray"].shape, sample["face_box"], params),
             sample)
            for sample in samples
        ]
        for percentile in grid["threshold_percentile"]:
            candidate = replace(params, threshold_percentile=percentile)
            scores, by_type = [], {}
            for heat, region, sample in cached:
                mask = detectors.binarise(heat, candidate, region)
                value = _score(mask, sample["truth"])
                scores.append(value)
                by_type.setdefault(sample["patch_type"], []).append(value)
            results.append({
                "parameters": {**settings, "threshold_percentile": percentile},
                "mean_iou": float(np.mean(scores)),
                "iou_by_patch_type": {k: float(np.mean(v)) for k, v in by_type.items()},
                "worst_patch_type_iou": float(min(np.mean(v) for v in by_type.values())),
            })
    return results


# --------------------------------------------------------------------------
# PAD sweep
# --------------------------------------------------------------------------
def sweep_pad(samples, base=None, grid=None, log=print):
    """Mean validation IoU for every PAD configuration in the grid."""
    base = base or config.PAD_DEFAULTS
    grid = grid or PAD_GRID

    log(f"    computing the four proxies for {len(samples)} images")
    cached = []
    for sample in samples:
        rgb, gray = sample["rgb"], sample["gray"]
        proxies = [
            detectors._normalise(
                detectors._recompression_residual(rgb, base.jpeg_quality)),
            detectors._normalise(
                detectors._local_variance(gray, base.variance_window)),
            detectors._normalise(
                detectors._edge_inconsistency(gray, base.edge_window)),
            detectors._normalise(
                detectors._neighbour_contrast(gray, base.contrast_window)),
        ]
        region = detectors.search_region(gray.shape, sample["face_box"], base)
        cached.append((proxies, region, sample))

    results = []
    settings_list = list(_combinations(grid))
    for position, settings in enumerate(settings_list, start=1):
        if position % 10 == 1:
            log(f"    pad {position}/{len(settings_list)}")
        candidate = replace(base, **settings)
        weights = np.asarray(candidate.fusion_weights, dtype=np.float32)
        weights = weights / max(float(weights.sum()), 1e-8)
        scores, by_type = [], {}
        for proxies, region, sample in cached:
            heat = detectors._normalise(
                sum(w * p for w, p in zip(weights, proxies)))
            mask = detectors.binarise(heat, candidate, region)
            value = _score(mask, sample["truth"])
            scores.append(value)
            by_type.setdefault(sample["patch_type"], []).append(value)
        results.append({
            "parameters": dict(settings),
            "mean_iou": float(np.mean(scores)),
            "iou_by_patch_type": {k: float(np.mean(v)) for k, v in by_type.items()},
            "worst_patch_type_iou": float(min(np.mean(v) for v in by_type.values())),
        })
    return results


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------
# Two configurations whose worst-case IoU differs by less than this are not
# meaningfully different: at that level neither is localising the patch. Below
# the tolerance the comparison falls through to the mean.
TIE_TOLERANCE = 0.02


def choose(results, criterion="worst_patch_type_iou", tolerance=TIE_TOLERANCE):
    """Pick the configuration that maximises the criterion.

    The criterion is the worst patch type's IoU rather than the mean. A defense
    is only as good as its weakest case, and maximising the mean would let a
    configuration win by being excellent on noise patches and useless on the
    other two, which is exactly the failure this experiment is meant to expose.

    Differences in the criterion smaller than ``tolerance`` are treated as
    ties and broken on the mean. Without that, a detector that cannot localise
    a patch type at all would have its constants decided by whether its
    worst case scored 0.003 or 0.007 - noise, not signal - and could end up
    with constants that are worse everywhere else. This is what happens to the
    entropy-inspired localiser on the smooth patch types, and the tolerance is
    what keeps its choice sensible anyway. Remaining ties break towards the
    higher mean and then the earlier grid entry, so the choice is
    deterministic.
    """
    def key(record):
        bucket = round(record[criterion] / tolerance) if tolerance > 0 else record[criterion]
        return (bucket, record["mean_iou"])

    return max(results, key=key)


def proxy_ablation(samples, base=None, log=print):
    """Each PAD proxy alone, through the same thresholding, for Section 4.6."""
    base = base or config.PAD_DEFAULTS
    names = ("recompression", "variance", "edge", "contrast")
    one_hot = {
        name: tuple(1.0 if i == index else 0.0 for i in range(4))
        for index, name in enumerate(names)
    }
    one_hot["all four, equal"] = (0.25, 0.25, 0.25, 0.25)
    grid = {"fusion_weights": tuple(one_hot.values()),
            "threshold_percentile": (base.threshold_percentile,)}
    results = sweep_pad(samples, base=base, grid=grid, log=log)
    labels = list(one_hot)
    return [{"proxy": labels[i], **{k: v for k, v in r.items() if k != "parameters"}}
            for i, r in enumerate(results)]
