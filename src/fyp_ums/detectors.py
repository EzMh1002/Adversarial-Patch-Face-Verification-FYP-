"""Training-free patch localisation (Sections 4.4.2 and 4.4.3).

Both localisers operate only on the input image. Neither is trained, neither
sees the ground-truth mask, and neither touches FaceNet gradients or internal
features, which is the argument made in Section 3.7.1.

Both follow the same three steps:

1. build a suspicion heatmap over the search region,
2. threshold the heatmap at a percentile and clean the result morphologically,
3. keep one candidate region as the predicted patch.

The search region is the detected face box rather than the whole image. The box
comes from the same MTCNN face detector the verification pipeline already runs,
so this uses no information the pipeline does not already have, and it keeps
the patch-to-region area ratio in a range where a single percentile threshold is
meaningful. Set ``restrict_to_face = False`` in config.py to search the whole
image instead.
"""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image
from skimage.filters.rank import entropy as local_entropy
from skimage.morphology import disk

from . import config


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------
def _normalise(heatmap):
    heatmap = heatmap.astype(np.float32)
    low, high = float(heatmap.min()), float(heatmap.max())
    if high - low < 1e-8:
        return np.zeros_like(heatmap, dtype=np.float32)
    return (heatmap - low) / (high - low)


def search_region(image_shape, face_box, params):
    """Pixel window to search, as (y0, y1, x0, x1)."""
    height, width = image_shape[:2]
    if not params.restrict_to_face or face_box is None:
        return 0, height, 0, width
    x1, y1, x2, y2 = face_box
    margin_x = params.face_box_margin * (x2 - x1)
    margin_y = params.face_box_margin * (y2 - y1)
    return (
        max(0, int(round(y1 - margin_y))),
        min(height, int(round(y2 + margin_y))),
        max(0, int(round(x1 - margin_x))),
        min(width, int(round(x2 + margin_x))),
    )


def _select_region(binary, heat, params):
    """Keep one connected component as the predicted patch region."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.zeros_like(binary, dtype=np.uint8)

    area_total = binary.size
    min_area = max(1.0, params.min_region_fraction * area_total)
    max_area = params.max_region_fraction * area_total

    candidates = []
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        component = labels == index
        response = float(heat[component].mean())
        candidates.append((index, area, response))
    if not candidates:
        return np.zeros_like(binary, dtype=np.uint8)

    if params.region_selection == "largest":
        best = max(candidates, key=lambda item: item[1])[0]
    else:
        best = max(candidates, key=lambda item: item[2])[0]

    selected = (labels == best).astype(np.uint8)
    if getattr(params, "fill_bounding_box", False):
        x = stats[best, cv2.CC_STAT_LEFT]
        y = stats[best, cv2.CC_STAT_TOP]
        w = stats[best, cv2.CC_STAT_WIDTH]
        h = stats[best, cv2.CC_STAT_HEIGHT]
        selected = np.zeros_like(selected)
        selected[y:y + h, x:x + w] = 1
    return selected * 255


def binarise(heat, params, region, score=None):
    """Public entry point for the tuning sweep: threshold a precomputed heatmap.

    The sweep evaluates many thresholds against one heatmap, so it needs the
    part of the detector after the heatmap is built. Routing it through the
    same function the detectors use keeps the swept configuration and the
    configuration that ships identical.
    """
    return _binarise(heat, params, region, score)


def _binarise(heat, params, region, score=None):
    """Threshold inside the search region and return a full-size binary mask."""
    y0, y1, x0, x1 = region
    window = heat[y0:y1, x0:x1]
    if window.size == 0:
        return np.zeros(heat.shape, dtype=np.uint8)

    threshold = np.percentile(window, params.threshold_percentile)
    binary = (window >= threshold).astype(np.uint8)

    if params.morph_kernel and params.morph_kernel > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (params.morph_kernel, params.morph_kernel))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    ranking = window if score is None else score[y0:y1, x0:x1]
    selected = _select_region(binary, ranking, params)
    mask = np.zeros(heat.shape, dtype=np.uint8)
    mask[y0:y1, x0:x1] = selected
    return mask


def _load(image_path):
    rgb = np.array(Image.open(image_path).convert("RGB"))
    return rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


# --------------------------------------------------------------------------
# entropy-inspired localisation (Section 4.4.2)
# --------------------------------------------------------------------------
def entropy_heatmap(gray, params=None):
    params = params if params is not None else config.ENTROPY
    levels = max(2, int(params.quantisation_levels))
    quantised = np.clip(
        gray.astype(np.float32) / 256.0 * levels, 0, levels - 1).astype(np.uint8)
    return _normalise(local_entropy(quantised, disk(params.disk_radius)))


def detect_entropy(image_path, face_box=None, params=None):
    """Binary mask of the region with locally irregular texture."""
    params = params if params is not None else config.ENTROPY
    _, gray = _load(image_path)
    heat = entropy_heatmap(gray, params)
    region = search_region(gray.shape, face_box, params)
    return _binarise(heat, params, region), heat


# --------------------------------------------------------------------------
# PAD-inspired proxy localisation (Section 4.4.3)
# --------------------------------------------------------------------------
def _recompression_residual(rgb, quality):
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=int(quality))
    buffer.seek(0)
    recompressed = np.array(Image.open(buffer).convert("RGB")).astype(np.float32)
    residual = np.abs(rgb.astype(np.float32) - recompressed).mean(axis=2)
    return cv2.GaussianBlur(residual, (0, 0), 2.0)


def _odd(window):
    return window if window % 2 == 1 else window + 1


def _local_variance(gray, window):
    window = _odd(window)
    values = gray.astype(np.float32)
    mean = cv2.blur(values, (window, window))
    mean_square = cv2.blur(values * values, (window, window))
    return np.maximum(mean_square - mean * mean, 0.0)


def _edge_inconsistency(gray, window):
    window = _odd(window)
    values = gray.astype(np.float32)
    gx = cv2.Sobel(values, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(values, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx * gx + gy * gy)
    return np.abs(magnitude - cv2.blur(magnitude, (window, window)))


def _neighbour_contrast(gray, window):
    window = _odd(window)
    values = gray.astype(np.float32)
    return np.abs(values - cv2.blur(values, (window, window)))


def pad_heatmap(rgb, gray, params=None):
    params = params if params is not None else config.PAD
    proxies = [
        _normalise(_recompression_residual(rgb, params.jpeg_quality)),
        _normalise(_local_variance(gray, params.variance_window)),
        _normalise(_edge_inconsistency(gray, params.edge_window)),
        _normalise(_neighbour_contrast(gray, params.contrast_window)),
    ]
    weights = np.asarray(params.fusion_weights, dtype=np.float32)
    weights = weights / max(float(weights.sum()), 1e-8)
    fused = sum(w * p for w, p in zip(weights, proxies))
    return _normalise(fused)


def detect_pad(image_path, face_box=None, params=None):
    """Binary mask from fused recompression, variance, edge and contrast proxies."""
    params = params if params is not None else config.PAD
    rgb, gray = _load(image_path)
    heat = pad_heatmap(rgb, gray, params)
    region = search_region(gray.shape, face_box, params)
    return _binarise(heat, params, region), heat


DETECTORS = {
    "entropy_inspired": detect_entropy,
    "pad_inspired": detect_pad,
}


def detect(name, image_path, face_box=None, params=None):
    if name not in DETECTORS:
        raise ValueError(f"Unknown detector {name!r}. Valid: {sorted(DETECTORS)}")
    return DETECTORS[name](image_path, face_box=face_box, params=params)
