"""Verification, localisation and reconstruction metrics (Section 4.5)."""
from __future__ import annotations

import numpy as np

from .config import SEED

# Distances: smaller means more similar, so the "score" used for ROC is the
# negated distance.


# --------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------
def select_threshold(distances, labels):
    """Threshold maximising accuracy on clean validation pairs (Section 4.4)."""
    distances = np.asarray(distances, dtype=float)
    labels = np.asarray(labels, dtype=int)
    candidates = np.unique(distances)
    if candidates.size == 0:
        raise ValueError("No distances supplied for threshold selection")
    midpoints = (candidates[:-1] + candidates[1:]) / 2.0
    grid = np.concatenate([[candidates[0] - 1e-6], midpoints, [candidates[-1] + 1e-6]])
    accuracies = [(float(((distances <= t).astype(int) == labels).mean()), float(t))
                  for t in grid]
    best_accuracy, best_threshold = max(accuracies, key=lambda item: (item[0], -item[1]))
    return best_threshold, best_accuracy


def confusion(distances, labels, threshold):
    distances = np.asarray(distances, dtype=float)
    labels = np.asarray(labels, dtype=int)
    predicted = (distances <= threshold).astype(int)
    tp = int(((predicted == 1) & (labels == 1)).sum())
    tn = int(((predicted == 0) & (labels == 0)).sum())
    fp = int(((predicted == 1) & (labels == 0)).sum())
    fn = int(((predicted == 0) & (labels == 1)).sum())
    total = max(1, tp + tn + fp + fn)
    return {
        "n": tp + tn + fp + fn,
        "accuracy": (tp + tn) / total,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "tar": tp / max(1, tp + fn),
        "far": fp / max(1, fp + tn),
    }


def roc_auc(distances, labels):
    """Area under the ROC curve using the negated distance as the score."""
    from sklearn.metrics import roc_auc_score
    labels = np.asarray(labels, dtype=int)
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, -np.asarray(distances, dtype=float)))


def tar_at_far(distances, labels, target_far=0.01):
    """True accept rate at the largest threshold whose FAR <= target_far."""
    distances = np.asarray(distances, dtype=float)
    labels = np.asarray(labels, dtype=int)
    genuine = distances[labels == 1]
    impostor = distances[labels == 0]
    if genuine.size == 0 or impostor.size == 0:
        return float("nan")
    impostor_sorted = np.sort(impostor)
    allowed = int(np.floor(target_far * impostor_sorted.size))
    if allowed <= 0:
        threshold = np.nextafter(impostor_sorted[0], -np.inf)
    else:
        threshold = impostor_sorted[allowed - 1]
    return float((genuine <= threshold).mean())


def attack_success_rate(clean_correct, condition_correct):
    """Proportion of clean-correct pairs that became incorrect (Section 4.5)."""
    clean_correct = np.asarray(clean_correct, dtype=bool)
    condition_correct = np.asarray(condition_correct, dtype=bool)
    eligible = clean_correct.sum()
    if eligible == 0:
        return float("nan")
    return float((clean_correct & ~condition_correct).sum() / eligible)


def wilson_interval(successes, total, z=1.96):
    """95% confidence interval for a proportion (Section 4.5.1)."""
    if total == 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    spread = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - spread), min(1.0, centre + spread))


def clustered_interval(correct, clusters, confidence=0.95, resamples=2000,
                      seed=None):
    """Confidence interval for accuracy when rows are not independent.

    The patched evaluation applies all 27 conditions to the same small set of
    source pairs, so its rows come in clusters of one pair each and a Wilson
    interval on the row count is far too narrow: it would treat 540 rows drawn
    from 20 pairs as 540 independent observations. This resamples whole
    clusters with replacement and takes the percentile interval of the
    resampled accuracies, which is the standard cluster bootstrap.

    With one row per cluster this reduces to an ordinary bootstrap, so it is
    safe to use for the clean baseline too.
    """
    correct = np.asarray(correct, dtype=bool)
    clusters = np.asarray(clusters)
    if correct.size == 0:
        return (float("nan"), float("nan"))

    groups = {}
    for value, key in zip(correct, clusters):
        groups.setdefault(key, []).append(bool(value))
    keys = list(groups)
    if len(keys) < 2:
        return (float("nan"), float("nan"))

    counts = np.array([len(groups[k]) for k in keys], dtype=np.int64)
    successes = np.array([sum(groups[k]) for k in keys], dtype=np.int64)

    rng = np.random.default_rng(SEED if seed is None else seed)
    picks = rng.integers(0, len(keys), size=(resamples, len(keys)))
    totals = counts[picks].sum(axis=1)
    hits = successes[picks].sum(axis=1)
    accuracies = np.divide(hits, totals, out=np.full(resamples, np.nan),
                           where=totals > 0)
    tail = (1.0 - confidence) / 2.0 * 100
    return (float(np.nanpercentile(accuracies, tail)),
            float(np.nanpercentile(accuracies, 100 - tail)))


# --------------------------------------------------------------------------
# localisation
# --------------------------------------------------------------------------
def mask_metrics(predicted, ground_truth):
    """Pixel-level precision, recall, F1, IoU and localisation recall."""
    predicted = np.asarray(predicted) > 127
    ground_truth = np.asarray(ground_truth) > 127
    intersection = int((predicted & ground_truth).sum())
    union = int((predicted | ground_truth).sum())
    predicted_count = int(predicted.sum())
    truth_count = int(ground_truth.sum())
    precision = intersection / predicted_count if predicted_count else 0.0
    recall = intersection / truth_count if truth_count else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "iou": intersection / union if union else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "localization_recall": 1.0 if intersection > 0 else 0.0,
        "predicted_pixels": predicted_count,
        "truth_pixels": truth_count,
    }


# --------------------------------------------------------------------------
# reconstruction quality
# --------------------------------------------------------------------------
def image_quality(reference_path, candidate_path):
    """SSIM and PSNR between the clean reference and the reconstructed image."""
    from PIL import Image
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    reference = np.array(Image.open(reference_path).convert("RGB"))
    candidate = np.array(Image.open(candidate_path).convert("RGB"))
    if reference.shape != candidate.shape:
        candidate = np.array(
            Image.open(candidate_path).convert("RGB").resize(
                (reference.shape[1], reference.shape[0]), Image.BICUBIC))
    ssim = structural_similarity(reference, candidate, channel_axis=2)
    psnr = peak_signal_noise_ratio(reference, candidate, data_range=255)
    return {"ssim": float(ssim), "psnr": float(psnr)}
