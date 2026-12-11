"""Optimised adversarial patch attack against FaceNet (Chapter 5).

The three simulated patch families in patches.py are not optimised against the
verification model (Section 1.6). This module adds a fourth family that is: a
white-box patch whose pixels are optimised by gradient descent so that the
FaceNet verification decision of one specific pair changes.

Threat model
------------
* White-box: the attacker knows the FaceNet weights and the decision threshold.
* The attacker controls one square region of the first image of the pair, with
  the same three sizes and three positions as the simulated families, so the
  occluded area is identical and only the patch content differs.
* Genuine pair (same person): dodging. The patch is optimised to push the
  embedding distance above the threshold, so the system falsely rejects.
* Impostor pair (different people): impersonation. The patch is optimised to
  pull the distance below the threshold, so the system falsely accepts the
  first image as the identity of the second.

The optimisation runs through a differentiable copy of the exact preprocessing
used at verification time (MTCNN box, crop, resize to 160 x 160, fixed image
standardisation, InceptionResnetV1). The face box is jittered by a few pixels
at every step so that the patch still works when MTCNN re-detects the face on
the patched image, and the loss asks for a margin beyond the threshold so that
saving the patch as 8-bit pixels does not undo it. Every few steps the patched
image is quantised and scored with the real verification pipeline, and the
optimisation stops as soon as that real score has crossed the threshold.

Nothing here is trained. The FaceNet weights are frozen; only the patch pixels
of one image are optimised, once per pair and condition.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import config, patches


def _mtcnn_crop_box(verifier, image):
    """The integer crop box that facenet-pytorch's MTCNN uses for this image."""
    boxes, probs = verifier.detector.detect(image)
    if boxes is None or len(boxes) == 0:
        return None
    box = boxes[int(np.argmax(probs))]
    width, height = image.size
    margin = config.FACENET_MARGIN
    size = config.FACENET_IMAGE_SIZE
    margin_x = margin * (box[2] - box[0]) / (size - margin)
    margin_y = margin * (box[3] - box[1]) / (size - margin)
    return (
        int(max(box[0] - margin_x / 2, 0)),
        int(max(box[1] - margin_y / 2, 0)),
        int(min(box[2] + margin_x / 2, width)),
        int(min(box[3] + margin_y / 2, height)),
    )


def _embed_crop(torch, model, canvas, box, size):
    """Differentiable crop -> resize -> standardise -> embed, canvas in 0..255."""
    import torch.nn.functional as F

    x1, y1, x2, y2 = box
    face = canvas[:, y1:y2, x1:x2].unsqueeze(0)
    face = F.interpolate(face, size=(size, size), mode="bilinear",
                         align_corners=False, antialias=True)
    face = (face - 127.5) / 128.0
    return model(face)[0]


def goal(label):
    """'dodging' for a genuine pair, 'impersonation' for an impostor pair."""
    return "dodging" if int(label) == 1 else "impersonation"


def crossed(distance, label, threshold):
    """True when the verification decision is the wrong one for this pair."""
    accepted = distance <= threshold
    return accepted != bool(int(label))


def margin_loss(torch, distance, label, threshold, margin):
    """Zero once the distance is ``margin`` beyond the threshold on the wrong side."""
    if int(label) == 1:
        return torch.relu(threshold + margin - distance)
    return torch.relu(distance - (threshold - margin))


def optimise_patch(verifier, image_path, image2_path, face_box, size_name,
                   position, label, threshold, out_image_path, out_mask_path,
                   seed=config.SEED, settings=None):
    """Optimise one patch for one pair and write the patched image and its mask.

    The patch occupies exactly the square that ``patches.apply_patch`` would
    use for the same size and position, so the ground-truth mask, and with it
    every detection measure, is directly comparable with the simulated
    families.
    """
    import torch

    settings = settings or config.ATTACK
    started = time.perf_counter()
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    x1, _, x2, _ = face_box
    patch_pixels = max(8, int(round(config.PATCH_SIZES[size_name] * (x2 - x1))))
    patch_pixels = min(patch_pixels, min(image.size) - 1)
    top, left = patches.placement_top_left(face_box, position, patch_pixels, image.size)

    crop_box = _mtcnn_crop_box(verifier, image)
    if crop_box is None:
        raise RuntimeError(f"No face detected in {image_path}")

    model = verifier.model
    device = verifier.device
    target = torch.as_tensor(verifier.embed(image2_path), device=device)
    base = torch.as_tensor(np.asarray(image, dtype=np.float32), device=device)
    base = base.permute(2, 0, 1).contiguous()

    generator = torch.Generator().manual_seed(int(seed))
    patch = torch.rand((3, patch_pixels, patch_pixels), generator=generator)
    patch = patch.to(device).requires_grad_(True)
    optimiser = torch.optim.Adam([patch], lr=settings.learning_rate)
    rng = np.random.default_rng(int(seed))

    def compose(values):
        canvas = base.clone()
        canvas[:, top:top + patch_pixels, left:left + patch_pixels] = values * 255.0
        return canvas

    def real_distance(values):
        pixels = (values.detach().clamp(0, 1) * 255.0).round().to(torch.uint8)
        array = np.asarray(image).copy()
        array[top:top + patch_pixels, left:left + patch_pixels] = (
            pixels.permute(1, 2, 0).cpu().numpy())
        candidate = Image.fromarray(array)
        face = verifier.detector(candidate)
        if face is None:
            return None, candidate
        if face.ndim == 4:
            face = face[0]
        with torch.no_grad():
            vector = model(face.unsqueeze(0).to(device))[0]
        return float(torch.linalg.vector_norm(vector - target)), candidate

    jitter = settings.box_jitter
    best = None          # (score towards the goal, distance, image, step)
    steps_used = 0
    success = False
    for step in range(1, settings.max_steps + 1):
        dx, dy = (rng.integers(-jitter, jitter + 1, size=2) if jitter else (0, 0))
        box = (
            int(np.clip(crop_box[0] + dx, 0, width - 2)),
            int(np.clip(crop_box[1] + dy, 0, height - 2)),
            int(np.clip(crop_box[2] + dx, 2, width)),
            int(np.clip(crop_box[3] + dy, 2, height)),
        )
        embedding = _embed_crop(torch, model, compose(patch), box,
                                config.FACENET_IMAGE_SIZE)
        distance = torch.linalg.vector_norm(embedding - target)
        loss = margin_loss(torch, distance, label, threshold, settings.margin)
        optimiser.zero_grad()
        if loss.item() > 0:
            loss.backward()
            optimiser.step()
        with torch.no_grad():
            patch.clamp_(0.0, 1.0)
        steps_used = step

        if step % settings.check_every == 0 or step == settings.max_steps:
            measured, candidate = real_distance(patch)
            if measured is not None:
                score = measured if int(label) == 1 else -measured
                if best is None or score > best[0]:
                    best = (score, measured, candidate, step)
                if crossed(measured, label, threshold):
                    success = True
                    break

    if best is None:
        # MTCNN never found the face on any checked candidate. Keep the last
        # patch so the row still exists; verification will record the failure.
        _, candidate = real_distance(patch)
        best = (float("-inf"), float("nan"), candidate, steps_used)

    out_image_path = Path(out_image_path)
    out_mask_path = Path(out_mask_path)
    out_image_path.parent.mkdir(parents=True, exist_ok=True)
    out_mask_path.parent.mkdir(parents=True, exist_ok=True)
    best[2].save(out_image_path)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[top:top + patch_pixels, left:left + patch_pixels] = 255
    Image.fromarray(mask).save(out_mask_path)

    return {
        "patch_x": left,
        "patch_y": top,
        "patch_pixels": patch_pixels,
        "image_width": width,
        "image_height": height,
        "attack_goal": goal(label),
        "attack_steps": steps_used,
        "attack_best_step": best[3],
        "attack_distance": best[1],
        "attack_success": bool(success),
        "attack_seconds": time.perf_counter() - started,
    }
