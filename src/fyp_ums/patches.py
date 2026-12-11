"""Patch generation and application (Section 4.4.1).

Three patch families are rendered once as image files and then applied to face
images, scaled relative to the detected face box. Every application writes a
binary ground-truth mask that is used afterwards to score localisation. The
ground-truth mask is never an input to any detector (Section 3.7.1).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from . import config


# --------------------------------------------------------------------------
# Patch rendering
# --------------------------------------------------------------------------
def _noise_patch(size, rng):
    return rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)


def _naturalistic_patch(size, rng):
    """Smooth multi-frequency texture, loosely resembling a natural material."""
    grid = np.linspace(0, 2 * np.pi, size, dtype=np.float32)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    channels = []
    for _ in range(3):
        freq_a, freq_b = rng.uniform(0.5, 3.0, size=2)
        phase_a, phase_b = rng.uniform(0, 2 * np.pi, size=2)
        field = (
            np.sin(freq_a * xx + phase_a)
            + np.cos(freq_b * yy + phase_b)
            + 0.5 * np.sin(freq_a * (xx + yy) + phase_b)
        )
        field = (field - field.min()) / (np.ptp(field) + 1e-8)
        channels.append((60 + 150 * field).astype(np.uint8))
    return np.stack(channels, axis=-1)


def _face_like_patch(size, rng):
    """Synthetic face-like motif. Not optimised against FaceNet (Section 1.6)."""
    image = np.full((size, size, 3), 200, dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx, radius = size / 2, size / 2, size * 0.45
    oval = (((yy - cy) / radius) ** 2 + ((xx - cx) / (radius * 0.8)) ** 2) <= 1.0
    skin = rng.integers(150, 220, size=3)
    image[oval] = skin
    for dx in (-0.22, 0.22):
        ey, ex = cy - size * 0.10, cx + size * dx
        eye = ((yy - ey) ** 2 + (xx - ex) ** 2) <= (size * 0.07) ** 2
        image[eye] = rng.integers(20, 70, size=3)
    mouth = (np.abs(yy - (cy + size * 0.22)) <= size * 0.035) & (
        np.abs(xx - cx) <= size * 0.20)
    image[mouth] = rng.integers(90, 140, size=3)
    nose = (np.abs(xx - cx) <= size * 0.04) & (
        np.abs(yy - (cy + size * 0.04)) <= size * 0.10)
    image[nose] = np.clip(skin.astype(int) - 40, 0, 255)
    return image


_RENDERERS = {
    "noise": _noise_patch,
    "naturalistic": _naturalistic_patch,
    "face_like": _face_like_patch,
}


def generate_patch_files(out_dir=None, seed=config.SEED):
    """Render every (type, size) patch file once. Returns {(type, size): path}."""
    out_dir = Path(out_dir or config.PATCH_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    created = {}
    for type_index, patch_type in enumerate(config.PATCH_TYPES):
        for size_index, size_name in enumerate(config.PATCH_SIZES):
            pixels = config.PATCH_SOURCE_PIXELS[size_name]
            rng = np.random.default_rng(seed + 100 * type_index + size_index)
            array = _RENDERERS[patch_type](pixels, rng)
            path = out_dir / f"{patch_type}_{size_name}.png"
            Image.fromarray(array).save(path)
            created[(patch_type, size_name)] = path
    return created


# --------------------------------------------------------------------------
# Patch application
# --------------------------------------------------------------------------
def placement_top_left(face_box, position, patch_pixels, image_size):
    """Top-left corner for a patch of the given size at a named face position."""
    x1, y1, x2, y2 = face_box
    box_w, box_h = x2 - x1, y2 - y1
    fy, fx = config.PATCH_POSITION_ANCHORS[position]
    centre_y = y1 + fy * box_h
    centre_x = x1 + fx * box_w
    top = int(round(centre_y - patch_pixels / 2))
    left = int(round(centre_x - patch_pixels / 2))
    width, height = image_size
    top = max(0, min(top, height - patch_pixels))
    left = max(0, min(left, width - patch_pixels))
    return top, left


def apply_patch(image_path, patch_path, face_box, size_name, position,
                out_image_path, out_mask_path):
    """Paste a patch onto an image and write the image and its binary mask.

    The patch side length is ``ratio * face_box_width`` (Table 4.6), so the
    occluded fraction of the face is held constant across images.
    """
    image = Image.open(image_path).convert("RGB")
    patch = Image.open(patch_path).convert("RGB")
    x1, _, x2, _ = face_box
    ratio = config.PATCH_SIZES[size_name]
    patch_pixels = max(8, int(round(ratio * (x2 - x1))))
    patch_pixels = min(patch_pixels, min(image.size) - 1)
    resample = (Image.NEAREST if config.PATCH_RESAMPLE == "nearest"
                else Image.BICUBIC)
    patch = patch.resize((patch_pixels, patch_pixels), resample)

    top, left = placement_top_left(face_box, position, patch_pixels, image.size)
    patched = image.copy()
    patched.paste(patch, (left, top))

    mask = np.zeros((image.size[1], image.size[0]), dtype=np.uint8)
    mask[top:top + patch_pixels, left:left + patch_pixels] = 255

    Path(out_image_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_mask_path).parent.mkdir(parents=True, exist_ok=True)
    patched.save(out_image_path)
    Image.fromarray(mask).save(out_mask_path)
    return {
        "patch_x": left,
        "patch_y": top,
        "patch_pixels": patch_pixels,
        "image_width": image.size[0],
        "image_height": image.size[1],
    }
