"""Reconstruction backends (Section 4.4.4).

Each model is loaded once and reused for every image, so a 196 MB checkpoint is
not re-read per reconstruction.

If a backend is not installed the call fails with an explanation. No
reconstruction method is ever silently substituted for another, so a result
attributed to LaMa was produced by LaMa.

``opencv_debug`` is a Telea inpainting baseline used only to smoke-test the
pipeline. It is never reported as a defense result, because classical
inpainting was rejected as insufficient at the proposal stage.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import config


class ReconstructionError(RuntimeError):
    pass


# Loaded models, kept alive between images.
_MODELS: dict[str, object] = {}


def _prepare_mask(mask_path, dilation):
    """Binary mask, optionally dilated so patch edges are not left behind."""
    mask = np.array(Image.open(mask_path).convert("L"))
    if dilation and dilation > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilation + 1, 2 * dilation + 1))
        mask = cv2.dilate(mask, kernel)
    return (mask > 127).astype(np.uint8) * 255


def _composite(original, inpainted, mask):
    """Keep the original pixels everywhere except inside the mask.

    The inpainting models resize internally and return a full image whose
    unmasked pixels differ slightly from the input. A defense must only repair
    the region it identified, so the result is composited back over the
    original. Without this, SSIM against the clean reference measures resizing
    artefacts rather than reconstruction quality.
    """
    original_array = np.array(original.convert("RGB"), dtype=np.uint8)
    inpainted_array = np.array(inpainted.convert("RGB"), dtype=np.uint8)
    selection = (mask > 127)[..., None]
    return Image.fromarray(
        np.where(selection, inpainted_array, original_array).astype(np.uint8))


# --------------------------------------------------------------------------
# LaMa
# --------------------------------------------------------------------------
def _lama(image, mask):
    if "lama" not in _MODELS:
        try:
            from simple_lama_inpainting import SimpleLama
        except ImportError as exc:
            raise ReconstructionError(
                "LaMa is not installed in this environment.\n"
                '  pip install "fire>=0.6"\n'
                '  pip install --no-deps "simple-lama-inpainting==0.1.2"') from exc
        _MODELS["lama"] = SimpleLama()
    result = _MODELS["lama"](image, Image.fromarray(mask))
    if result.size != image.size:
        result = result.resize(image.size, Image.BICUBIC)
    return _composite(image, result, mask)


# --------------------------------------------------------------------------
# DeepFill v2
# --------------------------------------------------------------------------
def _deepfill(image, mask):
    """DeepFill v2 inpainting.

    Follows the reference test.py of nipponjo/deepfillv2-pytorch exactly:
    the generator takes a five-channel input (masked RGB, a ones plane, and the
    mask), the image is cropped to a multiple of eight rather than resized, and
    the network class is chosen from the checkpoint's own keys, because the
    TensorFlow-converted weights fit a different class from the fine-tuned ones.
    """
    import torch

    if "deepfill" not in _MODELS:
        repo = Path(config.DEEPFILL_REPO)
        checkpoint = Path(config.DEEPFILL_CHECKPOINT)
        if not (repo / "model" / "networks.py").is_file():
            raise ReconstructionError(
                f"DeepFill v2 source not found at {repo}.\n"
                "  git clone https://github.com/nipponjo/deepfillv2-pytorch "
                f'"{repo}"')
        if not checkpoint.is_file():
            raise ReconstructionError(
                f"DeepFill v2 checkpoint not found at {checkpoint}.\n"
                "See the README: it is a manual download from Google Drive.")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

        try:
            # torch 2.6+ defaults weights_only=True. A state dict of tensors
            # loads fine that way; fall back for checkpoints that do not.
            try:
                state = torch.load(checkpoint, map_location="cpu")["G"]
            except Exception:
                state = torch.load(
                    checkpoint, map_location="cpu", weights_only=False)["G"]
        except Exception as exc:
            raise ReconstructionError(
                f"Could not read the DeepFill v2 checkpoint {checkpoint}: {exc}\n"
                "A partial or HTML-error download is the usual cause; "
                "re-download it.") from exc

        # The TF-converted weights are flat (conv1...), the fine-tuned weights
        # are nested under stage1/stage2. Pick the matching class.
        if "stage1.conv1.conv.weight" in state:
            from model.networks import Generator
            variant = "networks.py (fine-tuned weights)"
        else:
            from model.networks_tf import Generator
            variant = "networks_tf.py (TF-converted weights)"

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        generator = Generator(cnum_in=5, cnum=48, return_flow=False).to(device)
        try:
            generator.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise ReconstructionError(
                f"The checkpoint does not fit {variant}: {exc}") from exc
        generator.eval()
        _MODELS["deepfill"] = (generator, device)

    generator, device = _MODELS["deepfill"]

    array = np.array(image.convert("RGB"))
    tensor = torch.from_numpy(array).permute(2, 0, 1).float().div(255.0)
    mask_tensor = torch.from_numpy((mask > 127).astype(np.float32)).unsqueeze(0)

    # Crop to a multiple of eight, as the reference does.
    _, height, width = tensor.shape
    grid_h, grid_w = height // 8 * 8, width // 8 * 8
    if grid_h == 0 or grid_w == 0:
        raise ReconstructionError("Image is smaller than the 8 px grid")
    image_in = (tensor[:, :grid_h, :grid_w].unsqueeze(0) * 2 - 1.0).to(device)
    mask_in = mask_tensor[:, :grid_h, :grid_w].unsqueeze(0).to(device)

    masked = image_in * (1.0 - mask_in)
    ones = torch.ones_like(masked)[:, 0:1, :, :]
    stacked = torch.cat([masked, ones, ones * mask_in], dim=1)

    with torch.inference_mode():
        _, stage2 = generator(stacked, mask_in)

    inpainted = image_in * (1.0 - mask_in) + stage2 * mask_in
    out = ((inpainted[0].permute(1, 2, 0) + 1) * 127.5).clamp(0, 255)
    out = out.to(device="cpu", dtype=torch.uint8).numpy()

    # Put the processed region back into a full-size image so the few pixels
    # dropped by the grid crop keep their original values.
    full = array.copy()
    full[:grid_h, :grid_w] = out
    return _composite(image, Image.fromarray(full), mask)


# --------------------------------------------------------------------------
# debug baseline
# --------------------------------------------------------------------------
def _opencv_debug(image, mask):
    array = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    filled = cv2.inpaint(array, (mask > 127).astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return Image.fromarray(cv2.cvtColor(filled, cv2.COLOR_BGR2RGB))


BACKENDS = {"lama": _lama, "deepfill": _deepfill, "opencv_debug": _opencv_debug}


def reconstruct(method, image_path, mask_path, output_path,
                cfg=config.RECONSTRUCTION):
    """Inpaint the masked region of an image. Returns elapsed seconds."""
    if method not in BACKENDS:
        raise ValueError(f"Unknown reconstruction method {method!r}. "
                         f"Valid: {', '.join(BACKENDS)}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    image = Image.open(image_path).convert("RGB")
    mask = _prepare_mask(mask_path, cfg.mask_dilation)
    if mask.shape[:2] != (image.size[1], image.size[0]):
        mask = np.array(Image.fromarray(mask).resize(image.size, Image.NEAREST))
    BACKENDS[method](image, mask).save(output_path)
    return time.perf_counter() - started


def available(method):
    """True if the backend can run in this environment."""
    if method == "opencv_debug":
        return True
    if method == "lama":
        try:
            import simple_lama_inpainting  # noqa: F401
            return True
        except Exception:
            return False
    if method == "deepfill":
        return (Path(config.DEEPFILL_REPO) / "model" / "networks.py").is_file() \
            and Path(config.DEEPFILL_CHECKPOINT).is_file()
    return False


def describe(method):
    """Short status string for the environment check."""
    if method == "opencv_debug":
        return "built in (debug only)"
    if available(method):
        return "ready"
    if method == "lama":
        return "not installed"
    return "source or checkpoint missing"
