"""Central configuration for the adversarial patch defense pipeline.

Every tunable constant used anywhere in the pipeline is declared here so that
the values reported in the thesis (Table 4.10) can be read off one file and so
that no magic number is buried in the implementation.

Sections of the thesis that depend on these values:
  3.4.1  dataset splitting strategy
  4.4.1  patch generation and application
  4.4.2  entropy-inspired localisation
  4.4.3  PAD-inspired proxy localisation
  4.6    detector parameter selection and tuning protocol
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42

# --------------------------------------------------------------------------
# Paths (all relative to the project root)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

def _resolve_lfw_root():
    """Where the LFW images live.

    Resolution order:
      1. the LFW_ROOT environment variable,
      2. a path written in data/lfw_root.txt,
      3. the default data/raw/lfw inside the project.

    The indirection lets the dataset stay wherever it was unpacked. Keeping
    13,233 small files out of a OneDrive-synced folder avoids a very slow sync
    and the half-synced directories that causes.
    """
    override = os.environ.get("LFW_ROOT")
    if override:
        return Path(override)
    pointer = PROJECT_ROOT / "data" / "lfw_root.txt"
    if pointer.is_file():
        text = pointer.read_text(encoding="utf-8").strip()
        if text:
            return Path(text)
    return PROJECT_ROOT / "data" / "raw" / "lfw"


DATA_RAW_LFW = _resolve_lfw_root()
DATA_PAIRS = PROJECT_ROOT / "data" / "pairs"
PATCH_DIR = PROJECT_ROOT / "patches"
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_PATCHED = OUT_DIR / "patched_images"
OUT_MASKS_GT = OUT_DIR / "masks" / "ground_truth"
OUT_MASKS_PRED = OUT_DIR / "masks" / "predicted"
OUT_RECON = OUT_DIR / "reconstructed"
OUT_RESULTS = OUT_DIR / "results"
# The validation-split patched set used to select detector constants
# (Section 4.6). Kept apart from the test outputs above so the two can
# never be confused for one another.
OUT_TUNING = OUT_DIR / "tuning"

# Pre-trained checkpoints live inside the project so the whole experiment is
# self-contained and reproducible from one folder. torch.hub looks under
# $TORCH_HOME/hub/checkpoints, so FaceNet and LaMa both resolve to
# models/hub/checkpoints. Set TORCH_HOME yourself before importing this package
# if you would rather keep the checkpoints in the default user cache.
MODELS_DIR = PROJECT_ROOT / "models"
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR))

# DeepFill v2 source and checkpoint. Override with environment variables if your
# layout differs.
DEEPFILL_REPO = Path(os.environ.get(
    "DEEPFILL_REPO", PROJECT_ROOT / "external" / "deepfillv2-pytorch"))
def _resolve_deepfill_checkpoint():
    """The DeepFill v2 weights file.

    The repository publishes four checkpoints under different names, so rather
    than insisting on one spelling this picks up whatever .pth is sitting in
    pretrained/. A CelebA-HQ file is preferred over Places2, since the data here
    is faces. DEEPFILL_CHECKPOINT overrides everything.
    """
    override = os.environ.get("DEEPFILL_CHECKPOINT")
    if override:
        return Path(override)
    folder = DEEPFILL_REPO / "pretrained"
    preferred = folder / "states_tf_celebahq.pth"
    if preferred.is_file():
        return preferred
    if folder.is_dir():
        found = sorted(folder.glob("*.pth"))
        for candidate in found:
            if "celebahq" in candidate.name.lower():
                return candidate
        if found:
            return found[0]
    return preferred


DEEPFILL_CHECKPOINT = _resolve_deepfill_checkpoint()

# --------------------------------------------------------------------------
# Dataset splitting (Section 3.4.1)
# --------------------------------------------------------------------------
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
MIN_IMAGES_PER_IDENTITY = 2
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# --------------------------------------------------------------------------
# Face verification backbone (Section 4.4)
# --------------------------------------------------------------------------
FACENET_PRETRAINED = "vggface2"
FACENET_IMAGE_SIZE = 160
FACENET_MARGIN = 0
# Distance metric on L2-normalised 512-d embeddings. Smaller means more similar.
DISTANCE = "euclidean"

# --------------------------------------------------------------------------
# Patch variables (Table 4.6)
# --------------------------------------------------------------------------
PATCH_TYPES = ("noise", "naturalistic", "face_like")
PATCH_SIZES = {"small": 0.12, "medium": 0.20, "large": 0.30}
PATCH_POSITIONS = ("forehead", "cheek", "nose_center")
# Source patch files are rendered at these pixel sizes, then rescaled relative
# to the detected face box at application time.
PATCH_SOURCE_PIXELS = {"small": 50, "medium": 100, "large": 150}
# Relative anchor of each position inside the detected face box, as
# (y_fraction, x_fraction) of the box measured from its top-left corner.
PATCH_POSITION_ANCHORS = {
    "forehead": (0.22, 0.50),
    "cheek": (0.62, 0.30),
    "nose_center": (0.50, 0.50),
}
PAIRS_PER_CONDITION = 20
# Validation pairs per condition used to select detector constants
# (Section 4.6). Separate from the line above: these come from the
# validation split and never appear in a reported result.
TUNING_PAIRS_PER_CONDITION = 10
# Resampling filter used when a patch file is scaled to the face box. Nearest
# neighbour is used so that a high-frequency patch keeps its high-frequency
# content: bicubic downscaling averages a noise patch into a smooth block and
# would silently change the patch family being tested.
PATCH_RESAMPLE = "nearest"


# --------------------------------------------------------------------------
# Optimised patch attack (Chapter 5)
# --------------------------------------------------------------------------
# A fourth patch family whose pixels are optimised against FaceNet for each
# pair (attack.py). It uses the same three sizes and three positions as the
# simulated families above, so only the content of the patch differs. It is
# kept out of PATCH_TYPES on purpose: the detector constants are tuned on the
# three simulated families only (Section 4.6), so the optimised family is a
# held-out patch family for the detectors.
ATTACK_PATCH_TYPES = ("optimised",)


@dataclass(frozen=True)
class AttackConfig:
    """Settings of the optimised patch attack (Section 5.3)."""

    # Adam on the patch pixels, which are kept in [0, 1].
    learning_rate: float = 0.05
    max_steps: int = 200
    # The loss asks for the distance to end up this far beyond the threshold,
    # so that re-detection and 8-bit quantisation do not undo the attack.
    margin: float = 0.10
    # Random shift of the face crop, in pixels, at every step.
    box_jitter: int = 2
    # Score the quantised patched image with the real pipeline this often and
    # stop as soon as the decision has changed.
    check_every: int = 10


ATTACK = AttackConfig()


@dataclass(frozen=True)
class EntropyParams:
    """Parameters of the entropy-inspired localiser (Section 4.4.2)."""

    quantisation_levels: int = 16
    disk_radius: int = 7
    threshold_percentile: float = 94.0
    morph_kernel: int = 5
    # Candidate regions must cover between these fractions of the search region.
    min_region_fraction: float = 0.005
    max_region_fraction: float = 0.40
    # "response" keeps the candidate with the highest mean suspicion, "largest"
    # keeps the biggest candidate.
    region_selection: str = "response"
    # Replace the selected region by its bounding box. A patch is a contiguous
    # compact area, so the bounding box recovers the parts of it whose local
    # statistics did not exceed the threshold.
    fill_bounding_box: bool = True
    # Localise inside the detected face box rather than the whole image.
    restrict_to_face: bool = True
    # Expand the face box by this fraction before searching.
    face_box_margin: float = 0.10


@dataclass(frozen=True)
class PadParams:
    """Parameters of the PAD-inspired proxy localiser (Section 4.4.3)."""

    jpeg_quality: int = 75
    variance_window: int = 9
    edge_window: int = 15
    contrast_window: int = 31
    # Fusion weights for (recompression, variance, edge, contrast).
    fusion_weights: tuple = (0.25, 0.25, 0.25, 0.25)
    threshold_percentile: float = 94.0
    morph_kernel: int = 5
    min_region_fraction: float = 0.005
    max_region_fraction: float = 0.40
    region_selection: str = "response"
    fill_bounding_box: bool = True
    restrict_to_face: bool = True
    face_box_margin: float = 0.10


@dataclass(frozen=True)
class ReconstructionConfig:
    """Reconstruction settings (Section 4.4.4)."""

    # Dilate the predicted mask before inpainting so patch edges are not left
    # behind. Set to 0 to inpaint exactly the predicted region.
    mask_dilation: int = 3


RECONSTRUCTION = ReconstructionConfig()

# --------------------------------------------------------------------------
# Detector parameter selection (Section 4.6)
# --------------------------------------------------------------------------
# The dataclass defaults above are the starting values taken from the two
# source methods. They are not the operating values.
#
# Section 4.6 requires the operating constants to be chosen on the validation
# split and frozen before the test split is touched. The ``tune`` stage does
# that and writes its choice, together with the full sweep it searched, to
# outputs/results/detector_params.json. When that file exists the values in it
# are what the detectors run with; when it does not, the defaults are used and
# ``PARAMS_ARE_TUNED`` is False, so the run is self-describing about which of
# the two it is. Delete the file to go back to the defaults.

ENTROPY_DEFAULTS = EntropyParams()
PAD_DEFAULTS = PadParams()

TUNED_PARAMS_PATH = OUT_RESULTS / "detector_params.json"


def _load_tuned(name, defaults):
    """Overlay the tuned values for one detector onto its defaults."""
    try:
        data = json.loads(TUNED_PARAMS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return defaults, False
    chosen = (data.get(name) or {}).get("parameters")
    if not isinstance(chosen, dict):
        return defaults, False
    allowed = {f.name for f in dataclasses.fields(defaults)}
    updates = {k: v for k, v in chosen.items() if k in allowed}
    if "fusion_weights" in updates:
        updates["fusion_weights"] = tuple(updates["fusion_weights"])
    if not updates:
        return defaults, False
    return dataclasses.replace(defaults, **updates), True


def reload_detector_params():
    """Re-read the tuned parameters. Called after the tune stage writes them.

    The ``all`` pipeline runs tune and detect in one process, so the module
    globals have to be refreshed between the two; otherwise detect would use
    whatever was on disk when the process started.
    """
    global ENTROPY, PAD, ENTROPY_IS_TUNED, PAD_IS_TUNED, PARAMS_ARE_TUNED
    ENTROPY, ENTROPY_IS_TUNED = _load_tuned("entropy_inspired", ENTROPY_DEFAULTS)
    PAD, PAD_IS_TUNED = _load_tuned("pad_inspired", PAD_DEFAULTS)
    PARAMS_ARE_TUNED = ENTROPY_IS_TUNED and PAD_IS_TUNED
    return PARAMS_ARE_TUNED


ENTROPY, ENTROPY_IS_TUNED = _load_tuned("entropy_inspired", ENTROPY_DEFAULTS)
PAD, PAD_IS_TUNED = _load_tuned("pad_inspired", PAD_DEFAULTS)
PARAMS_ARE_TUNED = ENTROPY_IS_TUNED and PAD_IS_TUNED

DETECTORS = ("entropy_inspired", "pad_inspired")
RECONSTRUCTORS = ("deepfill", "lama")
# Condition label -> (detector, reconstructor), Table 4.1.
COMBINATIONS = {
    "C1": ("entropy_inspired", "deepfill"),
    "C2": ("entropy_inspired", "lama"),
    "C3": ("pad_inspired", "deepfill"),
    "C4": ("pad_inspired", "lama"),
}

# --------------------------------------------------------------------------
# Evaluation (Section 4.5)
# --------------------------------------------------------------------------
TARGET_FAR = 0.01


def all_conditions():
    """The 27 patch conditions: 3 types x 3 sizes x 3 positions."""
    return [
        (t, s, p)
        for t in PATCH_TYPES
        for s in PATCH_SIZES
        for p in PATCH_POSITIONS
    ]


def attack_conditions():
    """The 9 optimised-patch conditions: 3 sizes x 3 positions."""
    return [
        (t, s, p)
        for t in ATTACK_PATCH_TYPES
        for s in PATCH_SIZES
        for p in PATCH_POSITIONS
    ]


def as_dict():
    """Flat record of every parameter, written into each run's manifest."""
    return {
        "seed": SEED,
        "split_ratios": SPLIT_RATIOS,
        "min_images_per_identity": MIN_IMAGES_PER_IDENTITY,
        "facenet_pretrained": FACENET_PRETRAINED,
        "facenet_image_size": FACENET_IMAGE_SIZE,
        "facenet_margin": FACENET_MARGIN,
        "distance": DISTANCE,
        "patch_types": list(PATCH_TYPES),
        "patch_sizes": PATCH_SIZES,
        "patch_positions": list(PATCH_POSITIONS),
        "patch_source_pixels": PATCH_SOURCE_PIXELS,
        "pairs_per_condition": PAIRS_PER_CONDITION,
        "entropy": asdict(ENTROPY),
        "pad": asdict(PAD),
        "mask_dilation": RECONSTRUCTION.mask_dilation,
        "target_far": TARGET_FAR,
        "attack_patch_types": list(ATTACK_PATCH_TYPES),
        "attack": asdict(ATTACK),
    }
