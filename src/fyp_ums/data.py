"""Dataset scanning, identity-disjoint splitting and pair construction.

Implements Section 3.4.1 of the thesis: identities are partitioned 70/15/15 so
that no identity appears in more than one split, and balanced positive and
negative verification pairs are generated inside each split.
"""
from __future__ import annotations

import csv
import random
from math import comb
from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass(frozen=True)
class Pair:
    pair_id: str
    image1_path: str
    image2_path: str
    identity1: str
    identity2: str
    label: int  # 1 = same identity, 0 = different identity


PAIR_FIELDS = ["pair_id", "image1_path", "image2_path", "identity1", "identity2", "label"]


def scan_identities(root: Path | None = None) -> dict[str, list[Path]]:
    """Return {identity: [image paths]} for identities with enough images."""
    root = Path(root or config.DATA_RAW_LFW)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}\n"
            "Expected layout: data/raw/lfw/<identity_name>/<image>.jpg\n"
            "Run scripts/download_lfw.py to fetch the dataset."
        )
    identities: dict[str, list[Path]] = {}
    for identity_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        images = sorted(
            p for p in identity_dir.iterdir()
            if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS
        )
        if len(images) >= config.MIN_IMAGES_PER_IDENTITY:
            identities[identity_dir.name] = images
    if not identities:
        raise RuntimeError(
            f"No identity in {root} has at least {config.MIN_IMAGES_PER_IDENTITY} "
            "usable images. The dataset directory looks empty."
        )
    return identities


def split_identities(identities: dict[str, list[Path]], seed: int = config.SEED):
    """Partition identity names into train/val/test with no identity shared."""
    names = sorted(identities)
    rng = random.Random(seed)
    rng.shuffle(names)
    n = len(names)
    n_train = int(n * config.SPLIT_RATIOS["train"])
    n_val = int(n * config.SPLIT_RATIOS["val"])
    return {
        "train": names[:n_train],
        "val": names[n_train:n_train + n_val],
        "test": names[n_train + n_val:],
    }


def build_pairs(identities, names, seed, max_positive_per_identity=None):
    """Balanced positive and negative pairs for one split."""
    rng = random.Random(seed)
    positives: list[tuple[str, Path, str, Path]] = []
    for name in names:
        images = identities[name]
        combos = [
            (images[i], images[j])
            for i in range(len(images))
            for j in range(i + 1, len(images))
        ]
        if max_positive_per_identity is not None and len(combos) > max_positive_per_identity:
            combos = rng.sample(combos, max_positive_per_identity)
        for a, b in combos:
            positives.append((name, a, name, b))

    negatives: list[tuple[str, Path, str, Path]] = []
    if len(names) >= 2:
        seen: set[tuple[str, str, str, str]] = set()
        attempts = 0
        target = len(positives)
        # Cap the search so a tiny dataset cannot spin forever.
        while len(negatives) < target and attempts < target * 50 + 1000:
            attempts += 1
            a_name, b_name = rng.sample(names, 2)
            a = rng.choice(identities[a_name])
            b = rng.choice(identities[b_name])
            key = (a_name, a.name, b_name, b.name)
            if key in seen:
                continue
            seen.add(key)
            negatives.append((a_name, a, b_name, b))

    pairs: list[Pair] = []
    for index, (id1, img1, id2, img2) in enumerate(positives, start=1):
        pairs.append(Pair(f"pos_{index:06d}", str(img1), str(img2), id1, id2, 1))
    for index, (id1, img1, id2, img2) in enumerate(negatives, start=1):
        pairs.append(Pair(f"neg_{index:06d}", str(img1), str(img2), id1, id2, 0))
    return pairs


def write_pairs(pairs: list[Pair], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        for pair in pairs:
            writer.writerow({
                "pair_id": pair.pair_id,
                "image1_path": pair.image1_path,
                "image2_path": pair.image2_path,
                "identity1": pair.identity1,
                "identity2": pair.identity2,
                "label": pair.label,
            })
    return path


def read_pairs(path: Path) -> list[Pair]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return [
            Pair(
                row["pair_id"], row["image1_path"], row["image2_path"],
                row["identity1"], row["identity2"], int(row["label"]),
            )
            for row in csv.DictReader(handle)
        ]


def count_positive_pairs(identities, names):
    """How many positive pairs a split would contain, without building them."""
    return sum(comb(len(identities[name]), 2) for name in names)


def make_all_pairs(root=None, out_dir=None, seed=config.SEED,
                   max_positive_per_identity=None, materialise_train=False):
    """Scan, split and write pairs for every split. Returns a summary dict.

    The training split is not used anywhere in the experiment: the verification
    backbone and both inpainting models are pre-trained, and both localisers are
    training-free (Section 3.4.1). Building its pairs would materialise several
    hundred thousand rows that nothing reads, because a few identities with
    hundreds of images dominate the pair count. Its counts are computed
    analytically instead, so Table 4.5 can still report them, and no CSV is
    written. Pass materialise_train=True to build it anyway.
    """
    identities = scan_identities(root)
    splits = split_identities(identities, seed)
    out_dir = Path(out_dir or config.DATA_PAIRS)
    summary = {}
    for offset, (split, names) in enumerate(splits.items()):
        if split == "train" and not materialise_train:
            positive = count_positive_pairs(identities, names)
            summary[split] = {
                "identities": len(names),
                "positive_pairs": positive,
                "negative_pairs": positive,
                "total_pairs": 2 * positive,
                "csv": None,
                "note": "counts only; the training split is unused (Section 3.4.1)",
            }
            continue
        pairs = build_pairs(identities, names, seed + offset, max_positive_per_identity)
        path = write_pairs(pairs, out_dir / f"{split}_pairs.csv")
        summary[split] = {
            "identities": len(names),
            "positive_pairs": sum(1 for p in pairs if p.label == 1),
            "negative_pairs": sum(1 for p in pairs if p.label == 0),
            "total_pairs": len(pairs),
            "csv": str(path),
        }
    return summary
