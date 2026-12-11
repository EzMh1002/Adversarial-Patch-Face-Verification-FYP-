"""FaceNet-style verification backbone (Section 4.4).

MTCNN alignment followed by InceptionResnetV1 embedding extraction. The model
is used for inference only; nothing here is trained or fine-tuned.

Embeddings and face boxes are memoised per image file. The pair lists reuse
each image many times over - the validation split is 25,984 pairs drawn from
1,218 distinct images - so without this the same face is detected and embedded
around forty times. The cache key includes the file's size and modification
time, so a file rewritten during a run (a patched or reconstructed image) is
recomputed rather than served stale. Results are identical either way; only the
running time changes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from . import config


class FaceNotFoundError(RuntimeError):
    """Raised when MTCNN cannot find a face in an image."""


class FaceNetVerifier:
    def __init__(self, pretrained=config.FACENET_PRETRAINED,
                 image_size=config.FACENET_IMAGE_SIZE,
                 margin=config.FACENET_MARGIN, device=None):
        try:
            import torch
            from facenet_pytorch import InceptionResnetV1, MTCNN
        except Exception as exc:  # pragma: no cover - environment problem
            raise RuntimeError(
                "FaceNet dependencies are missing. Create the main environment "
                "with scripts/setup_windows.ps1, or install manually:\n"
                "  pip install -r requirements.txt"
            ) from exc

        self._torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_size = image_size
        self.detector = MTCNN(
            image_size=image_size, margin=margin, keep_all=False,
            post_process=True, device=self.device,
        )
        self.model = InceptionResnetV1(pretrained=pretrained).eval().to(self.device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self._embedding_cache = {}
        self._box_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0

    # -- caching ---------------------------------------------------------
    @staticmethod
    def _cache_key(image_path):
        """Identify a file by path, size and modification time."""
        path = Path(image_path)
        try:
            stat = path.stat()
            return (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
        except OSError:
            return (str(path), None, None)

    def clear_cache(self):
        self._embedding_cache.clear()
        self._box_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0

    def cache_summary(self):
        total = self.cache_hits + self.cache_misses
        share = (self.cache_hits / total) if total else 0.0
        return {
            "embeddings_computed": self.cache_misses,
            "cache_hits": self.cache_hits,
            "hit_rate": round(share, 4),
            "cached_images": len(self._embedding_cache),
        }

    # -- detection -------------------------------------------------------
    def detect_box(self, image_path):
        """Return the face bounding box (x1, y1, x2, y2) in image coordinates."""
        key = self._cache_key(image_path)
        cached = self._box_cache.get(key)
        if cached is not None:
            if isinstance(cached, FaceNotFoundError):
                raise cached
            return cached
        try:
            box = self._detect_box_uncached(image_path)
        except FaceNotFoundError as exc:
            self._box_cache[key] = exc
            raise
        self._box_cache[key] = box
        return box

    def _detect_box_uncached(self, image_path):
        image = Image.open(image_path).convert("RGB")
        boxes, probs = self.detector.detect(image)
        if boxes is None or len(boxes) == 0:
            raise FaceNotFoundError(f"No face detected in {image_path}")
        best = int(np.argmax(probs))
        box = boxes[best]
        width, height = image.size
        x1 = max(0, int(round(float(box[0]))))
        y1 = max(0, int(round(float(box[1]))))
        x2 = min(width, int(round(float(box[2]))))
        y2 = min(height, int(round(float(box[3]))))
        if x2 <= x1 or y2 <= y1:
            raise FaceNotFoundError(f"Degenerate face box in {image_path}")
        return x1, y1, x2, y2

    # -- embedding -------------------------------------------------------
    def embed(self, image_path):
        """Aligned-face embedding, L2-normalised, shape (512,)."""
        key = self._cache_key(image_path)
        cached = self._embedding_cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            if isinstance(cached, FaceNotFoundError):
                raise cached
            return cached
        self.cache_misses += 1
        try:
            vector = self._embed_uncached(image_path)
        except FaceNotFoundError as exc:
            self._embedding_cache[key] = exc
            raise
        self._embedding_cache[key] = vector
        return vector

    def _embed_uncached(self, image_path):
        image = Image.open(image_path).convert("RGB")
        face = self.detector(image)
        if face is None:
            raise FaceNotFoundError(f"No face detected in {image_path}")
        if face.ndim == 4:
            face = face[0]
        with self._torch.no_grad():
            vector = self.model(face.unsqueeze(0).to(self.device))
        return vector.squeeze(0).cpu().numpy()

    def distance(self, path_a, path_b):
        """Euclidean distance between the two embeddings. Smaller is closer."""
        a = self.embed(path_a)
        b = self.embed(path_b)
        return float(np.linalg.norm(a - b))
