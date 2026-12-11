# Adversarial Patch Detection for Face Verification

Final year project, Bachelor of Computer Science (Data Science) with Honours, Universiti Malaysia Sabah, 2026.
Author: **Lim Ming Herng**

Face verification systems can be fooled by an adversarial patch: a small sticker-like pattern placed on the face. This project measures how vulnerable a FaceNet verification system is to such patches, and tests a training-free defence that **finds the patch and repaints it** with a generative inpainting model before verification.

## Pipeline

1. **Verify:** MTCNN face alignment and pretrained FaceNet (VGGFace2) embeddings. The Euclidean distance threshold is chosen on a clean validation split of an identity-disjoint LFW pair set, then frozen.
2. **Attack:** patches of 4 families (noise, naturalistic, face-like, and patches optimised against FaceNet by gradient descent) at 3 sizes and 3 positions, for 36 conditions in total.
3. **Detect:** two training-free localisers. One is entropy-inspired. The other is PAD-inspired and fuses a JPEG-recompression residual with local variation.
4. **Repair:** generative inpainting with **DeepFill v2** or **LaMa**, composited back over the original image.
5. **Re-verify and compare** the four defence combinations (C1–C4) on accuracy, robustness and speed.

## Key results (LFW, 100 source pairs per condition)

| | Result |
|---|---|
| Clean verification accuracy | **97.1%** on 8,350 test pairs |
| Accuracy under optimised patches | **53.3%** (45% of decisions flipped) |
| Simulated (non-optimised) patches | changed only ~1% of decisions |
| PAD-inspired localisation recall | **97.2%** (simulated) and **99.9%** (held-out optimised) |
| Best defence (PAD-inspired + DeepFill v2) | accuracy restored to **96.0%** at **0.70 s per pair on CPU** |
| Impersonation attacks after defence | **0** succeeded |

Confidence intervals use a cluster bootstrap that resamples whole source pairs, because every condition reuses the same pairs.

The main finding is that **what is inside the patch matters more than its size**. Optimised patches break verification, while plain occlusions of the same size barely do. Detection-plus-inpainting repairs about 95% of the failures the attack caused.

## Tech stack

Python, PyTorch, facenet-pytorch, OpenCV, scikit-image, scikit-learn, pandas, simple-lama-inpainting, DeepFill v2.

## Repository layout

```
src/fyp_ums/   pipeline code (config, data, facenet, patches, attack, detectors, reconstruct, tuning, metrics, pipeline, cli)
scripts/       environment setup, model download, run helpers
tests/         unit tests (no dataset or model weights needed)
patches/       the nine rendered simulated patches
docs/          RUNNING.md: full setup and stage-by-stage guide
```

The dataset, model weights and outputs are not included. See [docs/RUNNING.md](docs/RUNNING.md) for how to get them and run everything.

## Quick start (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
.venv\Scripts\python.exe scripts\check_environment.py
.venv\Scripts\python.exe -m fyp_ums.cli all
.venv\Scripts\python.exe -m unittest discover -s tests
```

Supervisor: Assoc. Prof. Ts. Dr. Chin Kim On.
