"""Download the pre-trained checkpoints into models/hub/checkpoints.

    python scripts/download_models.py

The project sets TORCH_HOME to the models/ folder (see config.py), so both
FaceNet and LaMa look for their weights there. Running this script is optional:
each model downloads itself on first use. It exists so the downloads can be done
once, up front, and verified, rather than failing in the middle of a run.

Downloads are resumable. Re-running skips files that are already complete.

    --check   report what is present without downloading anything

DeepFill v2 is not covered: its checkpoint is distributed through a file-sharing
link rather than a direct URL. See the README.
"""
from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

# torch.hub (used by LaMa) caches in $TORCH_HOME/hub/checkpoints, while
# facenet-pytorch caches in $TORCH_HOME/checkpoints. The two differ, so each
# model records its own folder.
HUB_CHECKPOINTS = MODELS_DIR / "hub" / "checkpoints"
TORCH_CHECKPOINTS = MODELS_DIR / "checkpoints"

MODELS = [
    {
        "name": "LaMa (big-lama.pt)",
        "filename": "big-lama.pt",
        "url": "https://github.com/enesmsahin/simple-lama-inpainting/releases/"
               "download/v0.1.0/big-lama.pt",
        "size": 205803670,
        "folder": HUB_CHECKPOINTS,
        "used_by": "C2 and C4 reconstruction",
    },
    {
        "name": "FaceNet InceptionResnetV1 (vggface2)",
        "filename": "20180402-114759-vggface2.pt",
        "url": "https://github.com/timesler/facenet-pytorch/releases/"
               "download/v2.2.9/20180402-114759-vggface2.pt",
        "size": 111898327,
        "folder": TORCH_CHECKPOINTS,
        "used_by": "every verification decision",
    },
]


def human(size):
    return f"{size / 1024 / 1024:.0f} MB"


def status(model):
    path = model["folder"] / model["filename"]
    if not path.is_file():
        return "missing", 0
    actual = path.stat().st_size
    if actual == model["size"]:
        return "complete", actual
    if actual < model["size"]:
        return "partial", actual
    return "unexpected size", actual


def download(model):
    model["folder"].mkdir(parents=True, exist_ok=True)
    path = model["folder"] / model["filename"]
    temporary = path.with_suffix(path.suffix + ".part")
    existing = temporary.stat().st_size if temporary.is_file() else 0

    request = urllib.request.Request(model["url"])
    if existing:
        request.add_header("Range", f"bytes={existing}-")
        print(f"  resuming from {human(existing)}")

    try:
        with urllib.request.urlopen(request) as response:
            total = model["size"]
            mode = "ab" if existing and response.status == 206 else "wb"
            if mode == "wb":
                existing = 0
            done = existing
            with temporary.open(mode) as handle:
                while True:
                    chunk = response.read(1024 * 256)
                    if not chunk:
                        break
                    handle.write(chunk)
                    done += len(chunk)
                    percent = min(100, done * 100 // total) if total else 0
                    sys.stdout.write(f"\r  {percent:3d}%  {human(done)}")
                    sys.stdout.flush()
        sys.stdout.write("\n")
    except urllib.error.URLError as exc:
        print(f"\n  download failed: {exc}", file=sys.stderr)
        return False

    actual = temporary.stat().st_size
    if actual != model["size"]:
        print(f"  size mismatch: got {actual}, expected {model['size']}. "
              "Re-run to resume.", file=sys.stderr)
        return False
    temporary.replace(path)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Report what is present and exit.")
    args = parser.parse_args()

    for folder in (HUB_CHECKPOINTS, TORCH_CHECKPOINTS):
        folder.mkdir(parents=True, exist_ok=True)
    print(f"Models folder: {MODELS_DIR}\n")

    failures = 0
    for model in MODELS:
        state, actual = status(model)
        label = (f"{model['name']} ({human(model['size'])}) "
                 f"-> {model['folder'].relative_to(PROJECT_ROOT)}")
        if state == "complete":
            print(f"[ OK ] {label}")
            continue
        if args.check:
            print(f"[MISS] {label} - {state}")
            failures += 1
            continue
        print(f"[ .. ] {label} - {state}, downloading")
        print(f"       used by: {model['used_by']}")
        if not download(model):
            failures += 1
        else:
            print(f"[ OK ] {label}")

    print()
    if failures:
        print(f"{failures} model(s) still missing. Re-run to resume, or download "
              "the URLs above in a browser and place each file in the folder "
              "printed beside it.")
        return 1

    print("All checkpoints present.")
    print("DeepFill v2 is separate: see the README if you need C1 and C3.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
