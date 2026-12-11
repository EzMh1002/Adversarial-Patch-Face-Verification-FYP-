"""Check that everything the pipeline needs is present and working.

    python scripts/check_environment.py

Reports the state of the interpreter, the packages, the dataset, the patch
files and both reconstruction backends, then prints the next command to run.
Exits non-zero if anything required is missing.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

OK, WARN, BAD = "  OK  ", " WARN ", " FAIL "
problems: list[str] = []
warnings: list[str] = []


def report(status, label, detail=""):
    print(f"[{status}] {label}{(' - ' + detail) if detail else ''}")


def check_python():
    version = sys.version_info
    detail = f"{version.major}.{version.minor}.{version.micro}"
    if version[:2] == (3, 11):
        report(OK, "Python version", detail + " - matches Table 4.3")
    elif (3, 10) <= version[:2] < (3, 12):
        report(OK, "Python version", detail)
    elif version[:2] >= (3, 12):
        # facenet-pytorch 2.6.0 declares numpy<2, Pillow<10.3 and torch<2.3,
        # none of which have wheels here, but its own code uses only APIs that
        # still exist. It is installed with --no-deps, and what matters is
        # whether it imports, which check_packages tests directly.
        report(OK, "Python version", detail + " - newer than Table 4.3, update the table")
    else:
        report(BAD, "Python version", detail + " - 3.10 or newer is required")
        problems.append("Install Python 3.11: https://www.python.org/downloads/")


def check_packages():
    required = {
        "torch": "torch", "torchvision": "torchvision",
        "facenet_pytorch": "facenet-pytorch", "numpy": "numpy",
        "PIL": "Pillow", "cv2": "opencv-python", "skimage": "scikit-image",
        "sklearn": "scikit-learn", "pandas": "pandas",
    }
    missing = []
    for module, package in required.items():
        try:
            imported = __import__(module)
            version = getattr(imported, "__version__", "?")
            report(OK, f"package {package}", str(version))
        except ImportError:
            report(BAD, f"package {package}", "not installed")
            missing.append(package)
    if missing:
        problems.append("pip install " + " ".join(missing))


def check_dataset():
    from fyp_ums import config
    root = config.DATA_RAW_LFW
    if not root.is_dir():
        report(BAD, "dataset", f"{root} does not exist")
        problems.append("Set the dataset path in data/lfw_root.txt, or put the "
                        "images in data/raw/lfw/<identity>/<image>.jpg")
        return
    identities = [p for p in root.iterdir() if p.is_dir()]
    usable = [p for p in identities
              if len([f for f in p.iterdir()
                      if f.suffix.lower() in config.IMAGE_EXTENSIONS]) >= 2]
    if not usable:
        report(BAD, "dataset", f"{len(identities)} folders but none with 2+ images")
        problems.append("Set the dataset path in data/lfw_root.txt, or put the "
                        "images in data/raw/lfw/<identity>/<image>.jpg")
    else:
        report(OK, "dataset", f"{len(identities)} identities, "
                              f"{len(usable)} usable for pairs")


def check_facenet_weights():
    try:
        from facenet_pytorch import InceptionResnetV1
        InceptionResnetV1(pretrained="vggface2").eval()
        report(OK, "FaceNet weights", "vggface2 loaded")
    except Exception as exc:
        report(BAD, "FaceNet weights", str(exc)[:120])
        problems.append("Check internet access: the vggface2 checkpoint (107 MB) "
                        "downloads on first use")


def check_patches():
    from fyp_ums import config
    expected = [config.PATCH_DIR / f"{t}_{s}.png"
                for t in config.PATCH_TYPES for s in config.PATCH_SIZES]
    present = [p for p in expected if p.exists()]
    if len(present) == len(expected):
        report(OK, "patch files", f"{len(present)}/{len(expected)}")
    else:
        report(WARN, "patch files", f"{len(present)}/{len(expected)} - "
                                    "run the make-patches stage")
        warnings.append("python -m fyp_ums.cli make-patches")


def check_checkpoints():
    from fyp_ums import config
    expected = [
        ("big-lama.pt", 205803670, config.MODELS_DIR / "hub" / "checkpoints"),
        ("20180402-114759-vggface2.pt", 111898327,
         config.MODELS_DIR / "checkpoints"),
    ]
    for filename, size, folder in expected:
        path = folder / filename
        if not path.is_file():
            report(WARN, f"checkpoint {filename}", "missing, downloads on first use")
            warnings.append("python scripts/download_models.py")
        elif path.stat().st_size != size:
            report(WARN, f"checkpoint {filename}", "incomplete")
            warnings.append("python scripts/download_models.py")
        else:
            report(OK, f"checkpoint {filename}", f"{size // 1024 // 1024} MB")


def check_backend(name, label):
    from fyp_ums import reconstruct
    how = reconstruct.describe(name)
    if reconstruct.available(name):
        report(OK, f"{label} backend", how)
        return
    if name == "lama":
        report(BAD, f"{label} backend", "not available")
        problems.append("pip install \"fire>=0.6\" && pip install --no-deps "
                        "simple-lama-inpainting==0.1.2")
    else:
        report(WARN, f"{label} backend",
               "repository or checkpoint missing - C1 and C3 cannot run")
        warnings.append(
            "DeepFill v2 checkpoint: download states_tf_celebahq.pth from "
            "https://drive.google.com/u/0/uc?id="
            "1fTQVSKWwWcKYnmeemxKWImhVtFQpESmm&export=download into "
            "external/deepfillv2-pytorch/pretrained/ . C1 and C3 are skipped "
            "without it; C2 and C4 still run.")


def main():
    print("Environment check\n" + "-" * 60)
    check_python()
    check_packages()
    if not problems:
        check_dataset()
        check_facenet_weights()
        check_checkpoints()
        check_patches()
        for name, label in (("lama", "LaMa"), ("deepfill", "DeepFill v2")):
            try:
                check_backend(name, label)
            except Exception as exc:
                report(WARN, f"{label} backend", str(exc)[:120])

    print("-" * 60)
    if problems:
        print("\nRequired before the pipeline can run:")
        for item in dict.fromkeys(problems):
            print(f"  - {item}")
    if warnings:
        print("\nOptional or stage-specific:")
        for item in dict.fromkeys(warnings):
            print(f"  - {item}")
    if not problems:
        print("\nReady. Run the pipeline with:")
        print("  python -m fyp_ums.cli all")
        print("\nOr one stage at a time:")
        print("  python -m fyp_ums.cli make-pairs")
        print("  python -m fyp_ums.cli baseline")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
