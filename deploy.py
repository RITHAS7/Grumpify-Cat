"""Grumpify Cat: python deploy.py (local check), then modal deploy deploy.py."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS = "artifacts/grumpifycat_256.pth"
FILES = (
    "app/__init__.py", "app/main.py",
    "src/inference/__init__.py", "src/inference/translator.py",
    "src/models/generator.py", "src/models/blocks.py", "src/data/transforms.py",
    "frontend/index.html", "frontend/style.css", "frontend/script.js",
    "frontend/favicon.png", "frontend/favicon.svg", "frontend/touch-icon.png",
    "frontend/fonts/DM-Sans-LICENSE.txt", "frontend/fonts/Fraunces-LICENSE.txt",
    "frontend/fonts/dm-sans-latin-wght-normal.woff2",
    "frontend/fonts/fraunces-latin-800-normal.woff2",
    "frontend/fonts/fraunces-latin-800-italic.woff2",
    "frontend/examples/A2B-original.png", "frontend/examples/A2B-translated.png",
    "frontend/examples/B2A-original.png", "frontend/examples/B2A-translated.png",
    WEIGHTS,
)


def verify_export(root):
    import torch
    export = torch.load(root / WEIGHTS, map_location="cpu", weights_only=True)
    config = export["config"]
    details = (export.get("epoch"), config["model"]["num_residual_blocks"],
               config["data"]["image_size"])
    if details != (200, 9, 256):
        raise ValueError(f"Expected (epoch, blocks, pixels) = (200, 9, 256), found {details}")
    keys = list(export["model"])
    if (not all(any(k.startswith(p) for k in keys) for p in ("G_AB.", "G_BA."))
            or not all(k.startswith(("G_AB.", "G_BA.")) for k in keys)):
        raise ValueError("Use the export containing both generators only.")
    print("Verified generator metadata: 9 blocks, epoch 200, 256 px.")


def local_check():
    import sys
    sys.path.insert(0, str(ROOT))
    for name in FILES:
        path = ROOT / name
        if not path.is_file() or not path.resolve().is_relative_to(ROOT):
            raise SystemExit(f"Missing or external file: {name}")
    verify_export(ROOT)
    from src.inference.translator import CycleGANTranslator
    from PIL import Image
    model = CycleGANTranslator(ROOT / WEIGHTS, device="cpu", exported=True)
    for direction in ("A2B", "B2A"):
        with Image.open(ROOT / f"frontend/examples/{direction}-original.png") as image:
            output = model.translate_image(image.convert("RGB"), direction)
        if output.size != (256, 256) or all(lo == hi for lo, hi in output.convert("RGB").getextrema()):
            raise ValueError(f"Invalid or constant output for {direction}")
        print(direction, "CPU inference OK")
    print("Local check passed. No upload or deployment performed.")


if __name__ == "__main__":
    local_check()
    raise SystemExit(0)

import modal

app = modal.App("grumpify-cat")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .env({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    .pip_install("torch==2.9.1", "torchvision==0.24.1",
                 index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy", "Pillow", "fastapi", "python-multipart")
)
for filename in FILES:
    image = image.add_local_file(str(ROOT / filename), remote_path="/root/cat/" + filename)


@app.function(image=image, cpu=1.0, memory=2048, min_containers=0,
              max_containers=1, scaledown_window=30, timeout=120)
@modal.asgi_app()
def web():
    import sys
    root = Path("/root/cat")
    sys.path.insert(0, str(root))
    verify_export(root)
    from app.main import app as api
    return api
