from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Literal

import numpy as np
import torch

from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi.staticfiles import StaticFiles
from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException,
    Request
)

from fastapi.responses import Response

from src.inference.translator import CycleGANTranslator


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "grumpifycat_256.pth"
)

MAX_UPLOAD_SIZE = 10 * 1024 * 1024

MAX_IMAGE_PIXELS = 20_000_000


@asynccontextmanager
async def lifespan(app):

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    app.state.translator = CycleGANTranslator(
        checkpoint_path=MODEL_PATH,
        device=device,
        exported=True
    )

    app.state.device = device
    app.state.inference_lock = Lock()

    print("Model loaded on:", device)

    yield

    del app.state.translator


app = FastAPI(
    title="Grumpify Cat API",
    lifespan=lifespan
)


@app.get("/health")
def health(request: Request):

    return {
        "status": "ready",
        "device": request.app.state.device
    }


@app.post("/translate")
def translate(
    request: Request,
    image: UploadFile = File(...),
    direction: Literal["A2B", "B2A"] = Form("A2B")
):

    contents = image.file.read(
        MAX_UPLOAD_SIZE + 1
    )

    if len(contents) > MAX_UPLOAD_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Image must be smaller than 10 MiB."
        )

    try:

        with Image.open(BytesIO(contents)) as uploaded:

            if (
                uploaded.width * uploaded.height
                > MAX_IMAGE_PIXELS
            ):
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions are too large."
                )

            original = ImageOps.exif_transpose(
                uploaded
            ).convert("RGB")

    except (UnidentifiedImageError, OSError):

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    except Image.DecompressionBombError:

        raise HTTPException(
            status_code=413,
            detail="Image dimensions are too large."
        )

    translator = request.app.state.translator

    with request.app.state.inference_lock:

        output_image = translator.translate_image(
            original,
            direction
        )

    buffer = BytesIO()

    output_image.save(
        buffer,
        format="PNG"
    )

    return Response(
        content=buffer.getvalue(),
        media_type="image/png"
    )

app.mount(
    "/",
    StaticFiles(
        directory=PROJECT_ROOT / "frontend",
        html=True
    ),
    name="frontend"
)