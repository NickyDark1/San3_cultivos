from __future__ import annotations

import base64
import hashlib
import io
import logging
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from . import crops
from .crops import CropParams
from .sam3 import Sam3, from_env

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

MAX_SIDE = 1600  # las máscaras se devuelven a este tamaño máximo
MAX_UPLOAD = 20 * 1024 * 1024
STATIC = Path(__file__).resolve().parent.parent / "static"

state: dict = {"model": None, "sizes": {}, "images": OrderedDict()}


@asynccontextmanager
async def lifespan(_: FastAPI):
    t0 = time.perf_counter()
    state["model"] = from_env()
    log.info("Modelo listo en %.1fs", time.perf_counter() - t0)
    yield


app = FastAPI(title="SAM 3 ONNX", lifespan=lifespan)


def model() -> Sam3:
    if state["model"] is None:
        raise HTTPException(503, "El modelo todavía se está cargando")
    return state["model"]


@app.get("/health")
def health():
    m = state["model"]
    return {"ready": m is not None, "variant": m.variant if m else None, "device": m.device if m else None}


@app.post("/images")
def upload_image(file: UploadFile = File(...)):
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Imagen demasiado grande (máx 20 MB)")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(400, "No es una imagen válida")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    image_id = hashlib.sha1(data).hexdigest()[:16]
    secs = model().encode_image(image_id, img)
    state["sizes"][image_id] = img.size
    state["images"][image_id] = img  # se guarda para el análisis de color (VARI)
    state["images"].move_to_end(image_id)
    while len(state["images"]) > 5:
        state["images"].popitem(last=False)
    return {"image_id": image_id, "width": img.size[0], "height": img.size[1], "encode_seconds": round(secs, 2)}


class SegmentRequest(BaseModel):
    image_id: str
    prompts: list[str] = Field(min_length=1, max_length=10)
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    mask_threshold: float = Field(0.5, ge=0.0, le=1.0)


def _mask_png(mask) -> str:
    buf = io.BytesIO()
    alpha = Image.fromarray(mask.astype("uint8") * 255)  # modo "L"
    white = Image.new("L", alpha.size, 255)
    Image.merge("LA", (white, alpha)).save(buf, format="PNG", optimize=True)  # alfa = máscara
    return base64.b64encode(buf.getvalue()).decode()


@app.post("/segment")
def segment(req: SegmentRequest):
    m = model()
    if not m.has_image(req.image_id) or req.image_id not in state["sizes"]:
        raise HTTPException(404, "Imagen no encontrada en caché; súbela de nuevo")
    size = state["sizes"][req.image_id]
    t0 = time.perf_counter()
    results = []
    for prompt in req.prompts:
        prompt = prompt.strip()
        if not prompt:
            continue
        dets = m.segment(req.image_id, prompt, size, req.threshold, req.mask_threshold)
        results.append(
            {
                "prompt": prompt,
                "detections": [
                    {
                        "score": round(d.score, 4),
                        "box": [round(v, 1) for v in d.box],
                        "area": int(d.mask.sum()),
                        "mask_png": _mask_png(d.mask),
                    }
                    for d in dets
                ],
            }
        )
    return {"results": results, "seconds": round(time.perf_counter() - t0, 2)}


class CropRequest(BaseModel):
    image_id: str
    vegetation_prompts: list[str] | None = Field(None, max_length=10)
    soil_prompts: list[str] | None = Field(None, max_length=10)
    threshold: float = Field(0.35, ge=0.05, le=0.95)
    hue_healthy: float = Field(60.0, ge=40.0, le=120.0)  # tono mínimo (°) para "verde"
    soil_similarity: float = Field(4.0, ge=0.0, le=30.0)  # tolerancia para "tierra entre plantas"


@app.post("/analyze/crops")
def analyze_crops(req: CropRequest):
    m = model()
    if not m.has_image(req.image_id) or req.image_id not in state["images"]:
        raise HTTPException(404, "Imagen no encontrada en caché; súbela de nuevo")
    params = CropParams(
        threshold=req.threshold, hue_healthy=req.hue_healthy, soil_similarity=req.soil_similarity
    )
    if req.vegetation_prompts:
        params.vegetation_prompts = [p for p in req.vegetation_prompts if p.strip()]
    if req.soil_prompts:
        params.soil_prompts = [p for p in req.soil_prompts if p.strip()]
    t0 = time.perf_counter()
    res = crops.analyze(m, req.image_id, state["images"][req.image_id], params)
    buf = io.BytesIO()
    res.pop("overlay").save(buf, format="PNG", optimize=True)
    res["overlay_png"] = base64.b64encode(buf.getvalue()).decode()
    res["prompts"] = {"vegetacion": params.vegetation_prompts, "suelo": params.soil_prompts}
    res["seconds"] = round(time.perf_counter() - t0, 2)
    return res


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
