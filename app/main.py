from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from . import crops, history, predictions, satellite
from .crops import CropParams
from .sam3 import Sam3, from_env
from .satellite import SatParams

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

MAX_SIDE = 2048  # las imágenes se procesan a este tamaño máximo
MAX_UPLOAD = 25 * 1024 * 1024
MAX_IMAGES = 6  # imágenes en memoria (para color, mosaico y recodificar)
STATIC = Path(__file__).resolve().parent.parent / "static"

# images[id] = (imagen procesada, escala original/procesada)
state: dict = {"model": None, "images": OrderedDict()}


def get_image(image_id: str) -> Image.Image | None:
    entry = state["images"].get(image_id)
    return entry[0] if entry else None


@asynccontextmanager
async def lifespan(_: FastAPI):
    t0 = time.perf_counter()
    m = from_env()
    m.image_provider = get_image
    state["model"] = m
    log.info("Modelo listo en %.1fs · entorno=%s · historial en %s (persistente=%s) · predicciones en %s",
             time.perf_counter() - t0, predictions.env(), history.root(), history.is_persistent(), predictions.target())
    yield


app = FastAPI(title="SAM 3 · Cultivos", lifespan=lifespan)


def model() -> Sam3:
    if state["model"] is None:
        raise HTTPException(503, "El modelo todavía se está cargando")
    return state["model"]


def image_or_404(image_id: str) -> tuple[Image.Image, float]:
    entry = state["images"].get(image_id)
    if entry is None:
        raise HTTPException(404, "Imagen no encontrada en esta instancia; súbela de nuevo")
    state["images"].move_to_end(image_id)
    return entry


def png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


@app.get("/health")
def health():
    m = state["model"]
    return {
        "ready": m is not None,
        "variant": m.variant if m else None,
        "device": m.device if m else None,
        "history_persistent": history.is_persistent(),
        "env": predictions.env(),
        "predictions": predictions.target(),
    }


def log_prediction(bg: BackgroundTasks, endpoint: str, image_id: str, params: dict, result: dict, seconds: float):
    """Añade una línea a predicciones_<env>.txt después de responder (no retrasa la respuesta)."""
    m = state["model"]
    bg.add_task(predictions.append,
                predictions.make_record(endpoint, image_id, params, result, seconds, m.device if m else None))


@app.post("/images")
def upload_image(file: UploadFile = File(...), encode: bool = True):
    """Sube una imagen. encode=false solo la guarda (el análisis satelital codifica por teselas)."""
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Imagen demasiado grande (máx 25 MB)")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(400, "No es una imagen válida")
    orig_w = img.size[0]
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    image_id = hashlib.sha1(data).hexdigest()[:16]
    state["images"][image_id] = (img, orig_w / img.size[0])
    state["images"].move_to_end(image_id)
    while len(state["images"]) > MAX_IMAGES:
        state["images"].popitem(last=False)
    secs = model().encode_image(image_id, img) if encode else 0.0
    return {"image_id": image_id, "width": img.size[0], "height": img.size[1],
            "original_width": orig_w, "encode_seconds": round(secs, 2)}


# ---------------- Detección (cajas + máscaras) ----------------
class SegmentRequest(BaseModel):
    image_id: str
    prompts: list[str] = Field(min_length=1, max_length=10)
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    mask_threshold: float = Field(0.5, ge=0.0, le=1.0)


def _mask_png(mask) -> str:
    alpha = Image.fromarray(mask.astype("uint8") * 255)  # modo "L"
    white = Image.new("L", alpha.size, 255)
    return png_b64(Image.merge("LA", (white, alpha)))  # alfa = máscara


@app.post("/segment")
def segment(req: SegmentRequest, bg: BackgroundTasks):
    m = model()
    img, _ = image_or_404(req.image_id)
    t0 = time.perf_counter()
    results = []
    for prompt in req.prompts:
        prompt = prompt.strip()
        if not prompt:
            continue
        dets = m.segment(req.image_id, prompt, img.size, req.threshold, req.mask_threshold, max_detections=100)
        results.append({
            "prompt": prompt,
            "detections": [
                {"score": round(d.score, 4), "box": [round(v, 1) for v in d.box],
                 "area": int(d.mask.sum()), "mask_png": _mask_png(d.mask)}
                for d in dets
            ],
        })
    secs = time.perf_counter() - t0
    log_prediction(bg, "/segment", req.image_id, req.model_dump(exclude={"image_id"}),
                   {"detecciones": {r["prompt"]: len(r["detections"]) for r in results},
                    "max_score": {r["prompt"]: max((d["score"] for d in r["detections"]), default=0) for r in results}},
                   secs)
    return {"results": results, "seconds": round(secs, 2)}


# ---------------- Salud del cultivo (foto de campo) ----------------
class CropRequest(BaseModel):
    image_id: str
    vegetation_prompts: list[str] | None = Field(None, max_length=10)
    soil_prompts: list[str] | None = Field(None, max_length=10)
    threshold: float = Field(0.35, ge=0.05, le=0.95)
    hue_healthy: float = Field(60.0, ge=40.0, le=120.0)  # tono mínimo (°) para "verde"
    soil_similarity: float = Field(4.0, ge=0.0, le=30.0)  # tolerancia para "tierra entre plantas"


@app.post("/analyze/crops")
def analyze_crops(req: CropRequest, bg: BackgroundTasks):
    m = model()
    img, _ = image_or_404(req.image_id)
    params = CropParams(threshold=req.threshold, hue_healthy=req.hue_healthy, soil_similarity=req.soil_similarity)
    if req.vegetation_prompts:
        params.vegetation_prompts = [p for p in req.vegetation_prompts if p.strip()]
    if req.soil_prompts:
        params.soil_prompts = [p for p in req.soil_prompts if p.strip()]
    t0 = time.perf_counter()
    res = crops.analyze(m, req.image_id, img, params)
    res["overlay_png"] = png_b64(res.pop("overlay"))
    res["prompts"] = {"vegetacion": params.vegetation_prompts, "suelo": params.soil_prompts}
    secs = time.perf_counter() - t0
    res["seconds"] = round(secs, 2)
    log_prediction(bg, "/analyze/crops", req.image_id, req.model_dump(exclude={"image_id"}),
                   {"veredicto": res.get("verdict"), "cobertura": res.get("coverage")}, secs)
    return res


# ---------------- Satelital (parcelas) ----------------
class SatRequest(BaseModel):
    image_id: str
    prompts: list[str] | None = Field(None, max_length=8)
    tiles: int = Field(2, ge=1, le=4)
    threshold: float = Field(0.1, ge=0.02, le=0.95)
    min_area_pct: float = Field(0.02, ge=0.0, le=10.0)
    max_area_pct: float = Field(20.0, ge=1.0, le=100.0)
    hue_green: float = Field(65.0, ge=40.0, le=120.0)
    vigor_min: float = Field(0.6, ge=0.0, le=1.0)
    bare_max: float = Field(0.25, ge=0.0, le=1.0)
    meters_per_pixel: float | None = Field(None, gt=0, le=1000)


@app.post("/analyze/satellite")
def analyze_satellite(req: SatRequest, bg: BackgroundTasks):
    m = model()
    img, scale = image_or_404(req.image_id)
    p = SatParams(
        tiles=req.tiles, threshold=req.threshold, min_area_pct=req.min_area_pct, max_area_pct=req.max_area_pct,
        hue_green=req.hue_green, vigor_min=req.vigor_min, bare_max=min(req.bare_max, req.vigor_min),
        meters_per_pixel=req.meters_per_pixel,
    )
    if req.prompts:
        p.prompts = [x.strip() for x in req.prompts if x.strip()] or p.prompts
    t0 = time.perf_counter()
    res = satellite.analyze(m, req.image_id, img, p, scale=scale)
    res["overlay_png"] = png_b64(res.pop("overlay"))
    res["labels_png"] = png_b64(res.pop("labels"))
    secs = time.perf_counter() - t0
    res["seconds"] = round(secs, 2)
    log_prediction(bg, "/analyze/satellite", req.image_id, req.model_dump(exclude={"image_id"}),
                   {"resumen": res.get("summary")}, secs)
    return res


# ---------------- Historial ----------------
@app.get("/history")
def history_list(kind: str | None = None):
    return {"items": history.list_items(kind), "persistent": history.is_persistent()}


@app.post("/history")
def history_save(
    kind: str = Form(...),
    name: str = Form(""),
    captured_at: str = Form(""),
    note: str = Form(""),
    params: str = Form("{}"),
    summary: str = Form("{}"),
    results: str = Form("{}"),
    original: UploadFile = File(...),
    overlay: UploadFile = File(...),
):
    try:
        item = history.save(
            kind, name, captured_at or None, note, json.loads(params), json.loads(summary), json.loads(results),
            original.file.read(MAX_UPLOAD + 1), overlay.file.read(MAX_UPLOAD + 1),
        )
    except (ValueError, json.JSONDecodeError) as e:
        raise HTTPException(400, str(e))
    except OSError:
        raise HTTPException(400, "Imagen u overlay inválidos")
    return item


@app.get("/history/{item_id}")
def history_get(item_id: str):
    try:
        return history.get(item_id)
    except (KeyError, FileNotFoundError):
        raise HTTPException(404, "No existe en el historial")


@app.get("/history/{item_id}/{name}")
def history_file(item_id: str, name: str):
    try:
        data, media = history.read_file(item_id, name)
        return Response(data, media_type=media, headers={"Cache-Control": "max-age=86400"})
    except (KeyError, FileNotFoundError):
        raise HTTPException(404, "Archivo no encontrado")


@app.delete("/history/{item_id}")
def history_delete(item_id: str):
    try:
        history.delete(item_id)
    except (KeyError, FileNotFoundError):
        raise HTTPException(404, "No existe en el historial")
    return {"deleted": item_id}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
