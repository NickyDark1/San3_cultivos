"""Historial de análisis en disco.

<SAM3_DATA_DIR>/history/<id>/
    original.jpg   imagen original (máx 2048 px)
    overlay.png    capa del análisis (RGBA, mismo tamaño que la original)
    thumb.jpg      miniatura original+análisis para la lista
    meta.json      tipo, nombre, fechas, nota, parámetros, resumen y resultados

En local SAM3_DATA_DIR es un volumen de Docker. En Cloud Run conviene montar un bucket de
Cloud Storage en esa ruta; si no, el historial se pierde cuando la instancia se recicla.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps

KINDS = {"salud", "deteccion", "satelital"}
_ID = re.compile(r"^[0-9a-f]{12}$")
MAX_SIDE = 2048


def root() -> Path:
    d = Path(os.getenv("SAM3_DATA_DIR", "/data")) / "history"
    d.mkdir(parents=True, exist_ok=True)
    return d


def is_persistent() -> bool:
    """True si el directorio de datos es un punto de montaje (volumen Docker o bucket)."""
    base = Path(os.getenv("SAM3_DATA_DIR", "/data"))
    return os.getenv("SAM3_HISTORY_PERSISTENT") == "1" or (base.exists() and os.path.ismount(base))


def _dir(item_id: str) -> Path:
    if not _ID.match(item_id):
        raise KeyError(item_id)
    d = root() / item_id
    if not d.is_dir():
        raise KeyError(item_id)
    return d


def save(
    kind: str, name: str, captured_at: str | None, note: str, params: dict, summary: dict, results: dict,
    original: bytes, overlay: bytes,
) -> dict:
    if kind not in KINDS:
        raise ValueError(f"tipo inválido: {kind}")
    orig = ImageOps.exif_transpose(Image.open(io.BytesIO(original))).convert("RGB")
    orig.thumbnail((MAX_SIDE, MAX_SIDE))
    ov = Image.open(io.BytesIO(overlay)).convert("RGBA")
    if ov.size != orig.size:
        ov = ov.resize(orig.size, Image.NEAREST)

    item_id = uuid.uuid4().hex[:12]
    d = root() / item_id
    d.mkdir(parents=True)
    orig.save(d / "original.jpg", quality=92)
    ov.save(d / "overlay.png", optimize=True)
    thumb = Image.alpha_composite(orig.convert("RGBA"), ov).convert("RGB")
    thumb.thumbnail((480, 480))
    thumb.save(d / "thumb.jpg", quality=85)

    meta = {
        "id": item_id,
        "kind": kind,
        "name": (name or "Sin nombre")[:120],
        "captured_at": captured_at or None,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": (note or "")[:2000],
        "width": orig.size[0],
        "height": orig.size[1],
        "params": params,
        "summary": summary,
        "results": results,
    }
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return _public(meta)


def _public(meta: dict) -> dict:
    """Versión para la lista (sin los resultados detallados)."""
    return {k: v for k, v in meta.items() if k != "results"}


def list_items(kind: str | None = None) -> list[dict]:
    items = []
    for d in root().iterdir():
        f = d / "meta.json"
        if not f.is_file():
            continue
        try:
            meta = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if kind and meta.get("kind") != kind:
            continue
        items.append(_public(meta))
    # orden: fecha de captura (si hay) y luego creación, más recientes primero
    items.sort(key=lambda m: (m.get("captured_at") or "", m.get("created_at") or ""), reverse=True)
    return items


def get(item_id: str) -> dict:
    return json.loads((_dir(item_id) / "meta.json").read_text(encoding="utf-8"))


def file_path(item_id: str, name: str) -> Path:
    if name not in {"original.jpg", "overlay.png", "thumb.jpg"}:
        raise KeyError(name)
    return _dir(item_id) / name


def delete(item_id: str) -> None:
    shutil.rmtree(_dir(item_id))
