"""Historial de análisis.

<raíz>/<id>/
    original.jpg   imagen original (máx 2048 px)
    overlay.png    capa del análisis (RGBA, mismo tamaño que la original)
    thumb.jpg      miniatura original+análisis para la lista
    meta.json      tipo, nombre, fechas, nota, parámetros, resumen y resultados

La raíz se elige con SAM3_HISTORY_URI:
  gs://bucket/history/dev   -> Cloud Storage (persistente; recomendado en Cloud Run)
  (sin definir)             -> carpeta <SAM3_DATA_DIR>/history (volumen Docker en local)
"""
from __future__ import annotations

import io
import json
import os
import re
import uuid
from datetime import datetime, timezone

from PIL import Image, ImageOps

from . import storage

KINDS = {"salud", "deteccion", "satelital"}
FILES = {"original.jpg": "image/jpeg", "overlay.png": "image/png", "thumb.jpg": "image/jpeg"}
_ID = re.compile(r"^[0-9a-f]{12}$")
MAX_SIDE = 2048
_store = None


def store():
    global _store
    if _store is None:
        uri = os.getenv("SAM3_HISTORY_URI") or os.path.join(os.getenv("SAM3_DATA_DIR", "/data"), "history")
        _store = storage.from_uri(uri)
    return _store


def reset() -> None:
    """Vuelve a leer la configuración (tests)."""
    global _store
    _store = None


def root() -> str:
    return store().describe()


def is_persistent() -> bool:
    return store().is_persistent()


def _check(item_id: str) -> str:
    if not _ID.match(item_id):
        raise KeyError(item_id)
    return item_id


def _img_bytes(img: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return buf.getvalue()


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
    thumb = Image.alpha_composite(orig.convert("RGBA"), ov).convert("RGB")
    thumb.thumbnail((480, 480))

    item_id = uuid.uuid4().hex[:12]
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
    s = store()
    s.put(f"{item_id}/original.jpg", _img_bytes(orig, "JPEG", quality=92), FILES["original.jpg"])
    s.put(f"{item_id}/overlay.png", _img_bytes(ov, "PNG", optimize=True), FILES["overlay.png"])
    s.put(f"{item_id}/thumb.jpg", _img_bytes(thumb, "JPEG", quality=85), FILES["thumb.jpg"])
    # meta.json al final: un elemento sin meta.json no aparece en la lista (guardado incompleto)
    s.put(f"{item_id}/meta.json", json.dumps(meta, ensure_ascii=False).encode("utf-8"), "application/json")
    return _public(meta)


def _public(meta: dict) -> dict:
    """Versión para la lista (sin los resultados detallados)."""
    return {k: v for k, v in meta.items() if k != "results"}


def list_items(kind: str | None = None) -> list[dict]:
    s = store()
    items = []
    for key in s.list():
        parts = key.split("/")
        if len(parts) != 2 or parts[1] != "meta.json" or not _ID.match(parts[0]):
            continue
        try:
            meta = json.loads(s.get(key))
        except Exception:
            continue
        if kind and meta.get("kind") != kind:
            continue
        items.append(_public(meta))
    # orden: fecha de captura (si hay) y luego creación, más recientes primero
    items.sort(key=lambda m: (m.get("captured_at") or "", m.get("created_at") or ""), reverse=True)
    return items


def get(item_id: str) -> dict:
    return json.loads(store().get(f"{_check(item_id)}/meta.json"))


def read_file(item_id: str, name: str) -> tuple[bytes, str]:
    if name not in FILES:
        raise KeyError(name)
    return store().get(f"{_check(item_id)}/{name}"), FILES[name]


def delete(item_id: str) -> None:
    if store().delete_prefix(_check(item_id)) == 0:
        raise KeyError(item_id)
