"""Registro de predicciones: una línea JSON por llamada a los endpoints de inferencia.

PREDICTIONS_URI define dónde:
  gs://bucket/predictions   -> gs://bucket/predictions/predicciones_<SAM3_ENV>.txt
  /data/predictions         -> carpeta local (por defecto <SAM3_DATA_DIR>/predictions)
SAM3_ENV = dev | prod | local (por defecto local).
"""
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone

from . import storage

log = logging.getLogger("predicciones")
_lock = threading.Lock()  # dentro de una instancia, una escritura a la vez
_store = None


def env() -> str:
    return os.getenv("SAM3_ENV", "local")


def filename() -> str:
    return f"predicciones_{env()}.txt"


def store():
    global _store
    if _store is None:
        uri = os.getenv("PREDICTIONS_URI") or os.path.join(os.getenv("SAM3_DATA_DIR", "/data"), "predictions")
        _store = storage.from_uri(uri)
    return _store


def reset() -> None:
    global _store
    _store = None


def target() -> str:
    return f"{store().describe().rstrip('/')}/{filename()}"


def make_record(endpoint: str, image_id: str, params: dict, result: dict, seconds: float, device: str | None) -> dict:
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "env": env(),
        "revision": os.getenv("K_REVISION"),  # la pone Cloud Run
        "endpoint": endpoint,
        "image_id": image_id,
        "device": device,
        "seconds": round(seconds, 3),
        "params": params,
        "result": result,
    }


def append(record: dict) -> None:
    """Escribe la línea. Pensado para BackgroundTasks: nunca lanza excepción."""
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    try:
        with _lock:
            store().append_line(filename(), line)
    except Exception:
        log.exception("No se pudo registrar la predicción en %s", target())
