"""Fixtures comunes.

Los datos de prueba y el modelo NO están en el repositorio:
  TEST_DATA_URI   gs://<bucket>/test-data   (o carpeta local)  -> imagen(es) + expected_metrics.json
  SAM3_MODEL_URI  gs://<bucket>/models/sam3-q4                -> onnx/*.onnx* + tokenizer.json
Las pruebas corren en CPU (SAM3_DEVICE=cpu) para no depender de una GPU en el runner.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(os.getenv("TEST_CACHE_DIR", ROOT / ".test-cache"))

os.environ.setdefault("SAM3_DEVICE", "cpu")
os.environ.setdefault("SAM3_MODEL_DIR", str(CACHE / "models"))
os.environ.setdefault("SAM3_ENV", "test")


def _fetch_test_data() -> Path:
    uri = os.getenv("TEST_DATA_URI")
    if not uri:
        pytest.skip("TEST_DATA_URI no definido (gs://<bucket>/test-data o carpeta local)")
    if uri.startswith("gs://"):
        from app.sam3 import download_gcs_prefix

        dest = CACHE / "test-data"
        dest.mkdir(parents=True, exist_ok=True)
        download_gcs_prefix(uri, dest)
        return dest
    return Path(uri)


@pytest.fixture(scope="session")
def test_data() -> Path:
    return _fetch_test_data()


@pytest.fixture(scope="session")
def expected(test_data) -> dict:
    f = test_data / "expected_metrics.json"
    assert f.is_file(), f"No está {f} (súbelo al bucket junto a las imágenes)"
    return json.loads(f.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def sample(test_data, expected):
    """(image_id, imagen PIL, bytes) de la imagen de referencia. El id es el mismo que daría la API."""
    path = test_data / expected["image"]
    data = path.read_bytes()
    img = Image.open(path).convert("RGB")
    img.thumbnail((2048, 2048))
    return hashlib.sha1(data).hexdigest()[:16], img, data


@pytest.fixture(scope="session")
def model():
    from app.sam3 import from_env

    return from_env()  # baja el modelo desde SAM3_MODEL_URI (bucket) si no está en caché


@pytest.fixture
def tmp_store(tmp_path, monkeypatch):
    """Historial y predicciones en una carpeta temporal."""
    from app import history, predictions

    monkeypatch.setenv("SAM3_HISTORY_URI", str(tmp_path / "history"))
    monkeypatch.setenv("PREDICTIONS_URI", str(tmp_path / "predictions"))
    history.reset()
    predictions.reset()
    yield tmp_path
    history.reset()
    predictions.reset()
    shutil.rmtree(tmp_path, ignore_errors=True)
