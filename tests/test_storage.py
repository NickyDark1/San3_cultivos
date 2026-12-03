"""Pruebas rápidas sin modelo: almacenamiento, historial y registro de predicciones."""
from __future__ import annotations

import io
import json

import pytest
from PIL import Image

from app import history, predictions, storage


def _png(color, size=(40, 30), mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_local_append_and_traversal(tmp_path):
    s = storage.LocalStorage(tmp_path)
    s.append_line("a/log.txt", "uno")
    s.append_line("a/log.txt", "dos\n")
    assert s.get("a/log.txt").decode() == "uno\ndos\n"
    with pytest.raises(KeyError):
        s.get("../fuera.txt")


def test_history_roundtrip(tmp_store):
    item = history.save("satelital", "prueba", None, "", {"t": 1}, {"parcelas": 3}, {"x": [1]},
                        _png((10, 120, 30)), _png((0, 0, 0, 0), mode="RGBA"))
    assert [i["id"] for i in history.list_items("satelital")] == [item["id"]]
    assert history.list_items("salud") == []
    assert history.get(item["id"])["results"] == {"x": [1]}
    data, media = history.read_file(item["id"], "thumb.jpg")
    assert media == "image/jpeg" and data[:2] == b"\xff\xd8"
    with pytest.raises(KeyError):
        history.read_file(item["id"], "meta.json")
    with pytest.raises(KeyError):
        history.get("../../etc")
    history.delete(item["id"])
    assert history.list_items() == []
    with pytest.raises(KeyError):
        history.delete(item["id"])


def test_prediction_record(tmp_store, monkeypatch):
    monkeypatch.setenv("SAM3_ENV", "dev")
    rec = predictions.make_record("/segment", "abc", {"threshold": 0.5}, {"n": 2}, 1.23456, "cpu")
    predictions.append(rec)
    predictions.append(rec)
    lines = (tmp_store / "predictions" / "predicciones_dev.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["seconds"] == 1.235
