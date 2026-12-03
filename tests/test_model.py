"""Pruebas del modelo SAM 3 (requieren modelo + datos de prueba del bucket)."""
from __future__ import annotations

import time

import numpy as np

from app import satellite
from app.sam3 import IMAGE_SIZE
from app.satellite import SatParams


def test_model_responds(model, sample, expected):
    """El modelo responde a una entrada definida con salidas del formato esperado."""
    image_id, img, _ = sample
    cfg = expected["segment"]

    x = model.preprocess(img)
    assert x.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE) and x.dtype == np.float32
    assert -1.01 <= float(x.min()) and float(x.max()) <= 1.01

    t0 = time.perf_counter()
    model.encode_image(image_id, img)
    dets = model.segment(image_id, cfg["prompt"], img.size, threshold=cfg["threshold"], max_detections=200)
    print(f"encode+segment: {time.perf_counter() - t0:.1f}s, {len(dets)} detecciones de '{cfg['prompt']}'")

    assert len(dets) >= cfg["min_detections"], f"solo {len(dets)} detecciones"
    w, h = img.size
    for d in dets:
        assert cfg["threshold"] <= d.score <= 1.0
        assert d.mask.shape == (h, w) and d.mask.dtype == bool
        x0, y0, x1, y1 = d.box
        assert 0 <= x0 <= x1 <= w and 0 <= y0 <= y1 <= h
    # ordenadas por confianza
    scores = [d.score for d in dets]
    assert scores == sorted(scores, reverse=True)


def test_metric_regression(model, sample, expected):
    """Las métricas del análisis satelital no cambian significativamente respecto a la línea base."""
    image_id, img, _ = sample
    base = expected["satellite"]
    tol = expected["tolerance"]
    p = SatParams(prompts=base["prompts"], tiles=base["tiles"], threshold=base["threshold"])
    res = satellite.analyze(model, image_id, img, p)
    got = res["summary"]
    print(f"parcelas={got['parcelas']} (base {base['parcelas']}), "
          f"cobertura={got['cobertura_pct']}% (base {base['cobertura_pct']}%)")

    rel = abs(got["parcelas"] - base["parcelas"]) / base["parcelas"]
    assert rel <= tol["parcelas_rel"], f"nº de parcelas cambió {rel:.0%} (> {tol['parcelas_rel']:.0%})"
    diff = abs(got["cobertura_pct"] - base["cobertura_pct"])
    assert diff <= tol["cobertura_abs"], f"cobertura cambió {diff:.1f} puntos (> {tol['cobertura_abs']})"


def test_api_logs_prediction(model, sample, tmp_store):
    """Cada llamada a un endpoint de inferencia añade una línea a predicciones_<env>.txt."""
    import json

    from fastapi.testclient import TestClient

    from app import main, predictions

    main.state["model"] = model  # sin lifespan: reutiliza el modelo ya cargado
    model.image_provider = main.get_image
    client = TestClient(main.app)
    image_id, _, data = sample

    r = client.post("/images?encode=false", files={"file": ("sat.png", data, "image/png")})
    assert r.status_code == 200 and r.json()["image_id"] == image_id
    r = client.post("/analyze/satellite", json={"image_id": image_id, "tiles": 1, "threshold": 0.1})
    assert r.status_code == 200, r.text

    log = (tmp_store / "predictions" / predictions.filename()).read_text(encoding="utf-8").splitlines()
    assert len(log) == 1
    rec = json.loads(log[0])
    assert rec["endpoint"] == "/analyze/satellite" and rec["env"] == "test"
    assert rec["result"]["resumen"]["parcelas"] == r.json()["summary"]["parcelas"]
