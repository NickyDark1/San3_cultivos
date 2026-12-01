"""Análisis de salud de cultivos: SAM 3 (qué es vegetación / suelo) + índice VARI (qué tan verde).

VARI = (G - R) / (G + R - B)  — índice de vegetación en RGB visible (no requiere cámara multiespectral).
  > ~0.05 : vegetación verde, activa
  < ~0.05 : amarilla / marrón / seca
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .sam3 import Sam3

DEFAULT_VEGETATION = ["green plant", "crop plants", "leaves", "dry plant", "yellow leaves"]
DEFAULT_SOIL = ["bare soil", "dry cracked soil", "sand"]

COLORS = {  # RGBA para la superposición
    "sana": (46, 160, 67, 150),
    "estresada": (230, 160, 20, 160),
    "suelo": (170, 90, 40, 140),
}


@dataclass
class CropParams:
    vegetation_prompts: list[str] = field(default_factory=lambda: list(DEFAULT_VEGETATION))
    soil_prompts: list[str] = field(default_factory=lambda: list(DEFAULT_SOIL))
    threshold: float = 0.35  # umbral de SAM 3 (más bajo = más cobertura)
    vari_healthy: float = 0.05  # VARI mínimo para considerar un píxel "sano"


def _union(model: Sam3, image_id: str, prompts: list[str], size, threshold: float) -> np.ndarray:
    w, h = size
    acc = np.zeros((h, w), dtype=bool)
    for p in prompts:
        for d in model.segment(image_id, p, size, threshold=threshold, max_detections=100):
            acc |= d.mask
    return acc


def vari(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[..., i].astype(np.float32) for i in range(3))
    den = g + r - b
    out = np.zeros_like(g)
    ok = np.abs(den) > 1.0
    out[ok] = (g[ok] - r[ok]) / den[ok]
    return np.clip(out, -1.0, 1.0)


def verdict(veg_pct: float, soil_pct: float, healthy_share: float) -> tuple[str, str]:
    if veg_pct < 5 and soil_pct >= 30:
        return "árido", "Casi sin vegetación: suelo desnudo predominante."
    if soil_pct > 50 and healthy_share < 0.5:
        return "árido", "Predomina suelo seco y la poca vegetación está estresada."
    if healthy_share >= 0.7:
        if soil_pct > 40:
            return "saludable con baja cobertura", "Las plantas están verdes, pero hay mucho suelo expuesto."
        return "saludable", "La mayor parte de la vegetación está verde y activa."
    if healthy_share >= 0.4:
        return "estrés moderado", "Parte importante de la vegetación muestra amarilleo o sequedad."
    return "estrés severo", "La mayoría de la vegetación está amarilla, marrón o seca."


def analyze(model: Sam3, image_id: str, image: Image.Image, params: CropParams) -> dict:
    size = image.size
    rgb = np.asarray(image.convert("RGB"))
    veg = _union(model, image_id, params.vegetation_prompts, size, params.threshold)
    soil = _union(model, image_id, params.soil_prompts, size, params.threshold) & ~veg

    v = vari(rgb)
    healthy = veg & (v >= params.vari_healthy)
    stressed = veg & ~healthy

    total = veg.size
    veg_n, soil_n = int(veg.sum()), int(soil.sum())
    healthy_share = float(healthy.sum() / veg_n) if veg_n else 0.0
    veg_pct, soil_pct = 100 * veg_n / total, 100 * soil_n / total
    label, explanation = verdict(veg_pct, soil_pct, healthy_share)

    overlay = np.zeros((*veg.shape, 4), dtype=np.uint8)
    overlay[soil] = COLORS["suelo"]
    overlay[stressed] = COLORS["estresada"]
    overlay[healthy] = COLORS["sana"]

    return {
        "verdict": label,
        "explanation": explanation,
        "coverage": {
            "vegetacion_pct": round(veg_pct, 1),
            "sana_pct": round(100 * healthy.sum() / total, 1),
            "estresada_pct": round(100 * stressed.sum() / total, 1),
            "suelo_pct": round(soil_pct, 1),
            "otro_pct": round(100 - veg_pct - soil_pct, 1),
        },
        "vegetacion_sana_ratio": round(healthy_share, 3),
        "vari_medio_vegetacion": round(float(v[veg].mean()), 3) if veg_n else None,
        "overlay": Image.fromarray(overlay),  # RGBA
    }
