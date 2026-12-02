"""Análisis de salud de cultivos.

1. SAM 3 decide DÓNDE hay vegetación y suelo (prompts de texto).
2. El color decide en QUÉ ESTADO está cada píxel de vegetación:

   a) Sombra (muy oscuro) o gris sin color          -> se ignora ("otro")
   b) Tono verde  (>= hue_healthy, p. ej. 60°)       -> SANA
   c) Tono amarillo (40° .. hue_healthy)             -> ESTRESADA (amarilleo)
   d) Tono rojo/marrón (< 40°):
        - si su color se parece al suelo de ESTA foto -> TIERRA entre hojas (cuenta como suelo)
        - si no                                       -> ESTRESADA (hoja seca)

   El "parecido al suelo" se mide con la distancia de Mahalanobis en cromaticidad
   (r, g normalizados, insensible al brillo) respecto a los píxeles que SAM 3 marcó como suelo.
   Así la tierra que asoma entre las hojas ya no se cuenta como planta estresada.

El tono (hue) es más estable que un índice como VARI frente a fotos cálidas o con bruma.
VARI se sigue reportando como métrica informativa.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .sam3 import Sam3

DEFAULT_VEGETATION = ["green plant", "crop plants", "leaves", "dry plant", "yellow leaves"]
DEFAULT_SOIL = ["bare soil", "dry cracked soil", "sand"]

YELLOW_MIN_HUE = 40.0  # por debajo: rojo / marrón
GREEN_MAX_HUE = 200.0  # por encima: cian / azul (reflejos de cielo) -> se ignora
MIN_SAT = 0.08  # menos saturado = gris, sin información de color
MIN_VAL = 0.12  # más oscuro = sombra
MIN_SOIL_PIXELS = 500  # mínimo para estimar el color del suelo de la foto

COLORS = {  # RGBA para la superposición
    "sana": (46, 160, 67, 150),
    "estresada": (230, 160, 20, 160),
    "suelo": (170, 90, 40, 140),
    "tierra_entre_plantas": (170, 90, 40, 90),
}


@dataclass
class CropParams:
    vegetation_prompts: list[str] = field(default_factory=lambda: list(DEFAULT_VEGETATION))
    soil_prompts: list[str] = field(default_factory=lambda: list(DEFAULT_SOIL))
    threshold: float = 0.35  # umbral de SAM 3 (más bajo = más cobertura)
    hue_healthy: float = 60.0  # tono mínimo (grados) para considerar un píxel verde/sano
    soil_similarity: float = 4.0  # distancia² de Mahalanobis: menor = más estricto para llamar "tierra"


# ---------- máscaras de SAM 3 (cacheadas: recalibrar el color no vuelve a correr el modelo) ----------
_mask_cache: OrderedDict[tuple, tuple[np.ndarray, np.ndarray]] = OrderedDict()
_MASK_CACHE_SIZE = 6


def _union(model: Sam3, image_id: str, prompts: list[str], size, threshold: float) -> np.ndarray:
    w, h = size
    acc = np.zeros((h, w), dtype=bool)
    for p in prompts:
        for d in model.segment(image_id, p, size, threshold=threshold, max_detections=100):
            acc |= d.mask
    return acc


def sam_masks(model: Sam3, image_id: str, size, params: CropParams) -> tuple[np.ndarray, np.ndarray, bool]:
    key = (image_id, round(params.threshold, 3), tuple(params.vegetation_prompts), tuple(params.soil_prompts))
    if key in _mask_cache:
        _mask_cache.move_to_end(key)
        return (*_mask_cache[key], True)
    veg = _union(model, image_id, params.vegetation_prompts, size, params.threshold)
    soil = _union(model, image_id, params.soil_prompts, size, params.threshold) & ~veg
    _mask_cache[key] = (veg, soil)
    while len(_mask_cache) > _MASK_CACHE_SIZE:
        _mask_cache.popitem(last=False)
    return veg, soil, False


# ---------- color ----------
def vari(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[..., i].astype(np.float32) for i in range(3))
    den = g + r - b
    out = np.zeros_like(g)
    ok = np.abs(den) > 1.0
    out[ok] = (g[ok] - r[ok]) / den[ok]
    return np.clip(out, -1.0, 1.0)


def hsv(image: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tono en grados [0, 360), saturación y valor en [0, 1]."""
    a = np.asarray(image.convert("RGB").convert("HSV"), dtype=np.float32)
    return a[..., 0] * (360.0 / 255.0), a[..., 1] / 255.0, a[..., 2] / 255.0


def chroma(rgb: np.ndarray) -> np.ndarray:
    """Cromaticidad (r, g) normalizada: describe el color sin depender del brillo."""
    x = rgb.astype(np.float32)
    s = x.sum(axis=-1, keepdims=True) + 1e-6
    return (x / s)[..., :2]


class SoilModel:
    """Distribución del color del suelo en ESTA foto (media + covarianza en cromaticidad)."""

    def __init__(self, samples: np.ndarray):
        if len(samples) > 50_000:
            idx = np.random.default_rng(0).choice(len(samples), 50_000, replace=False)
            samples = samples[idx]
        self.mean = samples.mean(axis=0)
        cov = np.cov(samples, rowvar=False) + np.eye(2) * 1e-5  # regularizada
        self.inv = np.linalg.inv(cov)

    def distance2(self, c: np.ndarray) -> np.ndarray:
        d = c - self.mean
        return np.einsum("...i,ij,...j->...", d, self.inv, d)


def classify_pixels(
    rgb: np.ndarray, veg: np.ndarray, soil: np.ndarray, params: CropParams
) -> dict[str, np.ndarray]:
    """Clasifica los píxeles de vegetación. Devuelve máscaras booleanas por clase."""
    h, s, v = hsv(Image.fromarray(rgb))
    ignored = veg & ((v < MIN_VAL) | (s < MIN_SAT) | (h > GREEN_MAX_HUE))
    colored = veg & ~ignored

    green = colored & (h >= params.hue_healthy)
    yellow = colored & (h >= YELLOW_MIN_HUE) & (h < params.hue_healthy)
    reddish = colored & ((h < YELLOW_MIN_HUE) | (h > 330))  # el rojo da la vuelta en 360°

    c = chroma(rgb)
    soil_ref = soil & (v >= MIN_VAL)
    if soil_ref.sum() >= MIN_SOIL_PIXELS:
        model = SoilModel(c[soil_ref])
        soil_like = np.zeros_like(veg)
        soil_like[reddish] = model.distance2(c[reddish]) <= params.soil_similarity
        soil_ref_used = True
    else:
        # Sin suficiente suelo visible para aprender su color: marrón poco saturado ~ tierra
        soil_like = reddish & (s < 0.5)
        soil_ref_used = False

    dry = reddish & ~soil_like
    return {
        "sana": green,
        "amarillenta": yellow,
        "seca": dry,
        "tierra_entre_plantas": soil_like,
        "ignorada": ignored,
        "_soil_ref_used": np.array(soil_ref_used),
    }


def verdict(veg_pct: float, soil_pct: float, healthy_share: float) -> tuple[str, str]:
    if veg_pct < 1 and soil_pct < 5:
        return "sin cultivo detectado", "No se encontró vegetación ni suelo. Prueba bajar el umbral de SAM 3."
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
    rgb = np.asarray(image.convert("RGB"))
    veg, soil, cached = sam_masks(model, image_id, image.size, params)
    cls = classify_pixels(rgb, veg, soil, params)

    healthy = cls["sana"]
    stressed = cls["amarillenta"] | cls["seca"]
    soil_all = soil | cls["tierra_entre_plantas"]
    plant = healthy | stressed

    total = veg.size
    pct = lambda m: round(100.0 * float(m.sum()) / total, 1)  # noqa: E731
    plant_n = int(plant.sum())
    healthy_share = float(healthy.sum() / plant_n) if plant_n else 0.0
    veg_pct = 100.0 * plant_n / total
    soil_pct = 100.0 * float(soil_all.sum()) / total
    label, explanation = verdict(veg_pct, soil_pct, healthy_share)

    overlay = np.zeros((*veg.shape, 4), dtype=np.uint8)
    overlay[soil] = COLORS["suelo"]
    overlay[cls["tierra_entre_plantas"]] = COLORS["tierra_entre_plantas"]
    overlay[stressed] = COLORS["estresada"]
    overlay[healthy] = COLORS["sana"]

    v = vari(rgb)
    return {
        "verdict": label,
        "explanation": explanation,
        "coverage": {
            "vegetacion_pct": round(veg_pct, 1),
            "sana_pct": pct(healthy),
            "estresada_pct": pct(stressed),
            "suelo_pct": round(soil_pct, 1),
            "otro_pct": round(100.0 - veg_pct - soil_pct, 1),
        },
        "detalle": {
            "amarillenta_pct": pct(cls["amarillenta"]),
            "seca_pct": pct(cls["seca"]),
            "tierra_entre_plantas_pct": pct(cls["tierra_entre_plantas"]),
            "sombra_o_sin_color_pct": pct(cls["ignorada"]),
            "color_de_suelo_aprendido": bool(cls["_soil_ref_used"]),
        },
        "vegetacion_sana_ratio": round(healthy_share, 3),
        "vari_medio_vegetacion": round(float(v[plant].mean()), 3) if plant_n else None,
        "params": {
            "threshold": params.threshold,
            "hue_healthy": params.hue_healthy,
            "soil_similarity": params.soil_similarity,
        },
        "mascaras_en_cache": cached,
        "overlay": Image.fromarray(overlay),  # RGBA
    }
