"""Análisis satelital: delinear cada parcela con SAM 3 y clasificar su vigor por color.

1. Mosaico opcional (tiles x tiles con solape): SAM 3 trabaja a 1008 px y devuelve como mucho
   200 objetos por prompt; partir la imagen sube la resolución efectiva y el número de parcelas.
2. Fusión voraz: los candidatos de todos los prompts/teselas se ordenan por puntuación y cada uno
   reclama solo los píxeles libres. Si más de la mitad ya estaba ocupada es un duplicado y se descarta.
   El resultado es un mapa de etiquetas (cada píxel pertenece a 0 o 1 parcela).
3. Por parcela: % de píxeles verdes (tono >= hue_green), VARI medio y color medio ->
   vigorosa / moderada / suelo-cosechada. Los umbrales se recalculan al instante (las parcelas se cachean).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .crops import hsv, vari
from .sam3 import Sam3

DEFAULT_PROMPTS = ["plot of land", "field", "crop field"]  # ver README: "agricultural field" devuelve la imagen entera

CLASS_COLORS = {  # RGBA
    "vigorosa": (34, 170, 70, 165),
    "moderada": (225, 190, 40, 165),
    "suelo": (190, 110, 55, 165),
}
CLASS_LABELS = {"vigorosa": "Vegetación vigorosa", "moderada": "Vegetación moderada", "suelo": "Suelo / cosechada"}


@dataclass
class SatParams:
    prompts: list[str] = field(default_factory=lambda: list(DEFAULT_PROMPTS))
    tiles: int = 2  # 1 = imagen completa; 2 = 2x2; 3 = 3x3
    threshold: float = 0.1  # umbral SAM 3 (las parcelas individuales puntúan bajo: 0.1-0.5)
    min_area_pct: float = 0.02  # descarta parcelas más pequeñas (% de la imagen)
    max_area_pct: float = 20.0  # descarta máscaras gigantes (p. ej. "todo el campo")
    hue_green: float = 65.0  # tono mínimo (°) para considerar un píxel verde
    vigor_min: float = 0.6  # >= este % verde -> vigorosa
    bare_max: float = 0.25  # < este % verde -> suelo / cosechada
    meters_per_pixel: float | None = None  # resolución de la imagen original (p. ej. Sentinel-2 = 10)


# ---------- segmentación (cacheada) ----------
_cache: OrderedDict[tuple, tuple[np.ndarray, list[dict]]] = OrderedDict()
_CACHE_SIZE = 4


def _tiles(w: int, h: int, n: int, overlap: float = 0.08):
    sx, sy = w / n, h / n
    ox, oy = int(sx * overlap), int(sy * overlap)
    for i in range(n):
        for j in range(n):
            x0, x1 = max(0, int(j * sx) - ox), min(w, int((j + 1) * sx) + ox)
            y0, y1 = max(0, int(i * sy) - oy), min(h, int((i + 1) * sy) + oy)
            yield i, j, (x0, y0, x1, y1)


def _bbox(mask: np.ndarray):
    rows, cols = np.any(mask, axis=1), np.any(mask, axis=0)
    if not rows.any():
        return None
    y0, y1 = np.where(rows)[0][[0, -1]]
    x0, x1 = np.where(cols)[0][[0, -1]]
    return int(y0), int(y1) + 1, int(x0), int(x1) + 1


def segment_parcels(model: Sam3, image_id: str, image: Image.Image, p: SatParams) -> tuple[np.ndarray, list[dict], bool]:
    """Devuelve (mapa de etiquetas int32, lista de parcelas con bbox/score/prompt, cacheado?)."""
    key = (image_id, p.tiles, round(p.threshold, 3), tuple(p.prompts), p.min_area_pct, p.max_area_pct)
    if key in _cache:
        _cache.move_to_end(key)
        return (*_cache[key], True)

    w, h = image.size
    total = w * h
    min_area, max_area = total * p.min_area_pct / 100, total * p.max_area_pct / 100
    cands = []  # (score, y0, y1, x0, x1, mask_local, prompt)
    for i, j, (x0, y0, x1, y1) in _tiles(w, h, p.tiles):
        tile = image.crop((x0, y0, x1, y1)) if p.tiles > 1 else image
        tkey = f"{image_id}#t{p.tiles}-{i}-{j}" if p.tiles > 1 else image_id
        model.encode_image(tkey, tile)
        for prompt in p.prompts:
            for d in model.segment(tkey, prompt, tile.size, threshold=p.threshold, max_detections=200):
                bb = _bbox(d.mask)
                if bb is None:
                    continue
                by0, by1, bx0, bx1 = bb
                local = d.mask[by0:by1, bx0:bx1]
                area = int(local.sum())
                if area < min_area or area > max_area:
                    continue
                cands.append((d.score, y0 + by0, y0 + by1, x0 + bx0, x0 + bx1, local, prompt))

    cands.sort(key=lambda c: -c[0])
    labels = np.zeros((h, w), dtype=np.int32)
    parcels: list[dict] = []
    for score, y0, y1, x0, x1, local, prompt in cands:
        region = labels[y0:y1, x0:x1]
        free = local & (region == 0)
        n_free = int(free.sum())
        if n_free < 0.5 * local.sum() or n_free < min_area:
            continue  # duplicado (otro prompt / tesela vecina) o resto demasiado pequeño
        pid = len(parcels) + 1
        region[free] = pid
        parcels.append({"id": pid, "score": round(float(score), 3), "prompt": prompt, "bbox": [x0, y0, x1, y1]})

    _cache[key] = (labels, parcels)
    while len(_cache) > _CACHE_SIZE:
        _cache.popitem(last=False)
    return labels, parcels, False


# ---------- análisis por parcela (rápido, sin modelo) ----------
def classify(green_frac: float, p: SatParams) -> str:
    if green_frac >= p.vigor_min:
        return "vigorosa"
    if green_frac < p.bare_max:
        return "suelo"
    return "moderada"


def analyze(model: Sam3, image_id: str, image: Image.Image, p: SatParams, scale: float = 1.0) -> dict:
    """scale = tamaño original / tamaño procesado (para pasar píxeles a hectáreas)."""
    labels, parcels, cached = segment_parcels(model, image_id, image, p)
    rgb = np.asarray(image.convert("RGB"))
    h_, s_, v_ = hsv(image)
    green = (h_ >= p.hue_green) & (h_ <= 200) & (s_ >= 0.08) & (v_ >= 0.08)
    vr = vari(rgb)

    n = len(parcels)
    flat = labels.ravel()
    counts = np.bincount(flat, minlength=n + 1)
    g_counts = np.bincount(flat, weights=green.ravel(), minlength=n + 1)
    v_sum = np.bincount(flat, weights=vr.ravel(), minlength=n + 1)
    rgb_sum = [np.bincount(flat, weights=rgb[..., c].ravel().astype(np.float64), minlength=n + 1) for c in range(3)]
    ys, xs = np.indices(labels.shape)
    cy = np.bincount(flat, weights=ys.ravel(), minlength=n + 1)
    cx = np.bincount(flat, weights=xs.ravel(), minlength=n + 1)

    px_area_m2 = (p.meters_per_pixel * scale) ** 2 if p.meters_per_pixel else None
    total = labels.size
    out_parcels, class_px = [], {k: 0 for k in CLASS_COLORS}
    lut = np.zeros((n + 1, 4), dtype=np.uint8)
    for par in parcels:
        i = par["id"]
        c = int(counts[i])
        if c == 0:
            continue
        gf = float(g_counts[i] / c)
        cls = classify(gf, p)
        class_px[cls] += c
        lut[i] = CLASS_COLORS[cls]
        out_parcels.append(
            {
                **par,
                "pixels": c,
                "area_pct": round(100 * c / total, 3),
                "area_ha": round(c * px_area_m2 / 10_000, 2) if px_area_m2 else None,
                "verde_pct": round(100 * gf, 1),
                "vari": round(float(v_sum[i] / c), 3),
                "color": "#%02x%02x%02x" % tuple(int(rgb_sum[k][i] / c) for k in range(3)),
                "clase": cls,
                "centro": [round(float(cx[i] / c), 1), round(float(cy[i] / c), 1)],
            }
        )

    overlay = lut[labels]
    # bordes blancos entre parcelas
    edge = np.zeros(labels.shape, dtype=bool)
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    edge[1:, :] |= labels[1:, :] != labels[:-1, :]
    edge &= labels > 0
    overlay[edge] = (255, 255, 255, 230)

    # mapa de etiquetas codificado en RGB (id = R + 256*G) para que la página sepa qué parcela hay bajo el ratón
    lab_rgb = np.zeros((*labels.shape, 3), dtype=np.uint8)
    lab_rgb[..., 0] = labels & 255
    lab_rgb[..., 1] = (labels >> 8) & 255

    covered = int(sum(class_px.values()))
    summary = {
        "parcelas": len(out_parcels),
        "cobertura_pct": round(100 * covered / total, 1),
        "por_clase": {
            k: {
                "parcelas": sum(1 for q in out_parcels if q["clase"] == k),
                "area_pct": round(100 * class_px[k] / covered, 1) if covered else 0.0,
                "area_ha": round(class_px[k] * px_area_m2 / 10_000, 1) if px_area_m2 else None,
            }
            for k in CLASS_COLORS
        },
        "vari_medio": round(float(vr[labels > 0].mean()), 3) if covered else None,
        "area_total_ha": round(covered * px_area_m2 / 10_000, 1) if px_area_m2 else None,
    }
    return {
        "summary": summary,
        "parcels": out_parcels,
        "classes": {k: {"label": CLASS_LABELS[k], "color": "rgb(%d,%d,%d)" % CLASS_COLORS[k][:3]} for k in CLASS_COLORS},
        "params": {
            "prompts": p.prompts, "tiles": p.tiles, "threshold": p.threshold, "min_area_pct": p.min_area_pct,
            "max_area_pct": p.max_area_pct, "hue_green": p.hue_green, "vigor_min": p.vigor_min,
            "bare_max": p.bare_max, "meters_per_pixel": p.meters_per_pixel,
        },
        "parcelas_en_cache": cached,
        "overlay": Image.fromarray(overlay),  # RGBA
        "labels": Image.fromarray(lab_rgb),
    }
