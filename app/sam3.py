"""Inferencia SAM 3 (ONNX) sin torch/transformers.

Grafos (repo tepirale/sam3-ONNX):
  vision_encoder : pixel_values [1,3,1008,1008] -> fpn_hidden_state_0/1/2
  text_encoder   : input_ids, attention_mask [1,32] -> text_features [1,32,256]
  prompt_decoder : fpn*, text_features, attention_mask -> pred_masks, pred_boxes,
                   pred_logits, presence_logits, semantic_seg
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

log = logging.getLogger("sam3")

REPO_ID = "tepirale/sam3-ONNX"
IMAGE_SIZE = 1008
TEXT_LEN = 32
MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.5, 0.5, 0.5], dtype=np.float32).reshape(3, 1, 1)
COMPONENTS = ("vision_encoder", "text_encoder", "prompt_decoder")


def _suffix(variant: str) -> str:
    return "" if variant in ("", "fp32") else f"_{variant}"


def download_gcs_prefix(uri: str, dest: Path, only: list[str] | None = None) -> int:
    """Copia gs://bucket/prefix/** a dest conservando la estructura. Devuelve nº de archivos."""
    from google.cloud import storage

    bucket_name, _, prefix = uri[5:].partition("/")
    prefix = prefix.strip("/")
    client = storage.Client()
    n = 0
    for blob in client.list_blobs(bucket_name, prefix=prefix + "/" if prefix else None):
        rel = blob.name[len(prefix) + 1:] if prefix else blob.name
        if not rel or rel.endswith("/") or (only and not any(rel.startswith(o) or rel == o for o in only)):
            continue
        target = dest / rel
        if target.exists() and target.stat().st_size == blob.size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(target))
        n += 1
    return n


def ensure_models(model_dir: Path, variant: str, uri: str | None = None) -> None:
    """Garantiza que los .onnx de la variante (y el tokenizer) estén en model_dir.

    uri = gs://bucket/carpeta  -> los copia desde Cloud Storage (estructura: onnx/*.onnx*, tokenizer.json)
    uri = None / hf            -> los descarga de Hugging Face (tepirale/sam3-ONNX)
    """
    sfx = _suffix(variant)
    needed = [model_dir / "onnx" / f"{c}{sfx}.onnx" for c in COMPONENTS]
    needed.append(model_dir / "tokenizer.json")
    if all(p.exists() for p in needed):
        return
    if uri and uri.startswith("gs://"):
        log.info("Descargando modelos '%s' desde %s en %s ...", variant, uri, model_dir)
        n = download_gcs_prefix(uri, model_dir, [f"onnx/{c}{sfx}.onnx" for c in COMPONENTS] + ["tokenizer", "config", "special_tokens", "vocab", "merges"])
        missing = [str(p) for p in needed if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Faltan en {uri}: {missing}")
        log.info("Modelos copiados desde el bucket (%d archivos)", n)
        return
    from huggingface_hub import snapshot_download

    log.info("Descargando modelos '%s' de %s en %s (puede tardar)...", variant, REPO_ID, model_dir)
    snapshot_download(
        REPO_ID,
        local_dir=str(model_dir),
        allow_patterns=[f"onnx/{c}{sfx}.onnx*" for c in COMPONENTS] + ["*.json"],
    )


def gpu_count() -> int:
    """Cuenta GPUs preguntando al driver NVIDIA (libcuda). 0 si no hay driver o GPU.

    Necesario porque onnxruntime-gpu lista CUDAExecutionProvider aunque no haya GPU,
    y crear la sesión CUDA sin driver puede tumbar el proceso (segfault).
    """
    import ctypes

    for name in ("libcuda.so.1", "libcuda.so", "nvcuda.dll"):
        try:
            cuda = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        return 0
    try:
        if cuda.cuInit(0) != 0:
            return 0
        n = ctypes.c_int(0)
        if cuda.cuDeviceGetCount(ctypes.byref(n)) != 0:
            return 0
        return n.value
    except Exception:
        return 0


def pick_providers(device: str = "auto") -> list:
    """auto: CUDA si hay GPU NVIDIA y onnxruntime-gpu la soporta; si no CPU. cpu/cuda fuerzan."""
    if device != "cpu" and gpu_count() == 0:
        log.info("No se detectó GPU NVIDIA: usando CPU")
        device = "cpu"
    if device != "cpu":
        if hasattr(ort, "preload_dlls"):  # carga libs CUDA/cuDNN de los paquetes pip nvidia-*
            try:
                ort.preload_dlls()
            except Exception as e:  # sin GPU / sin libs: seguimos en CPU
                log.info("preload_dlls no disponible: %s", e)
        if "CUDAExecutionProvider" in ort.get_available_providers():
            return [
                ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                "CPUExecutionProvider",
            ]
        if device == "cuda":
            log.warning("Se pidió CUDA pero onnxruntime no la ve; usando CPU")
    return ["CPUExecutionProvider"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class Detection:
    score: float
    box: list[float]  # xyxy en píxeles de la imagen
    mask: np.ndarray  # bool [H, W]


class Sam3:
    def __init__(
        self, model_dir: Path, variant: str = "q4", threads: int = 0, cache_size: int = 3, device: str = "auto"
    ):
        self.variant = variant
        sfx = _suffix(variant)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Sin arena: el vision encoder (1008x1008) crea buffers de atención de varios GB;
        # con arena ORT los retiene y el contenedor acaba paginando a disco.
        opts.enable_cpu_mem_arena = os.getenv("SAM3_MEM_ARENA", "0") == "1"
        if threads > 0:
            opts.intra_op_num_threads = threads
        providers = pick_providers(device)
        log.info("Providers disponibles: %s -> usando %s", ort.get_available_providers(), providers)

        def load(name: str) -> ort.InferenceSession:
            path = model_dir / "onnx" / f"{name}{sfx}.onnx"
            t0 = time.perf_counter()
            s = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
            log.info("Cargado %s en %.1fs", path.name, time.perf_counter() - t0)
            return s

        self.vision = load("vision_encoder")
        self.text = load("text_encoder")
        self.decoder = load("prompt_decoder")
        # Si CUDA falla al crear la sesión (no hay GPU/driver), ORT cae a CPU solo: lo reflejamos.
        self.device = "cuda" if "CUDAExecutionProvider" in self.vision.get_providers() else "cpu"
        log.info("Dispositivo efectivo: %s", self.device)

        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        pad_id = self.tokenizer.token_to_id("<|endoftext|>")
        self.tokenizer.enable_truncation(TEXT_LEN)
        self.tokenizer.enable_padding(length=TEXT_LEN, pad_id=pad_id, pad_token="<|endoftext|>")

        # Caches: embeddings de imagen (pesados, ~110 MB c/u) y de texto (ligeros)
        self._img_cache: OrderedDict[str, list[np.ndarray]] = OrderedDict()
        self._txt_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._cache_size = cache_size
        self.image_provider = None  # callable(image_id) -> PIL.Image | None (lo pone la app)
        self._lock = threading.Lock()  # ORT en CPU ya usa todos los núcleos: serializamos

    # ---------- encoders ----------
    @staticmethod
    def preprocess(image: Image.Image) -> np.ndarray:
        img = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        x = (x - MEAN) / STD
        return x[None]

    def encode_image(self, image_id: str, image: Image.Image) -> float:
        """Corre el vision encoder y guarda el resultado. Devuelve segundos."""
        if image_id in self._img_cache:
            self._img_cache.move_to_end(image_id)
            return 0.0
        t0 = time.perf_counter()
        with self._lock:
            fpn = self.vision.run(None, {"pixel_values": self.preprocess(image)})
        self._img_cache[image_id] = fpn
        while len(self._img_cache) > self._cache_size:
            self._img_cache.popitem(last=False)
        return time.perf_counter() - t0

    def has_image(self, image_id: str) -> bool:
        return image_id in self._img_cache

    def encode_text(self, prompt: str) -> tuple[np.ndarray, np.ndarray]:
        key = prompt.strip().lower()
        if key not in self._txt_cache:
            enc = self.tokenizer.encode(key)
            ids = np.array([enc.ids], dtype=np.int64)
            mask = np.array([enc.attention_mask], dtype=np.int64)
            with self._lock:
                feats = self.text.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            self._txt_cache[key] = (feats, mask)
        return self._txt_cache[key]

    # ---------- decoder ----------
    def segment(
        self,
        image_id: str,
        prompt: str,
        size: tuple[int, int],
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
        max_detections: int = 50,
    ) -> list[Detection]:
        if image_id not in self._img_cache:
            # El embedding salió de la caché (LRU): si la app aún tiene la imagen, se recodifica.
            img = self.image_provider(image_id) if self.image_provider else None
            if img is None:
                raise KeyError(image_id)
            self.encode_image(image_id, img)
        fpn = self._img_cache[image_id]
        feats, mask = self.encode_text(prompt)
        with self._lock:
            masks, boxes, logits, presence, _ = self.decoder.run(
                None,
                {
                    "fpn_hidden_state_0": fpn[0],
                    "fpn_hidden_state_1": fpn[1],
                    "fpn_hidden_state_2": fpn[2],
                    "text_features": feats,
                    "attention_mask": mask,
                },
            )
        scores = _sigmoid(logits[0]) * _sigmoid(presence[0, 0])
        keep = np.where(scores > threshold)[0]
        keep = keep[np.argsort(-scores[keep])][:max_detections]

        w, h = size
        out: list[Detection] = []
        for i in keep:
            prob = Image.fromarray(_sigmoid(masks[0, i]).astype(np.float32))  # modo "F"
            prob = np.asarray(prob.resize((w, h), Image.BILINEAR))
            m = prob > mask_threshold
            if not m.any():
                continue
            x0, y0, x1, y1 = boxes[0, i].tolist()
            out.append(
                Detection(
                    score=float(scores[i]),
                    box=[max(0, x0 * w), max(0, y0 * h), min(w, x1 * w), min(h, y1 * h)],
                    mask=m,
                )
            )
        return out


def from_env() -> Sam3:
    model_dir = Path(os.getenv("SAM3_MODEL_DIR", "/models"))
    variant = os.getenv("SAM3_VARIANT", "q4")
    ensure_models(model_dir, variant, os.getenv("SAM3_MODEL_URI") or None)
    return Sam3(
        model_dir,
        variant=variant,
        threads=int(os.getenv("SAM3_THREADS", "0")),
        cache_size=int(os.getenv("SAM3_IMAGE_CACHE", "3")),
        device=os.getenv("SAM3_DEVICE", "auto"),
    )
