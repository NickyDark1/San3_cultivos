# Imagen única para Cloud Run (GPU L4) y para local (CPU).
# - El modelo NO va en el repo ni en la imagen: al arrancar se copia desde el bucket indicado en
#   SAM3_MODEL_URI (gs://<bucket>/models/sam3-q4). Sin esa variable se descarga de Hugging Face.
# - onnxruntime-gpu trae también el provider de CPU: si no hay GPU, la app usa CPU sola.
# - CUDA 12 + cuDNN 9 llegan como paquetes pip (nvidia-*), no hace falta imagen base de NVIDIA;
#   el driver lo pone Cloud Run.
FROM python:3.11-slim

ARG ORT_PACKAGE="onnxruntime-gpu[cuda,cudnn]==1.22.0"
ARG SAM3_VARIANT=q4
ARG BAKE_MODELS=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SAM3_MODEL_DIR=/models \
    SAM3_VARIANT=${SAM3_VARIANT} \
    SAM3_DEVICE=auto \
    SAM3_DATA_DIR=/data \
    HF_HOME=/models/.hf \
    PYTHONPATH=/srv \
    PORT=8080

WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt "${ORT_PACKAGE}"

# Opcional (BAKE_MODELS=1): meter los modelos de Hugging Face dentro de la imagen.
# Va ANTES de copiar el resto del código: un cambio en la app no vuelve a descargar los modelos.
COPY app/sam3.py ./app/sam3.py
RUN touch app/__init__.py && mkdir -p /models && if [ "$BAKE_MODELS" = "1" ]; then \
      python -c "from pathlib import Path; from app.sam3 import ensure_models; ensure_models(Path('/models'), '${SAM3_VARIANT}')" \
      && rm -rf /models/.hf /models/.cache; \
    fi

COPY app ./app
COPY static ./static

# /data = historial y predicciones en local (volumen). En Cloud Run van al bucket
# (SAM3_HISTORY_URI y PREDICTIONS_URI = gs://...).
RUN useradd -m appuser && mkdir -p /data && chown -R appuser /models /data
USER appuser
WORKDIR /home/appuser

EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
