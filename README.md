# SAM 3 · Cultivos (FastAPI + ONNX · GPU o CPU)

Aplicación web para analizar cultivos con **SAM 3** (`tepirale/sam3-ONNX`, variante `q4`), segmentación por texto.

| Pestaña | Qué hace |
|---|---|
| 🌱 **Salud del cultivo** | Foto de campo → separa plantas y suelo → dice si la vegetación está sana, estresada o el terreno árido. |
| 🔲 **Detección** | Escribe conceptos ("weed", "tractor", "yellow leaf") → cajas (bounding boxes), máscaras y tabla de detecciones. |
| 🛰️ **Satelital** | Imagen satelital → delimita **cada parcela** y clasifica su vigor (vigorosa / moderada / suelo-cosechada), con área en hectáreas. |
| 🕘 **Historial** | Guarda original + análisis + resultados; se pueden abrir, comparar, descargar, reanalizar y borrar. |

Todas las pestañas muestran **original a la izquierda y análisis a la derecha** (con opacidad ajustable o apilado) y tienen umbrales calibrables. La app **detecta la GPU sola** (`/health` → `"device": "cuda"` o `"cpu"`).

---

## Cómo funciona cada análisis

### 🌱 Salud del cultivo
1. SAM 3 separa *vegetación* (`green plant`, `crop plants`, `leaves`, `dry plant`, `yellow leaves`) y *suelo* (`bare soil`, `dry cracked soil`, `sand`).
2. El color de cada píxel de vegetación decide su estado:

| Píxel dentro de una planta | Clase |
|---|---|
| Tono ≥ 60° (verde) | 🟩 sana |
| Tono 40°–60° (amarillo) | 🟨 estresada (amarilleo) |
| Tono < 40° y **color parecido al suelo de esa foto** | 🟫 tierra entre hojas → cuenta como suelo |
| Tono < 40° y **no** parecido al suelo | 🟨 estresada (hoja seca) |
| Muy oscuro o gris | ignorado (sombra) |

   El "parecido al suelo" se aprende en cada foto (distancia de Mahalanobis en cromaticidad respecto a los píxeles que SAM 3 marcó como suelo).
3. Veredicto según el % de vegetación sana: ≥ 70% saludable · 40–70% estrés moderado · < 40% estrés severo · mucho suelo y poca vegetación → árido.

### 🛰️ Satelital
1. **Mosaico** (1×1, 2×2, 3×3 con solape): SAM 3 trabaja a 1008 px y devuelve máx. 200 objetos por prompt; partir la imagen encuentra más parcelas y más pequeñas.
2. Prompts por defecto: **`plot of land`, `field`, `crop field`** con umbral **0.1**.
   - ⚠️ Evita `agricultural field` / `farmland`: SAM 3 los interpreta como **toda la imagen** (una sola máscara del 97%) y las parcelas quedan con puntuación baja.
   - Las parcelas individuales puntúan entre 0.1 y 0.5: un umbral de 0.3 deja muy pocas.
3. **Fusión**: los candidatos de todos los prompts y teselas se ordenan por puntuación y cada uno se queda con los píxeles libres; si más de la mitad ya estaba ocupada es un duplicado. Se descartan máscaras > 20% de la imagen.
4. Por parcela: **% de píxeles verdes** (tono ≥ 65°), VARI medio y color medio → 🟩 vigorosa (≥ 60% verde) · 🟨 moderada · 🟫 suelo / cosechada (< 25% verde).
5. Con **metros por píxel** (p. ej. Sentinel-2 = 10 m) calcula hectáreas.

Probado con una imagen satelital de 763×431 px, mosaico 1×1: **184 parcelas** delimitadas (49% de la imagen). Los campos verde muy oscuro y de bordes poco marcados son los que más se escapan: usa mosaico 2×2/3×3 o imágenes de mayor resolución.

Las máscaras/parcelas de SAM 3 se **cachean**: mover los umbrales de clasificación (tono, % verde, tolerancia de suelo) recalcula al instante sin volver a correr el modelo.

---

## Despliegue automático (CI/CD: GitHub Actions → Cloud Run)

```
push a dev  ─┐                    ┌─ san3-cultivos-dev   → predicciones_dev.txt
             ├─ test ─ build/push ┤
push a prod ─┘                    └─ san3-cultivos-prod  → predicciones_prod.txt
```

Pipeline [.github/workflows/deploy.yml](.github/workflows/deploy.yml), se ejecuta en **cada push a `dev` o `prod`**:

| Etapa | Qué hace |
|---|---|
| **test** | Se autentica en GCP (Workload Identity, sin llaves), baja el **modelo** (`gs://<bucket>/models/sam3-q4`) y los **datos de prueba** (`gs://<bucket>/test-data`) del bucket —ninguno está en el repo— y corre `pytest` en CPU. |
| **build-deploy** | Solo si los tests pasan: `docker build` con el `Dockerfile` del repo, push a Artifact Registry y `gcloud run deploy san3-cultivos-<rama>`. Al final comprueba `/health`. |

Pruebas ([tests/](tests/)):
- `test_model_responds` — con una entrada definida (imagen de referencia + prompt `field`) el modelo responde: tensores de entrada correctos, ≥ N detecciones, puntuaciones en [umbral, 1], máscaras y cajas dentro de la imagen.
- `test_metric_regression` — el análisis satelital de la imagen de referencia no cambia significativamente: nº de parcelas dentro de ±15% y cobertura dentro de ±5 puntos de la línea base de `expected_metrics.json` (en el bucket).
- `test_api_logs_prediction` — una llamada a la API escribe una línea en `predicciones_<env>.txt`.
- `test_storage.py` — historial y registro de predicciones (sin modelo).

**Modelo:** el contenedor no lo trae; al arrancar lo copia desde `SAM3_MODEL_URI` (bucket).
**Predicciones:** cada llamada a `/segment`, `/analyze/crops` y `/analyze/satellite` añade una línea JSON (fecha, entorno, revisión, endpoint, parámetros, resultado, segundos, dispositivo) a `gs://<bucket>/predictions/predicciones_<dev|prod>.txt` (append con `compose` de Cloud Storage, seguro con varias instancias).

### Puesta en marcha (una vez)
1. **Cloud Shell** (icono `>_` en la consola de GCP) con el proyecto seleccionado:
   ```bash
   git clone https://github.com/NickyDark1/San3_cultivos.git && cd San3_cultivos
   bash infra/setup_gcp.sh
   ```
   Crea bucket, Artifact Registry, cuentas de servicio, Workload Identity y sube el modelo. Imprime las variables para GitHub.
2. **Datos de prueba:** sube la carpeta `datos_bucket/test-data/` (imagen + `expected_metrics.json`) a `gs://<bucket>/test-data/`.
3. **GitHub** → Settings → Secrets and variables → Actions → *Variables*: crea las 7 variables que imprimió el script.
4. Crea las ramas `dev` y `prod` y haz push: cada push despliega su servicio.

> **Cuota de GPU:** dos servicios con L4 necesitan cuota para 2 GPU en la región. Si solo tienes 1, en GitHub → Settings → Environments → `dev` añade la variable `CLOUD_RUN_GPU = 0` (dev en CPU, lento) o pide más cuota.

Configuración de cada servicio (la pone el pipeline): 16 GiB / 4 CPU, L4 × 1 sin redundancia zonal, instancias 0–1, concurrencia 4, timeout 300 s, público (`--allow-unauthenticated`). La app no tiene usuarios: cualquiera con la URL puede usarla y borrar el historial.

---

## Ejecutar en local (CPU)

```powershell
docker compose up -d --build
```

Abre http://localhost:8000. Modelos en el volumen `sam3-models`, historial en el volumen `sam3-data`.

> En CPU es **lento**: ~2–3 min por imagen (o por tesela del mosaico) para el vision encoder y ~10 s por prompt (7 núcleos). Sirve para desarrollo; para uso real, la GPU.

---

## API

| Método | Ruta | Uso |
|---|---|---|
| GET | `/health` | estado, variante, dispositivo y si el historial es persistente |
| POST | `/images?encode=true` | subir imagen (multipart `file`) → `image_id`. `encode=false` solo la guarda (satelital) |
| POST | `/analyze/crops` | `{image_id, threshold?, hue_healthy?, soil_similarity?, vegetation_prompts?, soil_prompts?}` |
| POST | `/segment` | `{image_id, prompts: [...], threshold?}` → cajas + máscaras |
| POST | `/analyze/satellite` | `{image_id, prompts?, tiles?, threshold?, min_area_pct?, max_area_pct?, hue_green?, vigor_min?, bare_max?, meters_per_pixel?}` → parcelas, resumen, overlay y mapa de etiquetas |
| GET | `/history?kind=` | lista (`salud`, `deteccion`, `satelital`) |
| POST | `/history` | guardar (multipart: `kind, name, captured_at, note, params, summary, results, original, overlay`) |
| GET | `/history/{id}` · `/history/{id}/original.jpg\|overlay.png\|thumb.jpg` | detalle y archivos |
| DELETE | `/history/{id}` | borrar |

El `image_id` vive en la memoria de cada instancia; si Cloud Run atiende otra instancia (404), la página vuelve a subir la imagen sola.

## Configuración

| Variable / build arg | Por defecto | Notas |
|---|---|---|
| `SAM3_VARIANT` (build arg) | `q4` | `q4`, `uint8`, `int8`, `fp32`. **`q4f16` y `fp16` fallan** en onnxruntime según el repo del modelo. |
| `SAM3_DEVICE` | `auto` | `auto`, `cpu`, `cuda` |
| `SAM3_MODEL_URI` | — | `gs://bucket/models/sam3-q4`: copia el modelo desde el bucket al arrancar. Sin ella, Hugging Face. |
| `SAM3_ENV` | `local` | `dev` / `prod`: nombre del archivo `predicciones_<env>.txt` |
| `PREDICTIONS_URI` | `<SAM3_DATA_DIR>/predictions` | carpeta o `gs://bucket/predictions` |
| `SAM3_HISTORY_URI` | `<SAM3_DATA_DIR>/history` | carpeta o `gs://bucket/history/dev` |
| `SAM3_DATA_DIR` | `/data` | carpeta local de datos |
| `SAM3_THREADS` | `0` | hilos de CPU (0 = todos) |
| `SAM3_IMAGE_CACHE` | `3` | imágenes codificadas en memoria (~110 MB c/u) |
| `BAKE_MODELS` (build arg) | `0` | `1` = meter el modelo de Hugging Face en la imagen |
| `ORT_PACKAGE` (build arg) | `onnxruntime-gpu[cuda,cudnn]==1.22.0` | CUDA 12 + cuDNN 9 vía pip. En local `onnxruntime==1.22.0`. |

## Limitaciones

- Solo RGB: la luz (atardecer, bruma, sobreexposición) cambia los tonos. Calibra los umbrales de tono con imágenes propias.
- Satelital: la calidad depende de la resolución. Con imágenes muy pequeñas o campos sin bordes visibles, SAM 3 no separa parcelas contiguas del mismo color.
- El "vigor" satelital es por color visible, no NDVI: con imágenes multiespectrales (banda NIR) se podría calcular NDVI real.
- Licencia de los pesos: **SAM License** de Meta (no Apache). Revísala antes de un uso comercial.
