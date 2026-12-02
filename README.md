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

## Desplegar en Google Cloud Run con GPU (desde GitHub)

### 1. Subir a GitHub
Sube el contenido de esta carpeta (descomprimido) a un repositorio, con el `Dockerfile` en la raíz. Los modelos **no** van en el repo: se descargan durante el build.

### 2. Crear el servicio
Cloud Run → **Crear servicio** → *Implementar continuamente a partir de un repositorio* → **Cloud Build**:

| Campo | Valor |
|---|---|
| Tipo de compilación | **Dockerfile**, ruta `/Dockerfile` |
| Región | una con L4, p. ej. `europe-west1` o `us-central1` |
| Puerto del contenedor | **8080** (comando y argumentos vacíos) |
| Memoria / CPU | **16 GiB / 4 CPU** |
| GPU | **NVIDIA L4 × 1**, *Sin redundancia zonal* |
| Instancias mín / máx | **0 / 1** (0 = se apaga sin tráfico y no cobra GPU) |
| Concurrencia | 4 |
| Tiempo de espera de solicitud | 300 s |

> **Timeout de Cloud Build:** la imagen pesa ~4–5 GB (librerías CUDA + modelos). Si el build falla por tiempo, sube el timeout del activador a 30 min.

### 3. Historial persistente (bucket de Cloud Storage)
El contenedor de Cloud Run **no tiene disco persistente**: sin esto, el historial se borra cuando la instancia se apaga (la pestaña Historial lo avisa).

1. Crea un bucket en Cloud Storage (misma región que el servicio), p. ej. `san3-cultivos-historial`.
2. En el servicio → *Editar e implementar nueva revisión* → pestaña **Volúmenes** → *Agregar volumen* → tipo **Cloud Storage bucket** → elige el bucket.
3. En el contenedor → **Activaciones de volumen** → monta ese volumen en la ruta **`/data`**.
4. La cuenta de servicio del servicio necesita el rol **Storage Object User** sobre el bucket.

Si al guardar aparece un error de permisos, añade en el volumen las opciones de montaje `uid=1000` y `gid=1000` (el contenedor corre como usuario 1000).

### 4. Probar
Abre la URL del servicio: arriba debe decir **"Modelo q4 · GPU"**. Si dice CPU, revisa en *Registros* la línea `Providers disponibles: ...`.

### Costos y acceso
La L4 se cobra mientras la instancia está activa; con **mínimo 0 instancias** se apaga sin tráfico. La app **no tiene usuarios ni contraseña**: si la URL es pública, cualquiera puede usarla, ver y **borrar** el historial. Para uso personal, activa *Requerir autenticación* en Cloud Run.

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
| `SAM3_DATA_DIR` | `/data` | carpeta del historial |
| `SAM3_THREADS` | `0` | hilos de CPU (0 = todos) |
| `SAM3_IMAGE_CACHE` | `3` | imágenes codificadas en memoria (~110 MB c/u) |
| `ORT_PACKAGE` (build arg) | `onnxruntime-gpu[cuda,cudnn]==1.22.0` | CUDA 12 + cuDNN 9 vía pip. En local `onnxruntime==1.22.0`. |

## Limitaciones

- Solo RGB: la luz (atardecer, bruma, sobreexposición) cambia los tonos. Calibra los umbrales de tono con imágenes propias.
- Satelital: la calidad depende de la resolución. Con imágenes muy pequeñas o campos sin bordes visibles, SAM 3 no separa parcelas contiguas del mismo color.
- El "vigor" satelital es por color visible, no NDVI: con imágenes multiespectrales (banda NIR) se podría calcular NDVI real.
- Licencia de los pesos: **SAM License** de Meta (no Apache). Revísala antes de un uso comercial.
