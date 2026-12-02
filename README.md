# SAM 3 · Cultivos (FastAPI + ONNX · GPU o CPU)

Analiza fotos de cultivos y dice si la vegetación está **saludable**, **estresada** o si el terreno está **árido**.

1. **SAM 3** (`tepirale/sam3-ONNX`, variante `q4`) separa *vegetación* y *suelo* usando prompts de texto.
2. **El color de cada píxel** de vegetación decide su estado:

| Píxel dentro de una planta | Clase |
|---|---|
| Tono ≥ 60° (verde) | 🟩 sana |
| Tono 40°–60° (amarillo) | 🟨 estresada (amarilleo) |
| Tono < 40° y **color parecido al suelo de esa foto** | 🟫 tierra entre hojas → cuenta como suelo |
| Tono < 40° y **no** parecido al suelo | 🟨 estresada (hoja seca) |
| Muy oscuro o gris | ignorado (sombra) |

El "parecido al suelo" se aprende en cada foto con los píxeles que SAM 3 marcó como suelo (distancia de Mahalanobis en cromaticidad, insensible al brillo). Así la tierra que asoma entre las hojas no se cuenta como planta estresada.

3. **Veredicto** según el % de vegetación sana: ≥ 70% saludable · 40–70% estrés moderado · < 40% estrés severo · mucho suelo y poca vegetación → árido.

Las máscaras de SAM 3 se guardan en caché: mover los sliders de **Calibración** en la página solo recalcula el color (casi instantáneo).

La app **detecta la GPU sola**: si `onnxruntime` ve CUDA usa la GPU, si no usa CPU. `GET /health` indica cuál está usando (`"device": "cuda"` o `"cpu"`).

---

## Desplegar en Google Cloud Run con GPU (desde GitHub)

### 1. Subir a GitHub
Sube el contenido de esta carpeta a un repositorio (con el `Dockerfile` en la raíz). Los modelos **no** van en el repo: se descargan durante el build.

### 2. Crear el servicio
Cloud Run → **Crear servicio** → *Implementar continuamente a partir de un repositorio* → **Cloud Build**:

| Campo | Valor |
|---|---|
| Repositorio / rama | el tuyo / `main` |
| Tipo de compilación | **Dockerfile**, ruta `/Dockerfile` |
| Región | una con L4, p. ej. `europe-west1` o `us-central1` |
| Puerto del contenedor | **8080** |
| Memoria / CPU | **16 GiB / 4 CPU** |
| GPU | **NVIDIA L4 × 1**, *Sin redundancia zonal* |
| Facturación | basada en instancias (obligatoria con GPU) |
| Instancias mín / máx | **0 / 1** (0 = se apaga sin tráfico y no cobra GPU) |
| Concurrencia | 4 |
| Tiempo de espera de solicitud | 300 s |
| Autenticación | *Permitir sin autenticación* solo si quieres la página pública |

> **Timeout de Cloud Build:** la imagen pesa ~4–5 GB (librerías CUDA + modelos). Si el build falla por tiempo, sube el timeout del activador (trigger) a 30 min.

### 3. Probar
Abre la URL del servicio. Arriba debe decir **"Modelo q4 listo · GPU"**. Si dice CPU, revisa en *Registros* la línea `Providers disponibles: ...`.

El primer arranque en frío tarda en bajar la imagen y cargar los modelos (~1 min). Después cada foto debería tardar segundos.

### Costos
La L4 se cobra mientras la instancia está activa. Con **mínimo 0 instancias** se apaga tras unos minutos sin tráfico. Revisa la calculadora antes de dejarlo público.

---

## Ejecutar en local (CPU)

```powershell
docker compose up --build
```

Abre http://localhost:8000. Usa `onnxruntime` de CPU (imagen liviana) y guarda los modelos en el volumen `sam3-models`.

> En CPU es **lento**: ~3 min por foto para el vision encoder y ~10–20 s por prompt (medido con 7 núcleos). Sirve para desarrollo, no para uso real.

---

## API

| Método | Ruta | Uso |
|---|---|---|
| GET | `/health` | estado, variante y dispositivo (`cuda`/`cpu`) |
| POST | `/images` | subir imagen (multipart `file`) → `image_id` (corre el vision encoder) |
| POST | `/analyze/crops` | `{image_id, threshold?, hue_healthy?, soil_similarity?, vegetation_prompts?, soil_prompts?}` → veredicto, % de cobertura y máscara de colores |
| POST | `/segment` | `{image_id, prompts: [...], threshold?}` → segmentación libre por texto |

El `image_id` vive en la memoria de cada instancia. Si Cloud Run atiende otra instancia y responde 404, la página vuelve a subir la imagen sola.

## Configuración

| Variable / build arg | Valor por defecto | Notas |
|---|---|---|
| `SAM3_VARIANT` (build arg) | `q4` | `q4`, `uint8`, `int8`, `fp32`. **`q4f16` y `fp16` fallan** en onnxruntime según el propio repo del modelo. Se fija al construir la imagen. |
| `SAM3_DEVICE` | `auto` | `auto`, `cpu`, `cuda` |
| `SAM3_THREADS` | `0` | hilos de CPU (0 = todos) |
| `SAM3_IMAGE_CACHE` | `3` | imágenes codificadas en memoria (~110 MB c/u) |
| `ORT_PACKAGE` (build arg) | `onnxruntime-gpu[cuda,cudnn]==1.22.0` | CUDA 12 + cuDNN 9 vía pip. En local se usa `onnxruntime==1.22.0`. |

## Limitaciones

- El análisis usa solo RGB: la luz (atardecer, sobreexposición, bruma) cambia los tonos. Calibra `hue_healthy` (60° por defecto) con fotos propias de plantas que sepas sanas y secas.
- Una hoja seca muy parecida en color a la tierra puede contarse como tierra; sube o baja `soil_similarity` (4 por defecto) según tus fotos.
- Funciona mejor con fotos a nivel de campo o desde dron a baja altura.
- Licencia de los pesos: **SAM License** de Meta (no Apache). Revísala antes de un uso comercial.
