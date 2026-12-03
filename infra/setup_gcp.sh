#!/usr/bin/env bash
# Configuración única de Google Cloud para el CI/CD (ejecutar en Cloud Shell).
#   bash infra/setup_gcp.sh
# Es idempotente: se puede volver a correr sin romper nada.
#
# Crea:
#   - bucket  gs://<proyecto>-san3   (models/, test-data/, predictions/, history/)
#   - Artifact Registry  <región>-docker.pkg.dev/<proyecto>/san3
#   - cuentas de servicio  san3-deployer (la usa GitHub Actions) y san3-runtime (la usa Cloud Run)
#   - Workload Identity Federation: GitHub entra sin llaves JSON, solo desde el repo indicado
#   - sube el modelo SAM 3 q4 (Hugging Face -> bucket)
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${REGION:-europe-west1}"
GITHUB_REPO="${GITHUB_REPO:-NickyDark1/San3_cultivos}"
BUCKET="${BUCKET:-${PROJECT_ID}-san3}"
AR_REPO="${AR_REPO:-san3}"
VARIANT="${VARIANT:-q4}"
MODEL_PATH="models/sam3-${VARIANT}"
POOL=github
PROVIDER=github-oidc
DEPLOYER=san3-deployer
RUNTIME=san3-runtime

[ -n "$PROJECT_ID" ] || { echo "Define el proyecto: gcloud config set project <ID>"; exit 1; }
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
DEPLOYER_SA="${DEPLOYER}@${PROJECT_ID}.iam.gserviceaccount.com"
RUNTIME_SA="${RUNTIME}@${PROJECT_ID}.iam.gserviceaccount.com"
echo "== Proyecto $PROJECT_ID ($PROJECT_NUMBER) · región $REGION · repo $GITHUB_REPO · bucket gs://$BUCKET"

echo "== 1/7 Activando APIs"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com iam.googleapis.com \
  iamcredentials.googleapis.com sts.googleapis.com storage.googleapis.com --project "$PROJECT_ID"

echo "== 2/7 Bucket"
if ! gcloud storage buckets describe "gs://$BUCKET" --project "$PROJECT_ID" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://$BUCKET" --project "$PROJECT_ID" --location "$REGION" \
    --uniform-bucket-level-access --public-access-prevention
fi

echo "== 3/7 Artifact Registry"
if ! gcloud artifacts repositories describe "$AR_REPO" --location "$REGION" --project "$PROJECT_ID" >/dev/null 2>&1; then
  gcloud artifacts repositories create "$AR_REPO" --repository-format docker --location "$REGION" \
    --project "$PROJECT_ID" --description "Imágenes de SAM 3 Cultivos"
fi

echo "== 4/7 Cuentas de servicio y permisos"
for sa in "$DEPLOYER:GitHub Actions (tests y despliegue)" "$RUNTIME:Cloud Run SAM 3 (lee modelo, escribe predicciones)"; do
  name="${sa%%:*}"; desc="${sa#*:}"
  gcloud iam service-accounts describe "${name}@${PROJECT_ID}.iam.gserviceaccount.com" --project "$PROJECT_ID" >/dev/null 2>&1 \
    || gcloud iam service-accounts create "$name" --display-name "$desc" --project "$PROJECT_ID"
done
sleep 5
# deployer: desplegar Cloud Run, subir imágenes, leer modelo/datos de prueba, actuar como runtime
gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:$DEPLOYER_SA" \
  --role roles/run.admin --condition None --quiet >/dev/null
gcloud artifacts repositories add-iam-policy-binding "$AR_REPO" --location "$REGION" --project "$PROJECT_ID" \
  --member "serviceAccount:$DEPLOYER_SA" --role roles/artifactregistry.writer --quiet >/dev/null
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member "serviceAccount:$DEPLOYER_SA" \
  --role roles/storage.objectViewer --quiet >/dev/null
gcloud iam service-accounts add-iam-policy-binding "$RUNTIME_SA" --project "$PROJECT_ID" \
  --member "serviceAccount:$DEPLOYER_SA" --role roles/iam.serviceAccountUser --quiet >/dev/null
# runtime: leer modelo y escribir predicciones/historial (compose necesita crear, leer y borrar)
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member "serviceAccount:$RUNTIME_SA" \
  --role roles/storage.objectUser --quiet >/dev/null

echo "== 5/7 Workload Identity Federation (GitHub -> GCP sin llaves)"
gcloud iam workload-identity-pools describe "$POOL" --location global --project "$PROJECT_ID" >/dev/null 2>&1 \
  || gcloud iam workload-identity-pools create "$POOL" --location global --project "$PROJECT_ID" \
       --display-name "GitHub Actions"
gcloud iam workload-identity-pools providers describe "$PROVIDER" --workload-identity-pool "$POOL" \
  --location global --project "$PROJECT_ID" >/dev/null 2>&1 \
  || gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" --workload-identity-pool "$POOL" \
       --location global --project "$PROJECT_ID" --display-name "GitHub OIDC" \
       --issuer-uri "https://token.actions.githubusercontent.com" \
       --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
       --attribute-condition "assertion.repository=='${GITHUB_REPO}'"
gcloud iam service-accounts add-iam-policy-binding "$DEPLOYER_SA" --project "$PROJECT_ID" \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/attribute.repository/${GITHUB_REPO}" \
  --quiet >/dev/null

echo "== 6/7 Modelo SAM 3 ($VARIANT) -> gs://$BUCKET/$MODEL_PATH"
if gcloud storage ls "gs://$BUCKET/$MODEL_PATH/tokenizer.json" >/dev/null 2>&1; then
  echo "   ya está en el bucket"
else
  TMP=$(mktemp -d)
  # entorno virtual temporal: no toca los paquetes de Python del usuario
  python3 -m venv "$TMP/venv"
  VPY="$TMP/venv/bin/python"; [ -x "$VPY" ] || VPY="$TMP/venv/Scripts/python.exe"
  "$VPY" -m pip install --quiet "huggingface_hub==0.27.1"
  "$VPY" - "$TMP" "$VARIANT" <<'PY'
import sys
from huggingface_hub import snapshot_download
dest, v = sys.argv[1], sys.argv[2]
sfx = "" if v == "fp32" else f"_{v}"
snapshot_download("tepirale/sam3-ONNX", local_dir=dest,
    allow_patterns=[f"onnx/{c}{sfx}.onnx*" for c in ("vision_encoder", "text_encoder", "prompt_decoder")] + ["*.json"])
PY
  rm -rf "$TMP/.cache" "$TMP/venv"
  gcloud storage cp -r "$TMP/onnx" "$TMP"/*.json "gs://$BUCKET/$MODEL_PATH/"
  rm -rf "$TMP"
fi
gcloud storage ls -l -r "gs://$BUCKET/$MODEL_PATH/" | tail -n 12

echo "== 7/7 Datos de prueba"
if gcloud storage ls "gs://$BUCKET/test-data/expected_metrics.json" >/dev/null 2>&1; then
  gcloud storage ls "gs://$BUCKET/test-data/"
else
  echo "   FALTAN: sube la carpeta datos_bucket/test-data a gs://$BUCKET/test-data/"
  echo "   (consola de Cloud Storage → bucket → Subir carpeta, o en Cloud Shell: gcloud storage cp -r test-data gs://$BUCKET/)"
fi

cat <<OUT

================================================================================
Listo. Crea estas VARIABLES en GitHub: ${GITHUB_REPO} → Settings → Secrets and variables
→ Actions → pestaña "Variables" → New repository variable  (no son secretos):

  GCP_PROJECT_ID    = ${PROJECT_ID}
  GCP_REGION        = ${REGION}
  GCP_BUCKET        = ${BUCKET}
  GCP_AR_REPO       = ${AR_REPO}
  GCP_DEPLOYER_SA   = ${DEPLOYER_SA}
  GCP_RUNTIME_SA    = ${RUNTIME_SA}
  GCP_WIF_PROVIDER  = projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/providers/${PROVIDER}

Opcional: CLOUD_RUN_GPU = 0 en el entorno "dev" si no tienes cuota para dos GPU L4.
Predicciones: gs://${BUCKET}/predictions/predicciones_dev.txt y predicciones_prod.txt
================================================================================
OUT
