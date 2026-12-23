#!/bin/bash
set -euo pipefail

# ── Config ────────────────────────────────────────────────────────────────────
AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:-926371223848}"
AWS_REGION="${AWS_REGION:-us-east-1}"
TAG="${TAG:-latest}"
ECR_REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

SERVICES=(chat)
REPO="whitelotus-ai"

# ── ECR Login ─────────────────────────────────────────────────────────────────
echo "Logging in to ECR..."
aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "$ECR_REGISTRY"

# ── Build & Push ──────────────────────────────────────────────────────────────
for SVC in "${SERVICES[@]}"; do
  FULL_TAG="${ECR_REGISTRY}/${REPO}:${SVC}-${TAG}"

  echo ""
  echo "▶ Building ${SVC}..."
  if [ "${SVC}" = "frontend" ]; then
    docker buildx build --platform linux/amd64 \
      --build-arg NEXT_PUBLIC_API_URL="${NEXT_PUBLIC_API_URL:-https://54.81.1.130.nip.io}" \
      --build-arg NEXT_PUBLIC_DOCS_URL="${NEXT_PUBLIC_DOCS_URL:-https://54.81.1.130.nip.io/docs}" \
      --build-arg NEXT_PUBLIC_TURNSTILE_SITE_KEY="${NEXT_PUBLIC_TURNSTILE_SITE_KEY:-}" \
      -f "frontend/Dockerfile" \
      -t "${FULL_TAG}" \
      --push \
      ./frontend
  elif [ "${SVC}" = "docs" ]; then
    docker buildx build --platform linux/amd64 \
      -f "docs/Dockerfile" \
      -t "${FULL_TAG}" \
      --push \
      ./docs
  else
    docker buildx build --platform linux/amd64 \
      --build-arg APP_DIR="${SVC}" \
      -f "${SVC}/Dockerfile" \
      -t "${FULL_TAG}" \
      --push \
      .
  fi

  echo "✓ ${FULL_TAG}"
done

echo ""
echo "All images pushed to ECR."
