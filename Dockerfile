FROM python:3.12.11-slim-bookworm AS api
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY tune ./tune

FROM api AS model
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY requirements-models.txt ./
RUN pip install --no-cache-dir --index-url "$TORCH_INDEX" torch==2.10.0 torchvision==0.25.0 \
    && pip install --no-cache-dir -r requirements-models.txt
ENV HOME=/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2

FROM node:22.20.0-bookworm-slim AS web
WORKDIR /app
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM caddy:2.10.0-alpine AS gateway
COPY deploy/Caddyfile /etc/caddy/Caddyfile
COPY --from=web /app/dist /srv
