FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS base
WORKDIR /app

FROM base AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d /uv /usr/local/bin/uv
# Compile the optional extension in the build stage only.
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
COPY native/ native/
RUN --mount=type=secret,id=ca_bundle,target=/etc/ssl/certs/ca-certificates.crt \
    uv sync --locked --extra native --no-dev --no-cache --no-python-downloads --system-certs
COPY aero/weights.py aero/weights.py
RUN --mount=type=secret,id=ca_bundle,target=/etc/ssl/certs/ca-certificates.crt \
    .venv/bin/python -m aero.weights

FROM base AS source
COPY aero/ aero/
COPY evaluation/ evaluation/
COPY results/latest/ results/latest/
# A checkout can use a private umask. Keep the source root-owned but readable.
RUN chmod -R a+rX aero evaluation results

FROM base AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 aero \
    && useradd --uid 10001 --gid aero --create-home aero \
    && install -d -o aero -g aero /data
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_THREAD_LIMIT=1 \
    AERO_ROOT=/data/library AERO_LEDGER=/data/spend.sqlite3 AERO_ENABLE_PAID=false
COPY --from=build /app/.venv .venv
COPY --from=build /app/.aero/models .aero/models
COPY --from=source /app/ /app/
USER 10001:10001
EXPOSE 8765
HEALTHCHECK --interval=15s --timeout=6s --start-period=30s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8765/health', timeout=5).close()"]
CMD ["uvicorn", "aero.api:app", "--host", "0.0.0.0", "--port", "8765", "--workers", "1"]
