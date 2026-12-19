FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY web/package*.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim-bookworm AS build
WORKDIR /app
RUN python -m pip install --no-cache-dir uv==0.9.11
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-install-project
COPY LICENSE NOTICE README.md assets.sha256 hatch_build.py ./
COPY src/ src/
COPY examples/ examples/
COPY --from=web /web/dist/ web/dist/
RUN sha256sum -c assets.sha256 && uv sync --locked --no-dev --no-editable

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/* && useradd -m -u 10001 audiogrep
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
    NUMBA_CACHE_DIR=/home/audiogrep/.cache/numba
USER audiogrep
WORKDIR /home/audiogrep
ENTRYPOINT ["audiogrep-studio"]
CMD ["--help"]
