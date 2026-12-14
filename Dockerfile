# NOT WHAT PROD RUNS. The live service (MAGNETS-collab on Render) is a native
# Python service built with `pip install -r requirements-api.txt` from a full
# checkout of the repo; render.yaml records its settings. Nothing builds this
# image and no test checks it. It is kept only as a starting point if the API
# ever moves to a container host.
#
# MAGNETS queue API: slim image with only the API + scheduling deps.
FROM python:3.12-slim

# Astropy/pandas build wheels are prebuilt for slim; no compiler needed.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DB_PATH=./data/queue.db

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy the pieces the API needs. The image leaves out utils/ and config.py,
# which prod's checkout has.
COPY api/ ./api/
COPY orchestrator/ ./orchestrator/
COPY core/ ./core/
COPY ref/ ./ref/
COPY web/ ./web/

# SQLite file + demo allocations live here; mount a persistent disk at /app/data.
RUN mkdir -p /app/data

EXPOSE 8000
# --workers 1: the service holds in-process state (queue mirror + dashboard
# cache + shared SQLite connection); it must run as a single process. See the
# single-process note in render.yaml.
CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
