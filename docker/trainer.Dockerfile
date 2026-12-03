FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    UV_SYSTEM_PYTHON=1 UV_NO_CACHE=1 YOLO_CONFIG_DIR=/tmp/ultralytics
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY docker/trainer-constraints.txt ./docker/trainer-constraints.txt
# Constrain dependency resolution to CUDA wheels compatible with Pascal (GTX 1080 Ti).
RUN uv pip install -r pyproject.toml --extra inference --extra synth \
    --index-url https://download.pytorch.org/whl/cu126 \
    --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match \
    --constraint docker/trainer-constraints.txt
COPY src ./src
COPY tools ./tools
CMD ["python", "tools/iterative_train.py", "--rounds", "1"]
