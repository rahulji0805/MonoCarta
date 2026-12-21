# CPU image with the ORB frontend and the demo recorder.
#
#   docker build -t monocarta .
#   docker run --rm -v $PWD/data:/app/data -v $PWD/runs:/app/runs monocarta \
#       apps/run_slam.py --config configs/tum_fr1_xyz.yaml --output runs/docker
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv sync --locked --no-default-groups
COPY apps apps
COPY configs configs

ENTRYPOINT ["uv", "run", "--no-sync", "python"]
