FROM nvidia/cuda:12.4.1-base-ubuntu22.04
# Small compatibility image, not a VeRL/LLaMA-Factory training environment.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
