# Full training & evaluation Docker image for bare-metal GPU hosts.
#
# Build from the repository root:
#   docker build -f examples/docker/posttrain.Dockerfile -t posttrain-base:latest .
#
# Installs Python 3.12 and builds both pinned environments (/opt/posttrain_envs/verl
# and /opt/posttrain_envs/base) from env_specs/ (requirements + verl/LLaMA-Factory patches).
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    CC=/usr/bin/gcc \
    CXX=/usr/bin/g++ \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        pkg-config \
        procps \
        python3 \
        software-properties-common \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/posttrain_build
COPY env_specs /opt/posttrain_build/env_specs
COPY tools/setup_envs.py /opt/posttrain_build/tools/setup_envs.py

RUN python3.12 /opt/posttrain_build/tools/setup_envs.py \
        --build all \
        --dest /opt/posttrain_envs \
        --method venv \
    && ln -s /opt/posttrain_envs/complete_posttrain_env /opt/posttrain_envs/verl \
    && ln -s /opt/posttrain_envs/base_posttrain_env /opt/posttrain_envs/base \
    && ln -s /opt/posttrain_envs/verl /opt/posttrain_env

WORKDIR /run/workspace
