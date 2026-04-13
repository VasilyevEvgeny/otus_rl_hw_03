FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    git \
    build-essential \
    python3 \
    python3-dev \
    swig \
    libgl1 \
    libglib2.0-0 \
    libxcb1 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /workspace/otus_rl_hw_03
ENV HOME=/workspace/otus_rl_hw_03

COPY project/ .
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

RUN uv sync

ENTRYPOINT ["/entrypoint.sh"]
CMD ["sleep", "infinity"]
