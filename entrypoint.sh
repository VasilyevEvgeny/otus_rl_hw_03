#!/bin/sh
set -e
cd /workspace/otus_rl_hw_03 && uv sync
exec "$@"
