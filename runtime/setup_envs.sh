#!/usr/bin/env bash
set -euo pipefail

source /home/dataset-assist-0/DyQ/runtime/common.env
mkdir -p "$OPENPI_SERVER_ENV" "$DYQ_ROOT/envs" "$DYQ_ROOT/data/libero"

cd "$OPENPI_REPO"
uv sync --frozen --no-dev

if [[ ! -x "$LIBERO_CLIENT_ENV/bin/python" ]]; then
  uv venv --python 3.8 "$LIBERO_CLIENT_ENV"
fi

uv pip sync \
  --python "$LIBERO_CLIENT_ENV/bin/python" \
  "$OPENPI_REPO/examples/libero/requirements.txt" \
  "$OPENPI_REPO/third_party/libero/requirements.txt" \
  --extra-index-url https://download.pytorch.org/whl/cu113 \
  --index-strategy=unsafe-best-match

uv pip install \
  --python "$LIBERO_CLIENT_ENV/bin/python" \
  -e "$OPENPI_REPO/packages/openpi-client" \
  -e "$OPENPI_REPO/third_party/libero"

echo "ENV_SETUP_OK server=$OPENPI_SERVER_ENV client=$LIBERO_CLIENT_ENV"

