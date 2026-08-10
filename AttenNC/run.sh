#!/usr/bin/env bash

set -Eeuo pipefail

# 无论从哪个目录调用，都在项目根目录中运行程序，确保模型和结果的相对路径正确。
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 可通过环境变量覆盖 Python 解释器，例如：PYTHON_BIN=/path/to/python bash run.sh
PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    printf '错误：找不到 Python 解释器：%s\n' "$PYTHON_BIN" >&2
    exit 127
fi

export PYTHONUNBUFFERED=1
exec "$PYTHON_BIN" -u coding_pytorch.py "$@"
