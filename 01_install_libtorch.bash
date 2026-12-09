#!/usr/bin/env bash
# Шаг 1: Скачивание и распаковка C++ библиотеки LibTorch 2.4.0 (совместимой с tch = "0.17").
# Зависимости: bash, curl, unzip.
#
# Использование:
#   ./01_install_libtorch.sh         # автоопределение CUDA / CPU
#   ./01_install_libtorch.sh --cpu   # принудительно CPU-версия

set -euo pipefail

CACHE_DIR="./libtorch_cache"
FORCE_CPU="${1:-}"
OS_NAME="$(uname -s)"

mkdir -p "$CACHE_DIR"

if [[ "$OS_NAME" == "Darwin" ]]; then
    URL="https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.4.0.zip"
    MARKER="$CACHE_DIR/libtorch/lib/libtorch_cpu.dylib"
elif [[ "$FORCE_CPU" != "--cpu" ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    URL="https://download.pytorch.org/libtorch/cu121/libtorch-cxx11-abi-shared-with-deps-2.4.0%2Bcu121.zip"
    MARKER="$CACHE_DIR/libtorch/lib/libtorch_cuda.so"
else
    URL="https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.4.0%2Bcpu.zip"
    MARKER="$CACHE_DIR/libtorch/lib/libtorch_cpu.so"
fi

if [[ -f "$MARKER" ]]; then
    echo "[OK] LibTorch 2.4.0 уже установлен в $CACHE_DIR/libtorch"
else
    ZIP_PATH="$CACHE_DIR/libtorch.zip"
    echo "[1/2] Скачивание $URL ..."
    curl -L --progress-bar -o "$ZIP_PATH" "$URL"

    echo "[2/2] Распаковка архива в $CACHE_DIR ..."
    unzip -q -o "$ZIP_PATH" -d "$CACHE_DIR"
    rm -f "$ZIP_PATH"
    echo "[OK] LibTorch установлен: $(realpath "$CACHE_DIR/libtorch")"
fi

# Починка симлинка libnvrtc-builtins.so.12.1 на Linux (в архиве cu121 файл идет с хэш-суффиксом)
if [[ "$OS_NAME" == "Linux" && -d "$CACHE_DIR/libtorch/lib" ]]; then
    LIB_DIR="$CACHE_DIR/libtorch/lib"
    if [[ ! -e "$LIB_DIR/libnvrtc-builtins.so.12.1" ]]; then
        FOUND_NVRTC="$(find "$LIB_DIR" -maxdepth 1 -name 'libnvrtc-builtins*.so*' | head -n 1 || true)"
        if [[ -n "$FOUND_NVRTC" ]]; then
            ln -sf "$(basename "$FOUND_NVRTC")" "$LIB_DIR/libnvrtc-builtins.so.12.1"
            echo "[OK] Создан симлинк libnvrtc-builtins.so.12.1 -> $(basename "$FOUND_NVRTC")"
        fi
    fi
fi