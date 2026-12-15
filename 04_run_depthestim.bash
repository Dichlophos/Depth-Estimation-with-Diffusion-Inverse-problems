#!/usr/bin/env bash
# Шаг 4: Запуск скомпилированного бинарника DepthEstim с настройкой путей LibTorch (CUDA / ROCm / CPU).
# Зависимости: bash, собранный бинарник ./depthestim_runner/target/release/depthestim_runner.
#
# Использование:
#   ./04_run_depthestim.sh                    # по умолчанию: 15 шагов, ensemble=1, lr_latent=0.01, vae_ckpt=1
#   ./04_run_depthestim.sh 15 1 0.01 1        # полная модель с поблочным градиентным чекпоинтингом VAE
#   ./04_run_depthestim.sh 15 1 0.01 0        # быстрее, но без чекпоинтинга VAE (больше VRAM)
#   ./04_run_depthestim.sh 15 1 0.0 0         # быстрый режим Scale & Shift Only (lr_latent=0)

set -euo pipefail

NUM_STEPS="${1:-15}"
ENSEMBLE_SIZE="${2:-1}"
LR_LATENT="${3:-0.01}"
VAE_CKPT="${4:-1}"

TS_DIR="$(realpath "./marigold_ts")"
IO_DIR="$(realpath "./depthestim_io")"
BINARY="$(realpath "./depthestim_runner/target/release/depthestim_runner")"

if [[ ! -x "$BINARY" ]]; then
    echo "[Ошибка] Бинарник $BINARY не найден. Сначала выполните ./03_build_rust.sh"
    exit 1
fi

# Автоматически берем путь к libtorch/lib, с которым был собран бинарник (автономный кэш или системный PyTorch ROCm/CUDA)
if [[ -f "./depthestim_runner/.libtorch_lib_path" ]]; then
    LIBTORCH_LIB="$(cat "./depthestim_runner/.libtorch_lib_path")"
else
    LIBTORCH_LIB="$(realpath "./libtorch_cache/libtorch/lib")"
fi

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTORCH_JIT_USE_NVRTC=0

if [[ "$(uname -s)" == "Darwin" ]]; then
    export DYLD_LIBRARY_PATH="$LIBTORCH_LIB:${DYLD_LIBRARY_PATH:-}"
else
    export LD_LIBRARY_PATH="$LIBTORCH_LIB:${LD_LIBRARY_PATH:-}"
fi

exec "$BINARY" "$TS_DIR" "$IO_DIR" "$NUM_STEPS" "$ENSEMBLE_SIZE" "$LR_LATENT" "$VAE_CKPT"