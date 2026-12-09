#!/usr/bin/env bash
# Шаг 3: Генерация минимального Cargo-проекта (default-features = false) и сборка depthestim_runner.
# Поддерживает два режима:
#   1. Автономный LibTorch 2.4.0 из ./libtorch_cache/libtorch (по умолчанию, после 01_install_libtorch.sh)
#   2. Прямая линковка к уже установленному Python PyTorch (AMD ROCm / HIP или NVIDIA CUDA):
#        ./03_build_rust.sh --use-pytorch
#
# Использование:
#   ./03_build_rust.sh                       # использует ./libtorch_cache/libtorch (или системный PyTorch, если кэша нет)
#   ./03_build_rust.sh --use-pytorch         # принудительно использует установленный Python PyTorch (LIBTORCH_USE_PYTORCH=1)
#   ./03_build_rust.sh ./depthestim.rs --use-pytorch

set -euo pipefail

DEPTHESTIM_RS="./depthestim.rs"
USE_PYTORCH=0

for arg in "$@"; do
    case "$arg" in
        --use-pytorch) USE_PYTORCH=1 ;;
        *.rs) DEPTHESTIM_RS="$arg" ;;
    esac
done

PROJECT_DIR="./depthestim_runner"
OS_NAME="$(uname -s)"

if [[ ! -f "$DEPTHESTIM_RS" ]]; then
    echo "[Ошибка] Файл $DEPTHESTIM_RS не найден. Поместите depthestim.rs в текущую папку."
    exit 1
fi

# Если кэш ./libtorch_cache/libtorch не существует, пробуем автоматически использовать системный PyTorch
if [[ "$USE_PYTORCH" -eq 0 && ! -d "./libtorch_cache/libtorch/lib" ]]; then
    if command -v python3 >/dev/null 2>&1 && python3 -c "import torch" >/dev/null 2>&1; then
        echo "[Info] Каталог ./libtorch_cache/libtorch не найден — переключаемся на системный PyTorch (--use-pytorch)."
        USE_PYTORCH=1
    else
        echo "[Ошибка] Не найден ни ./libtorch_cache/libtorch, ни установленный Python PyTorch."
        echo "Выполните ./01_install_libtorch.sh или установите PyTorch (например, с ROCm/CUDA)."
        exit 1
    fi
fi

unset RUSTFLAGS || true
unset LIBTORCH || true
unset LIBTORCH_USE_PYTORCH || true
unset LIBTORCH_BYPASS_VERSION_CHECK || true

if [[ "$USE_PYTORCH" -eq 1 ]]; then
    PY_INFO="$(python3 - << 'PYEOF'
import os, torch
ver = torch.__version__.split("+")[0].split(".")
mm = f"{ver[0]}.{ver[1]}"
tch_map = {"2.4": "0.17", "2.5": "0.18", "2.6": "0.19", "2.7": "0.20"}
tch_ver = tch_map.get(mm, "0.20")
lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
print(f"{tch_ver}|{lib_dir}|{torch.__version__}|{torch.version.hip or 'none'}")
PYEOF
)"
    IFS='|' read -r TCH_VERSION LIBTORCH_LIB TORCH_FULL_VER HIP_VER <<< "$PY_INFO"
    export LIBTORCH_USE_PYTORCH=1
    export LIBTORCH_BYPASS_VERSION_CHECK=1
    echo "[PyTorch] Версия: $TORCH_FULL_VER (HIP/ROCm: $HIP_VER) -> tch = \"$TCH_VERSION\""
    echo "[PyTorch] Каталог библиотек: $LIBTORCH_LIB"
else
    LIBTORCH_DIR="$(realpath "./libtorch_cache/libtorch")"
    LIBTORCH_LIB="$LIBTORCH_DIR/lib"
    TCH_VERSION="0.17"
    export LIBTORCH="$LIBTORCH_DIR"
    echo "[LibTorch] Используем автономный кэш: $LIBTORCH_DIR (tch = \"$TCH_VERSION\")"
fi

mkdir -p "$PROJECT_DIR/src"
cp "$DEPTHESTIM_RS" "$PROJECT_DIR/src/depthestim.rs"

# Сохраняем путь к библиотекам для скрипта 04_run_depthestim.sh
printf '%s\n' "$LIBTORCH_LIB" > "$PROJECT_DIR/.libtorch_lib_path"

cat << EOF > "$PROJECT_DIR/Cargo.toml"
[package]
name = "depthestim_runner"
version = "0.1.0"
edition = "2021"

[dependencies]
tch = { version = "$TCH_VERSION", default-features = false }
EOF

cat << 'EOF' > "$PROJECT_DIR/src/main.rs"
mod depthestim;

use std::collections::HashMap;
use std::time::Instant;
use tch::{Device, TchError, Tensor};
use depthestim::{DepthEstim, DepthEstimConfig};

#[cfg(target_os = "linux")]
extern "C" {
    #[link_name = "_ZN5torch3jit25setTensorExprFuserEnabledEb"]
    fn set_tensor_expr_fuser_enabled(val: bool);
}

fn load_tensor_map(path: &str, device: Device) -> Result<HashMap<String, Tensor>, TchError> {
    let pairs = Tensor::load_multi(path)?;
    Ok(pairs.into_iter().map(|(k, v)| (k, v.to_device(device))).collect())
}

fn main() -> Result<(), TchError> {
    #[cfg(target_os = "linux")]
    unsafe {
        set_tensor_expr_fuser_enabled(false);
    }

    let device = Device::cuda_if_available();
    println!(
        "[Rust DepthEstim] CUDA/ROCm: {}, cuDNN/MIOpen: {}, Устройство: {:?}",
        tch::Cuda::is_available(),
        tch::Cuda::cudnn_is_available(),
        device
    );

    let ts_dir = std::env::args().nth(1).unwrap_or_else(|| "./marigold_ts".to_string());
    let io_dir = std::env::args().nth(2).unwrap_or_else(|| "./depthestim_io".to_string());
    let num_steps: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(15);
    let ensemble_size: usize = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(1);
    let lr_latent: f64 = std::env::args().nth(5).and_then(|s| s.parse().ok()).unwrap_or(1e-2);

    let config = DepthEstimConfig {
        eta_ssim: 0.85,
        gamma_reg: 1e-2,
        lr_params: 1e-2,
        lr_latent,
        vae_scaling_factor: 0.18215,
        ensemble_batch_chunk: 1,
        device,
    };

    let backend = depthestim::TorchScriptBackend::load(
        &format!("{ts_dir}/vae_encoder.pt"),
        &format!("{ts_dir}/vae_decoder.pt"),
        &format!("{ts_dir}/unet.pt"),
        device,
    )?;
    let mut embed_map = load_tensor_map(&format!("{ts_dir}/empty_text_embed.pt"), device)?;
    let empty_text_embed = embed_map
        .remove("tensor")
        .expect("Отсутствует параметр 'tensor' в empty_text_embed.pt")
        .set_requires_grad(false);

    let mut model = DepthEstim::new(
        backend,
        depthestim::DdimScheduler::marigold_default(device),
        empty_text_embed,
        config,
    );

    let mut inputs = load_tensor_map(&format!("{io_dir}/inputs.pt"), device)?;
    let y1 = inputs.remove("y1").expect("Отсутствует y1");
    let y2 = inputs.remove("y2").expect("Отсутствует y2");
    let k1 = inputs.remove("k1").expect("Отсутствует k1");
    let k2 = inputs.remove("k2").expect("Отсутствует k2");
    let t_1_to_2 = inputs.remove("t_1_to_2").expect("Отсутствует t_1_to_2");

    println!("[Rust DepthEstim] Старт: shape={:?}, steps={num_steps}, ensemble={ensemble_size}, lr_latent={lr_latent}", y1.size());
    let t0 = Instant::now();

    let pred_depth = model.forward(&y1, &y2, &k1, &k2, &t_1_to_2, num_steps, ensemble_size, None)?;

    println!("[Rust DepthEstim] Завершено за {:.3} с. Выход: {:?}", t0.elapsed().as_secs_f64(), pred_depth.size());

    let out_path = format!("{io_dir}/pred_depth.pt");
    Tensor::save_multi(&[("pred_depth", &pred_depth.to_device(Device::Cpu))], &out_path)?;
    println!("[Rust DepthEstim] Карта глубины сохранена в {out_path}");
    Ok(())
}
EOF

echo "[Cargo] Сборка depthestim_runner (--release, default-features = false)..."
if [[ "$OS_NAME" == "Darwin" ]]; then
    export DYLD_LIBRARY_PATH="$LIBTORCH_LIB:${DYLD_LIBRARY_PATH:-}"
    (cd "$PROJECT_DIR" && cargo rustc --release --bin depthestim_runner -- -C "link-arg=-Wl,-rpath,$LIBTORCH_LIB")
else
    export LD_LIBRARY_PATH="$LIBTORCH_LIB:${LD_LIBRARY_PATH:-}"
    LINK_ARGS=(
        -C "link-arg=-Wl,--no-as-needed"
        -C "link-arg=-Wl,-rpath,$LIBTORCH_LIB"
        -C "link-arg=-L$LIBTORCH_LIB"
    )
    if [[ -f "$LIBTORCH_LIB/libtorch_hip.so" ]]; then
        echo "[Linker] Обнаружен AMD ROCm/HIP -> подключаем -ltorch_hip -lc10_hip"
        LINK_ARGS+=(-C "link-arg=-ltorch_hip" -C "link-arg=-lc10_hip")
    elif [[ -f "$LIBTORCH_LIB/libtorch_cuda.so" ]]; then
        echo "[Linker] Обнаружен NVIDIA CUDA -> подключаем -ltorch_cuda -lc10_cuda"
        LINK_ARGS+=(-C "link-arg=-ltorch_cuda" -C "link-arg=-lc10_cuda")
    fi
    LINK_ARGS+=(-C "link-arg=-ltorch_cpu" -C "link-arg=-lc10" -C "link-arg=-ltorch")

    # Флаги передаются через `cargo rustc` только целевому бинарнику (не proc-macro!)
    (cd "$PROJECT_DIR" && cargo rustc --release --bin depthestim_runner -- "${LINK_ARGS[@]}")
fi

echo "[OK] Бинарник собран: $PROJECT_DIR/target/release/depthestim_runner"