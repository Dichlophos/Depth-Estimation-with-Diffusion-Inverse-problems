"""
Ячейки 3 и 4 для Google Colab (с минимальными зависимостями `default-features = false` и защитой от SIGSEGV в proc-macro):
- Пункт 3: Экспорт подмодулей Marigold (`vae_encoder.pt`, `vae_decoder.pt`, `unet.pt`) в TorchScript
  под заданное разрешение (`--resolution HxW` или `--height H --width W`) и сериализация входных тензоров стереопары в `.pt`.
- Пункт 4: Сборка с `tch = { version = "...", default-features = false }` (всего ~12 легких крейтов вместо ~85).
  Сначала пытается прилинковаться к системному PyTorch в Colab, а если версия PyTorch в Colab новее всех опубликованных
  на crates.io релизов `tch` (например, PyTorch 2.8/2.9/2.10), автоматически использует совместимый CUDA LibTorch 2.4.0+cu121
  в `./libtorch_cache/libtorch` с передачей флагов линковки через `cargo rustc --release --bin depthestim_runner -- ...`
  (без глобального `RUSTFLAGS`, что исключает `SIGSEGV` на `zerocopy-derive`).
"""

import argparse
import gc
import os
import sys
import shutil
import zipfile
import warnings
import urllib.request
import subprocess
from pathlib import Path
import torch
import torch.nn as nn
from diffusers import MarigoldDepthPipeline

# Подавляем информационные FutureWarning о депрекации torch.jit в PyTorch 2.6+
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module=r"torch\.jit\..*",
)


def parse_resolution(resolution: str | tuple[int, int]) -> tuple[int, int]:
    """
    Разбирает и проверяет разрешение графа вычислений `(H, W)`.
    Принимает строку вида `"216x384"` / `"384,512"` или кортеж `(h, w)`.
    """
    if isinstance(resolution, tuple):
        if len(resolution) != 2:
            raise ValueError(f"Ожидался кортеж (height, width), получено: {resolution}")
        h, w = int(resolution[0]), int(resolution[1])
    elif isinstance(resolution, str):
        cleaned = resolution.lower().strip().replace("×", "x").replace(",", "x")
        parts = [p.strip() for p in cleaned.split("x") if p.strip()]
        if len(parts) != 2:
            raise ValueError(
                f"Некорректный формат разрешения '{resolution}'. Используйте формат HxW, например: 216x384 или 384x512."
            )
        h, w = int(parts[0]), int(parts[1])
    else:
        raise TypeError(f"Неподдерживаемый тип resolution: {type(resolution).__name__}")

    if h <= 0 or w <= 0:
        raise ValueError(f"Высота и ширина должны быть положительными, получено: {h}x{w}")
    if h % 8 != 0 or w % 8 != 0:
        raise ValueError(
            f"Разрешение {h}x{w} должно быть кратно 8 по обеим сторонам (требование VAE Marigold)."
        )
    return h, w


def free_colab_vram() -> None:
    """
    Принудительно освобождает всю видеопамять в родительском процессе Python (Jupyter kernel),
    чтобы дочернему процессу `depthestim_runner` на Rust были доступны все ~14.5 ГБ VRAM карты Tesla T4.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


# ==============================================================================
# ПУНКТ 3: Экспорт подмодулей Marigold и сохранение тензоров без лишних зависимостей
# ==============================================================================

class VaeEncoderWrapper(nn.Module):
    """Обертка энкодера VAE, возвращающая моду латентного распределения (без умножения на scaling_factor)."""
    def __init__(self, vae: nn.Module):
        super().__init__()
        self.vae = vae

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.vae.encode(rgb).latent_dist.mode()


class VaeDecoderWrapper(nn.Module):
    """Обертка декодера VAE, возвращающая декодированный тензор `.sample`."""
    def __init__(self, vae: nn.Module):
        super().__init__()
        self.vae = vae

    def forward(self, z_scaled: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(z_scaled, return_dict=False)[0]


class ResnetNoTembWrapper(nn.Module):
    """Обертка для ResnetBlock2D, явно передающая temb=None (как в AutoencoderKL Decoder)."""
    def __init__(self, resnet: nn.Module):
        super().__init__()
        self.resnet = resnet

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resnet(x, None)


class SequentialModulesWrapper(nn.Module):
    """Обертка для трассировки отдельного блока/сегмента декодера VAE."""
    def __init__(self, modules: list[nn.Module]):
        super().__init__()
        self.mods = nn.ModuleList(modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for m in self.mods:
            x = m(x)
        return x


def partition_weighted_stages(
    atomic_stages: list[tuple[list[nn.Module], int]],
    num_blocks: int,
) -> list[list[nn.Module]]:
    """
    Оптимально (через ДП) разбивает последовательность элементарных модулей декодера VAE
    на ровно `num_blocks` непустых смежных блоков, минимизируя максимальный вес активаций
    одного блока (задача о разбиении маляров).
    """
    m = len(atomic_stages)
    if num_blocks < 1:
        raise ValueError(f"vae_num_blocks должно быть >= 1, получено: {num_blocks}")
    if num_blocks > m:
        print(f"[VAE Blocks] Запрошено {num_blocks} блоков, но в декодере {m} элементарных узлов — используем {m}.")
        num_blocks = m

    weights = [w for _, w in atomic_stages]
    prefix = [0]
    for w in weights:
        prefix.append(prefix[-1] + w)

    inf = float("inf")
    dp = [[inf] * (m + 1) for _ in range(num_blocks + 1)]
    split = [[0] * (m + 1) for _ in range(num_blocks + 1)]

    for j in range(1, m + 1):
        dp[1][j] = prefix[j]

    for k in range(2, num_blocks + 1):
        for j in range(k, m + 1):
            best_cost = inf
            best_p = k - 1
            for p in range(k - 1, j):
                cost = max(dp[k - 1][p], prefix[j] - prefix[p])
                if cost <= best_cost:
                    best_cost = cost
                    best_p = p
            dp[k][j] = best_cost
            split[k][j] = best_p

    ranges: list[tuple[int, int]] = []
    cur_j = m
    for k in range(num_blocks, 0, -1):
        prev_p = split[k][cur_j] if k > 1 else 0
        ranges.append((prev_p, cur_j))
        cur_j = prev_p
    ranges.reverse()

    grouped: list[list[nn.Module]] = []
    for start, end in ranges:
        mods: list[nn.Module] = []
        for idx in range(start, end):
            mods.extend(atomic_stages[idx][0])
        grouped.append(mods)
    return grouped


@torch.no_grad()
def export_vae_decoder_blocks(
    vae: nn.Module,
    dummy_z: torch.Tensor,
    blocks_dir: Path,
    num_blocks: int = 8,
) -> int:
    """
    Разбивает декодер AutoencoderKL на `num_blocks` последовательных TorchScript-блоков
    (от 1 до 17 для Marigold), сбалансированных по объёму промежуточных активаций,
    для поблочного градиентного чекпоинтинга (аналог `vae.enable_gradient_checkpointing()` в `diffusers`).
    """
    if blocks_dir.exists():
        shutil.rmtree(blocks_dir)
    blocks_dir.mkdir(parents=True, exist_ok=True)

    dec = vae.decoder
    scale = 1  # относительный масштаб разрешения: 1 -> H/8, 2 -> H/4, 4 -> H/2, 8 -> H
    atomic_stages: list[tuple[list[nn.Module], int]] = [
        ([vae.post_quant_conv, dec.conv_in, dec.mid_block], scale * scale * 512)
    ]

    for up_block in dec.up_blocks:
        for resnet in up_block.resnets:
            ch = int(getattr(resnet, "in_channels", 128)) + int(getattr(resnet, "out_channels", 128))
            atomic_stages.append(([ResnetNoTembWrapper(resnet)], scale * scale * ch))
        upsamplers = getattr(up_block, "upsamplers", None)
        if upsamplers is not None:
            for up in upsamplers:
                scale *= 2
                ch = int(getattr(up, "channels", 256))
                atomic_stages.append(([up], scale * scale * ch))

    atomic_stages.append(([dec.conv_norm_out, dec.conv_act, dec.conv_out], scale * scale * 128))

    stages = partition_weighted_stages(atomic_stages, num_blocks=num_blocks)

    cur_x = dummy_z
    for i, mods in enumerate(stages):
        traced = torch.jit.trace(SequentialModulesWrapper(mods), cur_x, check_trace=False)
        traced.save(str(blocks_dir / f"block_{i:02d}.pt"))
        cur_x = traced(cur_x)
        del traced
    (blocks_dir / "complete.txt").write_text(str(len(stages)), encoding="utf-8")
    return len(stages)


class UnetWrapper(nn.Module):
    """Обертка U-Net, принимающая позиционные тензоры `(unet_input, t, encoder_hidden_states)`."""
    def __init__(self, unet: nn.Module):
        super().__init__()
        self.unet = unet

    def forward(
        self,
        unet_input: torch.Tensor,
        t: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.unet(
            unet_input,
            t,
            encoder_hidden_states=encoder_hidden_states,
            return_dict=False,
        )[0]


class TensorBundleModule(nn.Module):
    """
    Контейнер для сохранения произвольного словаря тензоров стандартными средствами `torch`
    (без внешней зависимости `safetensors`), совместимый с `tch::Tensor::load_multi`.
    """
    def __init__(self, tensors: dict[str, torch.Tensor]):
        super().__init__()
        for name, t in tensors.items():
            setattr(self, name, nn.Parameter(t.detach().cpu().contiguous(), requires_grad=False))


def save_tensors_for_tch(tensors: dict[str, torch.Tensor], path: Path) -> None:
    """Сохраняет словарь тензоров в один файл `.pt`, читаемый через `tch::Tensor::load_multi`."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        container = torch.jit.script(TensorBundleModule(tensors))
        container.save(str(path))


def load_tensors_from_tch(path: Path) -> dict[str, torch.Tensor]:
    """Читает словарь тензоров, сохраненный из Rust через `tch::Tensor::save_multi`."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        loaded = torch.jit.load(str(path), map_location="cpu")
        return dict(loaded.named_parameters()) or dict(loaded.named_buffers())


@torch.no_grad()
def export_marigold_to_torchscript(
    model_id: str = "prs-eth/marigold-depth-v1-0",
    export_dir: str = "./marigold_ts",
    h: int = 384,
    w: int = 512,
    device: str = "cuda",
    resolution: str | tuple[int, int] | None = None,
    vae_num_blocks: int = 8,
    force_export: bool = False,
) -> Path:
    if resolution is not None:
        h, w = parse_resolution(resolution)
    else:
        h, w = parse_resolution((h, w))

    out_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    embed_pt_path = out_dir / "empty_text_embed.pt"
    res_marker_path = out_dir / "traced_resolution.txt"
    target_res_tag = f"{h}x{w}"
    required_files = ["empty_text_embed.pt", "vae_encoder.pt", "vae_decoder.pt", "vae_decoder_blocks/complete.txt", "unet.pt"]

    blocks_complete_path = out_dir / "vae_decoder_blocks" / "complete.txt"
    cached_res = res_marker_path.read_text(encoding="utf-8").strip() if res_marker_path.exists() else None
    cached_blocks = blocks_complete_path.read_text(encoding="utf-8").strip() if blocks_complete_path.exists() else None
    target_blocks_tag = str(min(max(int(vae_num_blocks), 1), 17))

    if (
        not force_export
        and all((out_dir / f).exists() for f in required_files)
        and cached_res == target_res_tag
        and cached_blocks == target_blocks_tag
    ):
        try:
            old_tensors = load_tensors_from_tch(embed_pt_path)
            if "tensor" in old_tensors:
                save_tensors_for_tch({"tensor": old_tensors["tensor"]}, embed_pt_path)
        except Exception:
            pass
        free_colab_vram()
        print(
            f"[TorchScript] Все модели уже скомпилированы под {target_res_tag} в {out_dir.resolve()}, пропускаем экспорт."
        )
        return out_dir

    if cached_res is not None and cached_res != target_res_tag:
        print(f"[TorchScript] Разрешение изменилось ({cached_res} -> {target_res_tag}), перекомпилируем граф...")

    print(f"[1/5] Загрузка пайплайна {model_id} на {device} (разрешение графа: {target_res_tag})...")
    pipe = MarigoldDepthPipeline.from_pretrained(model_id).to(device)
    vae = pipe.vae.eval()
    unet = pipe.unet.eval()

    for p in vae.parameters():
        p.requires_grad_(False)
    for p in unet.parameters():
        p.requires_grad_(False)

    if hasattr(pipe, "empty_text_embed") and pipe.empty_text_embed is not None:
        empty_text_embed = pipe.empty_text_embed.to(device=device, dtype=torch.float32)
    else:
        prompt_tokens = pipe.tokenizer(
            "",
            padding="do_not_pad",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        empty_text_embed = pipe.text_encoder(prompt_tokens)[0].to(dtype=torch.float32)

    save_tensors_for_tch({"tensor": empty_text_embed}, embed_pt_path)
    print(f"  -> Сохранен empty_text_embed.pt {tuple(empty_text_embed.shape)}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)

        print(f"[2/5] Трассировка VaeEncoder ({h}x{w})...")
        dummy_rgb = torch.zeros((1, 3, h, w), device=device, dtype=torch.float32)
        traced_enc = torch.jit.trace(VaeEncoderWrapper(vae), dummy_rgb, check_trace=False)
        traced_enc.save(str(out_dir / "vae_encoder.pt"))
        del traced_enc, dummy_rgb

        print(f"[3/5] Трассировка VaeDecoder ({h // 8}x{w // 8} -> {h}x{w})...")
        dummy_z = torch.zeros((1, 4, h // 8, w // 8), device=device, dtype=torch.float32)
        traced_dec = torch.jit.trace(VaeDecoderWrapper(vae), dummy_z, check_trace=False)
        traced_dec.save(str(out_dir / "vae_decoder.pt"))
        del traced_dec

        print(f"[4/5] Трассировка блоков VaeDecoder (поблочный чекпоинтинг)...")
        n_blocks = export_vae_decoder_blocks(vae, dummy_z, out_dir / "vae_decoder_blocks", num_blocks=vae_num_blocks)
        print(f"  -> Сохранено {n_blocks} блоков декодера в {(out_dir / 'vae_decoder_blocks').resolve()}")
        del dummy_z

        print(f"[5/5] Трассировка UNet ({h // 8}x{w // 8})...")
        dummy_unet_in = torch.zeros((1, 8, h // 8, w // 8), device=device, dtype=torch.float32)
        dummy_t = torch.tensor([999], device=device, dtype=torch.int64)
        traced_unet = torch.jit.trace(
            UnetWrapper(unet),
            (dummy_unet_in, dummy_t, empty_text_embed),
            check_trace=False,
        )
        traced_unet.save(str(out_dir / "unet.pt"))

    res_marker_path.write_text(target_res_tag, encoding="utf-8")

    vae.to("cpu")
    unet.to("cpu")
    del pipe, vae, unet, traced_unet, dummy_unet_in, dummy_t, empty_text_embed
    free_colab_vram()

    print(f"Экспорт моделей под {target_res_tag} завершен: {out_dir.resolve()}")
    return out_dir


def export_stereo_inputs_for_rust(
    y1: torch.Tensor,
    y2: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    t_1_to_2: torch.Tensor,
    io_dir: str = "./depthestim_io",
) -> Path:
    """Сохраняет все входные тензоры стереопары в единый файл `inputs.pt`."""
    out = Path(io_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_tensors_for_tch(
        {
            "y1": y1.float(),
            "y2": y2.float(),
            "k1": k1.float(),
            "k2": k2.float(),
            "t_1_to_2": t_1_to_2.float(),
        },
        out / "inputs.pt",
    )
    return out


# ==============================================================================
# ПУНКТ 4: Сборка с МИНИМУМОМ зависимостей Cargo (`default-features = false`)
# ==============================================================================

def run_cmd_streaming(cmd: list[str], cwd: str | None, env: dict[str, str]) -> int:
    """Запускает процесс и в реальном времени выводит stdout/stderr в ячейку Colab."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    return proc.wait()


def fix_libtorch_nvrtc_symlinks(libtorch_lib_dir: Path) -> None:
    """
    Гарантирует наличие `libnvrtc-builtins.so.12.1` внутри `libtorch/lib`.
    """
    target_12_1 = libtorch_lib_dir / "libnvrtc-builtins.so.12.1"
    if target_12_1.exists() and target_12_1.stat().st_size > 0:
        return

    search_roots = [
        libtorch_lib_dir,
        Path(torch.__file__).resolve().parent / "lib",
        Path(torch.__file__).resolve().parent.parent / "nvidia" / "cuda_nvrtc" / "lib",
        Path("/usr/local/cuda/lib64"),
        Path("/usr/local/cuda-12.1/lib64"),
        Path("/usr/local/cuda-12/lib64"),
        Path("/usr/lib/x86_64-linux-gnu"),
    ]

    found_candidates: list[Path] = []
    for root in search_roots:
        if root.exists():
            for p in root.glob("libnvrtc-builtins*"):
                if p.is_file() and p.stat().st_size > 0:
                    found_candidates.append(p.resolve())

    chosen: Path | None = None
    for c in found_candidates:
        if "12.1" in c.name:
            chosen = c
            break

    if chosen is None:
        print("[NVRTC Fix] Скачивание libnvrtc-builtins.so.12.1 из пакета nvidia-cuda-nvrtc-cu12==12.1.105...")
        tmp_whl_dir = libtorch_lib_dir.parent / "nvrtc_whl"
        tmp_whl_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "download",
                "--no-deps",
                "--only-binary=:all:",
                "-d",
                str(tmp_whl_dir),
                "nvidia-cuda-nvrtc-cu12==12.1.105",
            ],
            check=False,
        )
        for whl in tmp_whl_dir.glob("*.whl"):
            with zipfile.ZipFile(whl, "r") as zf:
                for member in zf.namelist():
                    if "libnvrtc-builtins.so" in member or "libnvrtc.so" in member:
                        out_file = libtorch_lib_dir / Path(member).name
                        with zf.open(member) as src, open(out_file, "wb") as dst:
                            shutil.copyfileobj(src, dst)
        shutil.rmtree(tmp_whl_dir, ignore_errors=True)

        for p in libtorch_lib_dir.glob("libnvrtc-builtins*"):
            if p.is_file() and p.stat().st_size > 0:
                chosen = p.resolve()
                break

    if chosen is None and found_candidates:
        chosen = found_candidates[0]

    if chosen is not None and not target_12_1.exists():
        shutil.copy2(chosen, target_12_1)


def ensure_cuda_libtorch_240(need_cuda: bool = True) -> Path:
    """
    Обеспечивает наличие C++-библиотеки LibTorch 2.4.0+cu121, точно совместимой с `tch = "0.17"`,
    при этом САМ Cargo-проект компилируется с `default-features = false` (всего ~12 крейтов Rust!).
    """
    cache_root = Path("./libtorch_cache").resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    libtorch_dir = cache_root / "libtorch"

    required_so = "libtorch_cuda.so" if need_cuda else "libtorch_cpu.so"
    if (libtorch_dir / "lib" / required_so).exists():
        if need_cuda:
            fix_libtorch_nvrtc_symlinks(libtorch_dir / "lib")
        print(f"[LibTorch] Найден готовый CUDA LibTorch 2.4.0: {libtorch_dir}")
        return libtorch_dir

    if need_cuda:
        url = "https://download.pytorch.org/libtorch/cu121/libtorch-cxx11-abi-shared-with-deps-2.4.0%2Bcu121.zip"
    else:
        url = "https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.4.0%2Bcpu.zip"

    zip_path = cache_root / "libtorch_cu121.zip"
    print(
        f"[LibTorch] В Colab установлен PyTorch {torch.__version__}, для которого на crates.io ещё нет релиза tch.\n"
        f"[LibTorch] Скачиваем C++ библиотеку LibTorch 2.4.0+cu121 (1 раз за сессию), сохраняя минимальное дерево крейтов Rust..."
    )
    ret = subprocess.run(["curl", "-L", "--progress-bar", "-o", str(zip_path), url], check=False).returncode
    if ret != 0 or not zip_path.exists():
        urllib.request.urlretrieve(url, zip_path)

    print("[LibTorch] Распаковка архива LibTorch 2.4.0+cu121...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(cache_root)
    zip_path.unlink(missing_ok=True)

    if need_cuda:
        fix_libtorch_nvrtc_symlinks(libtorch_dir / "lib")
    return libtorch_dir


MAIN_RS_CONTENT = r"""mod depthestim;

use std::collections::HashMap;
use std::time::Instant;
use tch::{Device, TchError, Tensor};
use depthestim::{DepthEstim, DepthEstimConfig};

extern "C" {
    #[link_name = "_ZN5torch3jit25setTensorExprFuserEnabledEb"]
    fn set_tensor_expr_fuser_enabled(val: bool);
}

/// Загружает словарь именованных тензоров из `.pt` контейнера через `Tensor::load_multi`.
fn load_tensor_map(path: &str, device: Device) -> Result<HashMap<String, Tensor>, TchError> {
    let pairs = Tensor::load_multi(path)?;
    Ok(pairs
        .into_iter()
        .map(|(k, v)| (k, v.to_device(device)))
        .collect())
}

fn parse_bool_arg(val: &str) -> Option<bool> {
    match val.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn main() -> Result<(), TchError> {
    unsafe {
        set_tensor_expr_fuser_enabled(false);
    }

    let has_cuda = tch::Cuda::is_available();
    let has_cudnn = tch::Cuda::cudnn_is_available();
    let device = Device::cuda_if_available();
    println!(
        "[Rust DepthEstim] CUDA available: {}, cuDNN available: {}, Устройство: {:?}",
        has_cuda, has_cudnn, device
    );

    let ts_dir = std::env::args().nth(1).unwrap_or_else(|| "./marigold_ts".to_string());
    let io_dir = std::env::args().nth(2).unwrap_or_else(|| "./depthestim_io".to_string());
    let num_steps: usize = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(15);
    let ensemble_size: usize = std::env::args()
        .nth(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let lr_latent: f64 = std::env::args()
        .nth(5)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1e-2);
    let vae_gradient_checkpointing: bool = std::env::args()
        .nth(6)
        .and_then(|s| parse_bool_arg(&s))
        .unwrap_or(false);

    let config = DepthEstimConfig {
        eta_ssim: 0.85,
        gamma_reg: 1e-2,
        lr_params: 1e-2,
        lr_latent,
        vae_scaling_factor: 0.18215,
        ensemble_batch_chunk: 1,
        vae_gradient_checkpointing,
        device,
    };

    // 1. Загрузка подмодулей TorchScript и текстового эмбеддинга
    let backend = depthestim::TorchScriptBackend::load(
        &format!("{ts_dir}/vae_encoder.pt"),
        &format!("{ts_dir}/vae_decoder.pt"),
        &format!("{ts_dir}/unet.pt"),
        device,
    )?;
    let mut embed_map = load_tensor_map(&format!("{ts_dir}/empty_text_embed.pt"), device)?;
    let empty_text_embed = embed_map
        .remove("tensor")
        .expect("В empty_text_embed.pt отсутствует параметр 'tensor'")
        .set_requires_grad(false);
    let scheduler = depthestim::DdimScheduler::marigold_default(device);

    let mut model = DepthEstim::new(backend, scheduler, empty_text_embed, config);

    // 2. Загрузка всех входных тензоров стереопары из единого файла inputs.pt
    let mut inputs = load_tensor_map(&format!("{io_dir}/inputs.pt"), device)?;
    let y1 = inputs.remove("y1").expect("Отсутствует y1");
    let y2 = inputs.remove("y2").expect("Отсутствует y2");
    let k1 = inputs.remove("k1").expect("Отсутствует k1");
    let k2 = inputs.remove("k2").expect("Отсутствует k2");
    let t_1_to_2 = inputs.remove("t_1_to_2").expect("Отсутствует t_1_to_2");

    println!(
        "[Rust DepthEstim] Старт инференса: shape={:?}, steps={}, ensemble={}, lr_latent={}, vae_ckpt={}",
        y1.size(),
        num_steps,
        ensemble_size,
        lr_latent,
        vae_gradient_checkpointing
    );
    let t0 = Instant::now();

    // 3. Запуск геометрия-направляемой диффузии DepthEstim
    let pred_depth = model.forward(
        &y1,
        &y2,
        &k1,
        &k2,
        &t_1_to_2,
        num_steps,
        ensemble_size,
        None,
    )?;

    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "[Rust DepthEstim] Завершено за {:.3} с. Выходной тензор: {:?}",
        elapsed,
        pred_depth.size()
    );

    // 4. Сохранение результата через Tensor::save_multi
    let out_path = format!("{io_dir}/pred_depth.pt");
    Tensor::save_multi(
        &[("pred_depth", &pred_depth.to_device(Device::Cpu))],
        &out_path,
    )?;
    println!("[Rust DepthEstim] Предсказанная глубина сохранена в {out_path}");

    Ok(())
}
"""


def ensure_rust_installed(env: dict[str, str]) -> None:
    """Проверяет наличие `cargo` и при необходимости устанавливает `rustup`."""
    cargo_bin = Path("/root/.cargo/bin/cargo")
    if not cargo_bin.exists():
        print("[Rust] Установка компилятора Rust через rustup...")
        subprocess.run(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y",
            shell=True,
            env=env,
            check=True,
        )


def build_and_run_rust_depthestim(
    depthestim_rs_source: str | None = "./depthestim.rs",
    project_dir: str = "./depthestim_runner",
    ts_dir: str = "./marigold_ts",
    io_dir: str = "./depthestim_io",
    num_steps: int = 15,
    ensemble_size: int = 1,
    lr_latent: float = 1e-2,
    vae_gradient_checkpointing: bool = True,
) -> torch.Tensor:
    """
    Собирает проект с `tch = { version = "0.17", default-features = false }`
    (компилируется всего ~12 базовых крейтов вместо ~85!) и линкует финальный бинарник
    к совместимому CUDA LibTorch 2.4.0+cu121 через `cargo rustc` (без глобального `RUSTFLAGS`).
    """
    proj = Path(project_dir)
    src_dir = proj / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    if depthestim_rs_source is not None and Path(depthestim_rs_source).exists():
        new_depthestim = Path(depthestim_rs_source).read_text(encoding="utf-8")
        target_depthestim = src_dir / "depthestim.rs"
        if not target_depthestim.exists() or target_depthestim.read_text(encoding="utf-8") != new_depthestim:
            target_depthestim.write_text(new_depthestim, encoding="utf-8")
    elif not (src_dir / "depthestim.rs").exists():
        raise FileNotFoundError(
            f"Файл '{depthestim_rs_source}' не найден в рабочей директории Colab ({Path.cwd()})."
        )

    target_main = src_dir / "main.rs"
    if not target_main.exists() or target_main.read_text(encoding="utf-8") != MAIN_RS_CONTENT:
        target_main.write_text(MAIN_RS_CONTENT, encoding="utf-8")

    base_env = os.environ.copy()
    base_env["PATH"] = f"/root/.cargo/bin:{base_env.get('PATH', '')}"
    ensure_rust_installed(base_env)

    need_cuda = torch.cuda.is_available()

    # Удаляем любые испорченные proc-macro `.so` от прошлых запусков с глобальным RUSTFLAGS
    if (proj / "target" / "release").exists():
        for bad_macro in (proj / "target" / "release").rglob("libzerocopy_derive*.so"):
            bad_macro.unlink(missing_ok=True)

    # Проверяем версию PyTorch в Colab: если это 2.4.x..2.7.x и нет локального кэша, пробуем прямую линковку;
    # иначе сразу используем совместимый CUDA LibTorch 2.4.0+cu121 с `default-features = false`!
    ver_clean = torch.__version__.split("+")[0]
    parts = ver_clean.split(".")
    major_minor = f"{parts[0]}.{parts[1]}"
    system_tch_map = {
        "2.4": "0.17",
        "2.5": "0.18",
        "2.6": "0.19",
        "2.7": "0.20",
    }

    cached_libtorch = Path("./libtorch_cache/libtorch").resolve()
    build_succeeded = False
    libtorch_lib = ""

    # 1. Если системный PyTorch входит в поддерживаемый диапазон (2.4..2.7) и кэш еще не создан,
    # пробуем прямую линковку к системному PyTorch
    if not (cached_libtorch / "lib" / "libtorch_cpu.so").exists() and major_minor in system_tch_map:
        selected_tch = system_tch_map[major_minor]
        sys_lib = str((Path(torch.__file__).resolve().parent / "lib").resolve())
        cargo_toml = f"""[package]
name = "depthestim_runner"
version = "0.1.0"
edition = "2021"

[dependencies]
tch = {{ version = "{selected_tch}", default-features = false }}
"""
        (proj / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
        subprocess.run(["cargo", "clean", "-p", "torch-sys"], cwd=str(proj), env=base_env, check=False)

        sys_env = base_env.copy()
        sys_env.pop("RUSTFLAGS", None)
        sys_env["LIBTORCH_USE_PYTORCH"] = "1"
        sys_env["LIBTORCH_BYPASS_VERSION_CHECK"] = "1"
        sys_env["LD_LIBRARY_PATH"] = f"{sys_lib}:{base_env.get('LD_LIBRARY_PATH', '')}"

        bin_link_args = [
            "-C", "link-arg=-Wl,--no-as-needed",
            "-C", f"link-arg=-Wl,-rpath,{sys_lib}",
            "-C", f"link-arg=-L{sys_lib}",
        ]
        if need_cuda:
            bin_link_args.extend(["-C", "link-arg=-ltorch_cuda", "-C", "link-arg=-lc10_cuda"])
        bin_link_args.extend(["-C", "link-arg=-ltorch_cpu", "-C", "link-arg=-lc10", "-C", "link-arg=-ltorch"])

        print(f"[Cargo] Попытка прямой линковки к системному PyTorch {torch.__version__} (tch = \"{selected_tch}\", default-features = false)...")
        ret = run_cmd_streaming(
            ["cargo", "rustc", "--release", "--bin", "depthestim_runner", "--", *bin_link_args],
            cwd=str(proj),
            env=sys_env,
        )
        if ret == 0:
            build_succeeded = True
            libtorch_lib = sys_lib

    # 2. Надежная сборка с `tch = { version = "0.17", default-features = false }` и LibTorch 2.4.0+cu121
    # (компилирует всего ~12 крейтов Rust — без `image`, `regex`, `ureq`, `rustls`, `ring`!)
    if not build_succeeded:
        libtorch_root = ensure_cuda_libtorch_240(need_cuda=need_cuda)
        libtorch_lib = str((libtorch_root / "lib").resolve())

        cargo_toml = """[package]
name = "depthestim_runner"
version = "0.1.0"
edition = "2021"

[dependencies]
tch = { version = "0.17", default-features = false }
"""
        target_toml = proj / "Cargo.toml"
        if not target_toml.exists() or target_toml.read_text(encoding="utf-8") != cargo_toml:
            target_toml.write_text(cargo_toml, encoding="utf-8")
            subprocess.run(["cargo", "clean", "-p", "torch-sys"], cwd=str(proj), env=base_env, check=False)

        build_env = base_env.copy()
        build_env.pop("RUSTFLAGS", None)
        build_env.pop("LIBTORCH_USE_PYTORCH", None)
        build_env.pop("LIBTORCH_BYPASS_VERSION_CHECK", None)
        build_env["LIBTORCH"] = str(libtorch_root.resolve())
        build_env["LD_LIBRARY_PATH"] = f"{libtorch_lib}:{base_env.get('LD_LIBRARY_PATH', '')}"

        bin_link_args = [
            "-C", "link-arg=-Wl,--no-as-needed",
            "-C", f"link-arg=-Wl,-rpath,{libtorch_lib}",
            "-C", f"link-arg=-L{libtorch_lib}",
        ]
        if need_cuda:
            bin_link_args.extend(["-C", "link-arg=-ltorch_cuda", "-C", "link-arg=-lc10_cuda"])
        bin_link_args.extend(["-C", "link-arg=-ltorch_cpu", "-C", "link-arg=-lc10", "-C", "link-arg=-ltorch"])

        print(f"[Cargo] Компиляция с минимальными зависимостями (tch = \"0.17\", default-features = false)...")
        ret = run_cmd_streaming(
            ["cargo", "rustc", "--release", "--bin", "depthestim_runner", "--", *bin_link_args],
            cwd=str(proj),
            env=build_env,
        )
        if ret != 0:
            raise RuntimeError(f"Сборка Cargo завершилась с кодом ошибки {ret}.")

    free_colab_vram()
    if torch.cuda.is_available():
        alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        reserv_mb = torch.cuda.memory_reserved() / (1024 ** 2)
        print(f"[VRAM] Память Python-процесса перед стартом Rust: allocated={alloc_mb:.1f} МБ, reserved={reserv_mb:.1f} МБ")

    run_env = base_env.copy()
    run_env["LD_LIBRARY_PATH"] = f"{libtorch_lib}:{base_env.get('LD_LIBRARY_PATH', '')}"
    run_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    run_env["PYTORCH_JIT_USE_NVRTC"] = "0"
    run_env["PYTORCH_NVFUSER_DISABLE"] = "fallback"

    preload_libs = []
    for lib_name in [
        "libnvrtc-builtins.so.12.1",
        "libc10.so",
        "libc10_cuda.so",
        "libtorch_cpu.so",
        "libtorch_cuda.so",
        "libtorch.so",
    ]:
        candidate = Path(libtorch_lib) / lib_name
        if candidate.exists():
            preload_libs.append(str(candidate.resolve()))
    if preload_libs:
        run_env["LD_PRELOAD"] = ":".join(preload_libs)

    binary_path = proj / "target" / "release" / "depthestim_runner"
    print("\n[Cargo] Запуск скомпилированного бинарника на GPU...")
    ret_run = run_cmd_streaming(
        [
            str(binary_path.resolve()),
            str(Path(ts_dir).resolve()),
            str(Path(io_dir).resolve()),
            str(num_steps),
            str(ensemble_size),
            str(lr_latent),
            "1" if vae_gradient_checkpointing else "0",
        ],
        cwd=None,
        env=run_env,
    )
    if ret_run != 0:
        raise RuntimeError(f"Выполнение бинарника depthestim_runner завершилось с кодом {ret_run}.")

    return load_tensors_from_tch(Path(io_dir) / "pred_depth.pt")["pred_depth"]


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Экспорт TorchScript-графа Marigold, сборка и запуск Rust-версии DepthEstim в Google Colab."
    )
    parser.add_argument(
        "--resolution",
        type=str,
        default=None,
        help="Разрешение компиляции графа в формате HxW (например, 216x384 или 384x512). Переопределяет --height и --width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=384,
        help="Высота входного кадра для трассировки графа, кратная 8 (по умолчанию: 384).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=512,
        help="Ширина входного кадра для трассировки графа, кратная 8 (по умолчанию: 512).",
    )
    parser.add_argument(
        "--ts-dir",
        type=str,
        default="./marigold_ts",
        help="Каталог для сохранения TorchScript-моделей (по умолчанию: ./marigold_ts).",
    )
    parser.add_argument(
        "--io-dir",
        type=str,
        default="./depthestim_io",
        help="Каталог для inputs.pt и pred_depth.pt (по умолчанию: ./depthestim_io).",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=15,
        help="Количество шагов DDIM-денойзинга (по умолчанию: 15).",
    )
    parser.add_argument(
        "--ensemble-size",
        type=int,
        default=1,
        help="Размер ансамбля (по умолчанию: 1).",
    )
    parser.add_argument(
        "--lr-latent",
        type=float,
        default=1e-2,
        help="Шаг градиентной оптимизации латента z_t (0.0 включает режим Scale & Shift Only; по умолчанию: 0.01).",
    )
    parser.add_argument(
        "--vae-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Включить градиентный чекпоинтинг декодера VAE для экономии VRAM (по умолчанию: включено; --no-vae-checkpoint для отключения).",
    )
    parser.add_argument(
        "--vae-blocks",
        type=int,
        default=8,
        help="Число блоков разбиения декодера VAE для поблочного чекпоинтинга (1..17; по умолчанию: 8).",
    )
    parser.add_argument(
        "--force-export",
        action="store_true",
        help="Принудительно перекомпилировать TorchScript-граф, даже если файлы уже существуют.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_cli_args()
    h_demo, w_demo = parse_resolution(args.resolution if args.resolution is not None else (args.height, args.width))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Шаг 3: Экспорт моделей Marigold под выбранное разрешение графа
    export_marigold_to_torchscript(
        model_id="prs-eth/marigold-depth-v1-0",
        export_dir=args.ts_dir,
        h=h_demo,
        w=w_demo,
        device=device,
        vae_num_blocks=args.vae_blocks,
        force_export=args.force_export,
    )

    y1_demo = torch.rand((1, 3, h_demo, w_demo), device="cpu")
    y2_demo = torch.rand((1, 3, h_demo, w_demo), device="cpu")
    k1_demo = torch.tensor([[[700.0, 0.0, w_demo / 2.0], [0.0, 700.0, h_demo / 2.0], [0.0, 0.0, 1.0]]], device="cpu")
    k2_demo = k1_demo.clone()
    t_demo = torch.eye(4, device="cpu").unsqueeze(0)
    t_demo[:, 0, 3] = -0.05

    export_stereo_inputs_for_rust(y1_demo, y2_demo, k1_demo, k2_demo, t_demo, io_dir=args.io_dir)
    del y1_demo, y2_demo, k1_demo, k2_demo, t_demo
    free_colab_vram()

    # Шаг 4: Сборка и запуск Rust-реализации DepthEstim
    pred_depth_tensor = build_and_run_rust_depthestim(
        depthestim_rs_source="./depthestim.rs",
        ts_dir=args.ts_dir,
        io_dir=args.io_dir,
        num_steps=args.num_steps,
        ensemble_size=args.ensemble_size,
        lr_latent=args.lr_latent,
        vae_gradient_checkpointing=args.vae_checkpoint,
    )
    print("Получен тензор глубины в Python:", pred_depth_tensor.shape)