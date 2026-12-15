#!/usr/bin/env python3
"""
Шаг 2: Экспорт предобученных подмодулей Marigold (`vae_encoder.pt`, `vae_decoder.pt`,
поблочного `vae_decoder_blocks/block_XX.pt`, `unet.pt`, `empty_text_embed.pt`) в TorchScript
и создание тестового файла входных тензоров `./depthestim_io/inputs.pt`.

Зависимости: torch, diffusers, transformers, accelerate.

Использование:
  python3 02_export_marigold.py --height 384 --width 512
"""

import argparse
import shutil
import warnings
from pathlib import Path
import torch
import torch.nn as nn
from diffusers import MarigoldDepthPipeline

warnings.filterwarnings("ignore", category=FutureWarning, module=r"torch\.jit\..*")


class VaeEncoderWrapper(nn.Module):
    def __init__(self, vae: nn.Module):
        super().__init__()
        self.vae = vae

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.vae.encode(rgb).latent_dist.mode()


class VaeDecoderWrapper(nn.Module):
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


class UnetWrapper(nn.Module):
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
    """Упаковывает словарь тензоров как nn.Parameter для прямого чтения через tch::Tensor::load_multi."""
    def __init__(self, tensors: dict[str, torch.Tensor]):
        super().__init__()
        for name, t in tensors.items():
            setattr(self, name, nn.Parameter(t.detach().cpu().contiguous(), requires_grad=False))


def save_bundle(tensors: dict[str, torch.Tensor], path: Path) -> None:
    torch.jit.script(TensorBundleModule(tensors)).save(str(path))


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


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Экспорт Marigold в TorchScript для Rust DepthEstim.")
    parser.add_argument("--model-id", default="prs-eth/marigold-depth-v1-0", help="ID модели на HuggingFace")
    parser.add_argument("--export-dir", type=Path, default=Path("./marigold_ts"), help="Папка для моделей")
    parser.add_argument("--io-dir", type=Path, default=Path("./depthestim_io"), help="Папка для inputs.pt")
    parser.add_argument("--height", type=int, default=384, help="Высота кадра (кратна 8)")
    parser.add_argument("--width", type=int, default=512, help="Ширина кадра (кратна 8)")
    parser.add_argument(
        "--vae-blocks",
        type=int,
        default=8,
        help="Число блоков декодера VAE для поблочного чекпоинтинга (1..17; по умолчанию: 8)",
    )
    parser.add_argument("--cpu", action="store_true", help="Выполнить трассировку на CPU")
    args = parser.parse_args()

    device = "cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda"
    args.export_dir.mkdir(parents=True, exist_ok=True)
    args.io_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Загрузка {args.model_id} на {device}...")
    pipe = MarigoldDepthPipeline.from_pretrained(args.model_id).to(device)
    vae = pipe.vae.eval()
    unet = pipe.unet.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    for p in unet.parameters():
        p.requires_grad_(False)

    if hasattr(pipe, "empty_text_embed") and pipe.empty_text_embed is not None:
        empty_text_embed = pipe.empty_text_embed.to(device=device, dtype=torch.float32)
    else:
        tokens = pipe.tokenizer(
            "",
            padding="do_not_pad",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        empty_text_embed = pipe.text_encoder(tokens)[0].to(dtype=torch.float32)

    save_bundle({"tensor": empty_text_embed}, args.export_dir / "empty_text_embed.pt")

    print("[2/5] Трассировка VaeEncoder...")
    dummy_rgb = torch.zeros((1, 3, args.height, args.width), device=device, dtype=torch.float32)
    torch.jit.trace(VaeEncoderWrapper(vae), dummy_rgb, check_trace=False).save(
        str(args.export_dir / "vae_encoder.pt")
    )

    print("[3/5] Трассировка VaeDecoder (монолитный)...")
    dummy_z = torch.zeros((1, 4, args.height // 8, args.width // 8), device=device, dtype=torch.float32)
    torch.jit.trace(VaeDecoderWrapper(vae), dummy_z, check_trace=False).save(
        str(args.export_dir / "vae_decoder.pt")
    )

    print("[4/5] Трассировка блоков VaeDecoder (для поблочного чекпоинтинга)...")
    n_blocks = export_vae_decoder_blocks(vae, dummy_z, args.export_dir / "vae_decoder_blocks", num_blocks=args.vae_blocks)
    print(f"  -> Сохранено {n_blocks} блоков в {(args.export_dir / 'vae_decoder_blocks').resolve()}")

    print("[5/5] Трассировка UNet...")
    dummy_unet_in = torch.zeros((1, 8, args.height // 8, args.width // 8), device=device, dtype=torch.float32)
    dummy_t = torch.tensor([999], device=device, dtype=torch.int64)
    torch.jit.trace(
        UnetWrapper(unet),
        (dummy_unet_in, dummy_t, empty_text_embed),
        check_trace=False,
    ).save(str(args.export_dir / "unet.pt"))

    inputs_pt = args.io_dir / "inputs.pt"
    if not inputs_pt.exists():
        y1 = torch.rand((1, 3, args.height, args.width), dtype=torch.float32)
        y2 = torch.rand((1, 3, args.height, args.width), dtype=torch.float32)
        k1 = torch.tensor([[[700.0, 0.0, args.width / 2.0], [0.0, 700.0, args.height / 2.0], [0.0, 0.0, 1.0]]])
        t_mat = torch.eye(4).unsqueeze(0)
        t_mat[:, 0, 3] = -0.05
        save_bundle(
            {"y1": y1, "y2": y2, "k1": k1, "k2": k1.clone(), "t_1_to_2": t_mat},
            inputs_pt,
        )
        print(f"[OK] Создан тестовый файл входных тензоров: {inputs_pt.resolve()}")

    print(f"[OK] Экспорт завершен: {args.export_dir.resolve()}")


if __name__ == "__main__":
    main()