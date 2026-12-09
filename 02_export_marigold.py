#!/usr/bin/env python3
"""
Шаг 2: Экспорт предобученных подмодулей Marigold (`vae_encoder.pt`, `vae_decoder.pt`, `unet.pt`,
`empty_text_embed.pt`) в TorchScript и создание тестового файла входных тензоров `./depthestim_io/inputs.pt`.

Зависимости: torch, diffusers, transformers, accelerate.

Использование:
  python3 02_export_marigold.py --height 384 --width 512
"""

import argparse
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


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Экспорт Marigold в TorchScript для Rust DepthEstim.")
    parser.add_argument("--model-id", default="prs-eth/marigold-depth-v1-0", help="ID модели на HuggingFace")
    parser.add_argument("--export-dir", type=Path, default=Path("./marigold_ts"), help="Папка для моделей")
    parser.add_argument("--io-dir", type=Path, default=Path("./depthestim_io"), help="Папка для inputs.pt")
    parser.add_argument("--height", type=int, default=384, help="Высота кадра (кратна 8)")
    parser.add_argument("--width", type=int, default=512, help="Ширина кадра (кратна 8)")
    parser.add_argument("--cpu", action="store_true", help="Выполнить трассировку на CPU")
    args = parser.parse_args()

    device = "cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda"
    args.export_dir.mkdir(parents=True, exist_ok=True)
    args.io_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Загрузка {args.model_id} на {device}...")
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

    print("[2/4] Трассировка VaeEncoder...")
    dummy_rgb = torch.zeros((1, 3, args.height, args.width), device=device, dtype=torch.float32)
    torch.jit.trace(VaeEncoderWrapper(vae), dummy_rgb, check_trace=False).save(
        str(args.export_dir / "vae_encoder.pt")
    )

    print("[3/4] Трассировка VaeDecoder...")
    dummy_z = torch.zeros((1, 4, args.height // 8, args.width // 8), device=device, dtype=torch.float32)
    torch.jit.trace(VaeDecoderWrapper(vae), dummy_z, check_trace=False).save(
        str(args.export_dir / "vae_decoder.pt")
    )

    print("[4/4] Трассировка UNet...")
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