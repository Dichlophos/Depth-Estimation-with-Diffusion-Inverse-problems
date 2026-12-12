# Depth-Estimation-with-Diffusion-Inverse-problems
# Установка и запуск DepthEstim (Rust + LibTorch) на ПК

Комплект независимых скриптов с минимальным набором зависимостей для ручной установки и запуска `DepthEstim` (`depthestim.rs`) поверх предобученной модели `prs-eth/marigold-depth-v1-0` на **Windows (PowerShell)**, **Linux** и **macOS** — с поддержкой видеокарт **NVIDIA (CUDA)**, **AMD (ROCm / HIP)** и **CPU**.

## Состав файлов

| Файл | ОС | Назначение | Требуемые утилиты / пакеты |
| :--- | :--- | :--- | :--- |
| `depthestim.rs` | Все | Исходный код алгоритма `DepthEstim` на Rust | `tch` (`default-features = false`) |
| `02_export_marigold.py` | Все | Однократный экспорт весов Marigold в TorchScript и создание `inputs.pt` | Python 3.10+, `torch`, `diffusers`, `transformers`, `accelerate` |
| `03_build_rust.ps1` | Windows | Создание Cargo-проекта, настройка DLL (`torch` + `rocm`) и сборка `depthestim_runner.exe` | PowerShell, `cargo` (Rust), Visual Studio Build Tools |
| `04_run_depthestim.ps1` | Windows | Запуск `depthestim_runner.exe` с подключением всех каталогов DLL | PowerShell |
| `01_install_libtorch.sh` | Linux / macOS | Скачивание автономного LibTorch 2.4.0 (не нужен при `--use-pytorch`) | `bash`, `curl`, `unzip` |
| `03_build_rust.sh` | Linux / macOS | Создание Cargo-проекта и сборка бинарника (CUDA / ROCm / CPU) | `cargo` (Rust), `g++` / `clang` |
| `04_run_depthestim.sh` | Linux / macOS | Запуск `depthestim_runner` с настройкой `LD_LIBRARY_PATH` | `bash` |

## Требования к системе

1. **Rust и Cargo** (установка через [rustup.rs](https://rustup.rs/)):
   * **Windows (PowerShell)**:
     ```powershell
     winget install --id Rustlang.Rustup
     ```
     *(После установки перезапустите окно PowerShell, чтобы команда `cargo` появилась в `PATH`.)*
   * **Linux / macOS**:
     ```bash
     curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
     source "$HOME/.cargo/env"
     ```

2. **Системный компилятор C++** (требуется один раз для сборки C-моста `torch-sys`):
   * **Windows**: Visual Studio Build Tools (компонент *Desktop development with C++*).
   * **Ubuntu / Debian**: `sudo apt install build-essential curl unzip`
   * **macOS**: `xcode-select --install`

3. **Python 3.10+** (нужен для шага экспорта весов, а в режиме `-UsePytorch` / `--use-pytorch` — также как источник готовых библиотек PyTorch с CUDA или AMD ROCm):
   ```bash
   pip install torch diffusers transformers accelerate
   ```
   Проверить версию PyTorch и доступность видеокарты можно командой:
   ```bash
   python -c "import torch; print(torch.__version__, '| GPU:', torch.cuda.is_available(), '| HIP:', torch.version.hip, '| CUDA:', torch.version.cuda)"
   ```

## Пошаговая установка на Windows (PowerShell — NVIDIA CUDA / AMD ROCm / CPU)

Поместите `depthestim.rs`, `02_export_marigold.py`, `03_build_rust.ps1` и `04_run_depthestim.ps1` в одну папку, откройте в ней PowerShell и при необходимости активируйте окружение Python (`.\.venv\Scripts\Activate.ps1`).

### Шаг 1. Экспорт весов Marigold в TorchScript

Укажите нужное разрешение кадра (обе стороны должны быть кратны `8`; для `16:9` подойдут `216×384` или `432×768`, для `3:4` — `384×512`):

```powershell
python 02_export_marigold.py --height 216 --width 384
```

*Предупреждение `TracerWarning: Converting a tensor to a Python boolean... if dim % default_overall_up_factor != 0` является штатным для `diffusers` и не мешает работе, пока входные изображения имеют то же разрешение `(H, W)`.*

### Шаг 2. Сборка `depthestim_runner.exe`

* **Если в Python уже установлен PyTorch с поддержкой вашей видеокарты (AMD ROCm или NVIDIA CUDA)** — используйте флаг `-UsePytorch` (автономный LibTorch скачивать не нужно):
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\03_build_rust.ps1 -UsePytorch
  ```
  Скрипт автоматически:
  * подберёт версию крейта `tch` под вашу версию `torch` (`default-features = false` — без лишних крейтов);
  * исправит известную проблему MSVC `LNK2019` на `c10::ValueError` в `c10/util/Exception.h` (создав резервную копию `Exception.h.bak`);
  * добавит в `main.rs` вызов `LoadLibraryA` для `torch_hip.dll` / `torch_cuda.dll`, чтобы GPU-бэкенд гарантированно регистрировался при старте;
  * соберёт все каталоги с `.dll` (`torch` и `rocm`) в файл `depthestim_runner\.libtorch_lib_path`.

* **Если нужен автономный LibTorch 2.4.0** (без привязки к Python PyTorch):
  ```powershell
  New-Item -ItemType Directory -Force -Path libtorch_cache | Out-Null
  Invoke-WebRequest -Uri "https://download.pytorch.org/libtorch/cu121/libtorch-win-shared-with-deps-2.4.0%2Bcu121.zip" -OutFile "libtorch_cache\libtorch.zip"
  Expand-Archive -Path "libtorch_cache\libtorch.zip" -DestinationPath "libtorch_cache" -Force
  powershell -ExecutionPolicy Bypass -File .\03_build_rust.ps1
  ```
  *(Для CPU замените `cu121` в ссылке на `cpu`.)*

### Шаг 3. Запуск инференса

```powershell
# Полная модель DepthEstim (15 шагов, ансамбль 1, оптимизация латента lr_latent = 0.01)
powershell -ExecutionPolicy Bypass -File .\04_run_depthestim.ps1 -NumSteps 15 -EnsembleSize 1 -LrLatent 0.01

# Быстрый режим Scale & Shift Only (lr_latent = 0.0, без градиентов через U-Net и VAE)
powershell -ExecutionPolicy Bypass -File .\04_run_depthestim.ps1 -NumSteps 15 -EnsembleSize 1 -LrLatent 0.0
```

Проверка сохранённой карты глубины (`.\depthestim_io\pred_depth.pt`) в Python:

```powershell
python -c "import torch; d = dict(torch.jit.load('./depthestim_io/pred_depth.pt', map_location='cpu').named_parameters())['pred_depth']; print(d.shape, d.min().item(), d.max().item())"
```

## Пошаговая установка на Linux / macOS / WSL2

Выдайте права на исполнение bash-скриптам:

```bash
chmod +x 01_install_libtorch.sh 03_build_rust.sh 04_run_depthestim.sh
```

1. **Установка LibTorch 2.4.0** *(пропустите этот шаг, если используете AMD ROCm или системный PyTorch через `--use-pytorch`)*:
   ```bash
   ./01_install_libtorch.sh          # автовыбор NVIDIA CUDA 12.1 / CPU / macOS ARM64
   ./01_install_libtorch.sh --cpu    # принудительно CPU
   ```
2. **Экспорт весов Marigold в TorchScript**:
   ```bash
   python3 02_export_marigold.py --height 384 --width 512
   ```
3. **Сборка бинарника**:
   ```bash
   ./03_build_rust.sh                # с автономным LibTorch из шага 1
   ./03_build_rust.sh --use-pytorch  # с системным PyTorch (AMD ROCm -ltorch_hip или CUDA -ltorch_cuda)
   ```
4. **Запуск DepthEstim** (аргументы: `<num_steps> <ensemble_size> <lr_latent>`):
   ```bash
   ./04_run_depthestim.sh 15 1 0.01
   ```

## Запуск в Google Colab

1. **Включите GPU**: в меню Colab выберите *Среда выполнения → Сменить среду выполнения → T4 GPU*.
2. **Загрузите файлы**: поместите `depthestim.rs` и `colab_run_depthestim.py` в рабочую директорию ноутбука (`/content`).
3. **Запустите полный цикл** — скрипт сам установит Rust (`rustup`), экспортирует веса `prs-eth/marigold-depth-v1-0` в `./marigold_ts`, соберёт `depthestim_runner` с минимальным набором крейтов (`default-features = false`, при необходимости автоматически скачав совместимый CUDA LibTorch 2.4.0+cu121 в `./libtorch_cache/libtorch`) и выполнит инференс на GPU:
   ```python
   # Тестовый запуск на синтетической стереопаре 384x512 (15 шагов, ансамбль 1)
   !python colab_run_depthestim.py
   ```
4. **Запуск со своей стереопарой из ячейки ноутбука**:
   ```python
   from colab_run_depthestim import (
       export_marigold_to_torchscript,
       export_stereo_inputs_for_rust,
       free_colab_vram,
       build_and_run_rust_depthestim,
   )

   # 1. Однократный экспорт весов под разрешение ваших кадров (H, W должны быть кратны 8)
   export_marigold_to_torchscript(export_dir="./marigold_ts", h=384, w=512, device="cuda")

   # 2. Сохранение входных тензоров y1, y2 ([1, 3, H, W] в [0, 1]), k1, k2 ([1, 3, 3]) и t_1_to_2 ([1, 4, 4])
   export_stereo_inputs_for_rust(y1, y2, k1, k2, t_1_to_2, io_dir="./depthestim_io")
   free_colab_vram()

   # 3. Сборка (при первом вызове) и инференс на GPU с возвратом тензора [1, 1, H, W]
   pred_depth = build_and_run_rust_depthestim(
       depthestim_rs_source="./depthestim.rs",
       ts_dir="./marigold_ts",
       io_dir="./depthestim_io",
       num_steps=15,
       ensemble_size=1,
   )
   print(pred_depth.shape, pred_depth.min().item(), pred_depth.max().item())
   ```
   *Вызов `free_colab_vram()` перед стартом Rust освобождает видеопамять Jupyter-процесса Python, чтобы дочерний `depthestim_runner` получил весь объём VRAM видеокарты.*

## Частые проблемы и решения

* **Полоса загрузки модели на шаге экспорта замерла**: проверьте рост файла `.incomplete` в кэше Hugging Face (`~/.cache/huggingface/hub/models--prs-eth--marigold-depth-v1-0/blobs/`). Если размер не растёт больше 1–2 минут, нажмите `Ctrl + C` и перезапустите `02_export_marigold.py` — загрузка продолжится с прерванного места.
* **Нехватка видеопамяти (`CUDA/HIP out of memory`)**: уменьшите разрешение экспорта (например, `216×384` или `384×512`) либо запустите режим `lr_latent = 0.0`, который снижает пиковое потребление VRAM вдвое.
* **Запуск со своими изображениями**: сохраните в `./depthestim_io/inputs.pt` (через `TensorBundleModule` из `02_export_marigold.py`) ваши тензоры `y1`, `y2` (`[1, 3, H, W]` в `[0, 1]`), `k1`, `k2` (`[1, 3, 3]`, масштабированные под `(H, W)`) и `t_1_to_2` (`[1, 4, 4]`).

## Прямой вызов итогового исполняемого файла

После сборки итоговый исполняемый файл находится по пути:

* **Windows**: `.\depthestim_runner\target\release\depthestim_runner.exe`
* **Linux / macOS / WSL2**: `./depthestim_runner/target/release/depthestim_runner`

Его можно вызывать напрямую, передавая до 5 позиционных аргументов:

```text
depthestim_runner [ts_dir] [io_dir] [num_steps] [ensemble_size] [lr_latent]
```

| Позиция | Аргумент | По умолчанию | Назначение |
| :--- | :--- | :--- | :--- |
| 1 | `ts_dir` | `./marigold_ts` | Папка с экспортированными TorchScript-весами (`vae_encoder.pt`, `vae_decoder.pt`, `unet.pt`, `empty_text_embed.pt`) |
| 2 | `io_dir` | `./depthestim_io` | Папка, откуда читается `inputs.pt` и куда сохраняется результат `pred_depth.pt` |
| 3 | `num_steps` | `15` | Количество шагов DDIM-денойзинга |
| 4 | `ensemble_size` | `1` | Размер ансамбля (число параллельных проходов) |
| 5 | `lr_latent` | `0.01` | Шаг градиентной оптимизации латента `z_t` (`0.0` включает быстрый режим Scale & Shift Only без графа градиентов) |

Перед запуском важно подключить динамические библиотеки LibTorch / PyTorch, пути к которым скрипт сборки сохранил в `./depthestim_runner/.libtorch_lib_path`:

* **Windows (PowerShell)**:
  ```powershell
  $libDirs = (Get-Content .\depthestim_runner\.libtorch_lib_path -Raw).Trim()
  $env:PATH = "$libDirs;$env:PATH"
  $env:PYTORCH_JIT_USE_NVRTC = "0"

  # Запуск с параметрами по умолчанию (./marigold_ts, ./depthestim_io, 15, 1, 0.01)
  .\depthestim_runner\target\release\depthestim_runner.exe

  # Запуск с явным указанием всех аргументов
  .\depthestim_runner\target\release\depthestim_runner.exe .\marigold_ts .\depthestim_io 15 1 0.01
  ```

* **Linux / WSL2** *(на macOS используйте `DYLD_LIBRARY_PATH` вместо `LD_LIBRARY_PATH`)*:
  ```bash
  LIB_DIRS="$(cat ./depthestim_runner/.libtorch_lib_path)"
  export LD_LIBRARY_PATH="$LIB_DIRS:${LD_LIBRARY_PATH:-}"
  export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
  export PYTORCH_JIT_USE_NVRTC=0

  # Запуск с параметрами по умолчанию
  ./depthestim_runner/target/release/depthestim_runner

  # Запуск с явным указанием всех аргументов
  ./depthestim_runner/target/release/depthestim_runner ./marigold_ts ./depthestim_io 15 1 0.01
  ```

Итоговая карта глубины (тензор `pred_depth` формы `[B, 1, H, W]`) сохраняется в `<io_dir>/pred_depth.pt`.

