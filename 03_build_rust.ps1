# Step 3 (Windows PowerShell): Build depthestim_runner.exe with minimal dependencies.
# Supports NVIDIA CUDA and AMD ROCm/HIP natively via LoadLibraryA preload in main.rs
# and automatic MSVC c10::ValueError header fix (with .bak backup).
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\03_build_rust.ps1 -UsePytorch
#   powershell -ExecutionPolicy Bypass -File .\03_build_rust.ps1

param(
    [string]$DepthEstimRs = ".\depthestim.rs",
    [switch]$UsePytorch
)

$ErrorActionPreference = "Stop"

$ProjectDir = ".\depthestim_runner"

if (-not (Test-Path $DepthEstimRs)) {
    Write-Error "File '$DepthEstimRs' not found. Place depthestim.rs in the current folder."
    exit 1
}

if (-not $UsePytorch -and -not (Test-Path ".\libtorch_cache\libtorch\lib")) {
    Write-Host "[Info] .\libtorch_cache\libtorch not found - switching to installed Python PyTorch (-UsePytorch)."
    $UsePytorch = $true
}

Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
Remove-Item Env:LIBTORCH -ErrorAction SilentlyContinue
Remove-Item Env:LIBTORCH_USE_PYTORCH -ErrorAction SilentlyContinue
Remove-Item Env:LIBTORCH_BYPASS_VERSION_CHECK -ErrorAction SilentlyContinue
Remove-Item Env:CC -ErrorAction SilentlyContinue
Remove-Item Env:CXX -ErrorAction SilentlyContinue

if ($UsePytorch) {
    $pyScript = @'
import os, sys, glob, shutil, torch
ver = torch.__version__.split("+")[0].split(".")
mm = f"{ver[0]}.{ver[1]}"
tch_map = {"2.4": "0.17", "2.5": "0.18", "2.6": "0.19", "2.7": "0.20"}
tch_ver = tch_map.get(mm, "0.20")

# Auto-fix known MSVC LNK2019 on c10::ValueError with Windows ROCm / PyTorch 2.7+ wheels (creates .bak first)
exc_h = os.path.join(os.path.dirname(torch.__file__), "include", "c10", "util", "Exception.h")
patched = "no"
if os.path.isfile(exc_h):
    txt = open(exc_h, encoding="utf-8").read()
    if "class C10_API ValueError" in txt:
        bak = exc_h + ".bak"
        if not os.path.exists(bak):
            shutil.copy2(exc_h, bak)
        open(exc_h, "w", encoding="utf-8").write(txt.replace("class C10_API ValueError", "class ValueError"))
        patched = "yes"

sp = os.path.dirname(os.path.dirname(torch.__file__))
dirs = {
    os.path.join(os.path.dirname(torch.__file__), "lib"),
    os.path.join(sys.prefix, "Library", "bin"),
    sys.prefix,
}
dirs.update(os.path.dirname(p) for p in glob.glob(os.path.join(sp, "*rocm*", "**", "*.dll"), recursive=True))
dirs.update(os.path.dirname(p) for p in glob.glob(os.path.join(sp, "torch*", "**", "*.dll"), recursive=True))
dll_path = ";".join(sorted(d for d in dirs if os.path.isdir(d)))
hip_ver = torch.version.hip or "none"
print(tch_ver + ":::" + dll_path + ":::" + torch.__version__ + ":::" + hip_ver + ":::" + patched)
'@
    $pyInfo = ($pyScript | python -).Trim()
    $parts = $pyInfo -split ":::"
    $TchVersion = $parts[0]
    $LibtorchLib = $parts[1]
    $TorchVer = $parts[2]
    $HipVer = $parts[3]
    $Patched = $parts[4]

    $env:LIBTORCH_USE_PYTORCH = "1"
    $env:LIBTORCH_BYPASS_VERSION_CHECK = "1"
    Write-Host "[PyTorch] Version: $TorchVer (HIP/ROCm: $HipVer) -> tch = $TchVersion"
    if ($Patched -eq "yes") {
        Write-Host "[PyTorch] Applied MSVC c10::ValueError fix in c10/util/Exception.h (backup saved as Exception.h.bak)"
    }
} else {
    $LibtorchDir = (Resolve-Path ".\libtorch_cache\libtorch").Path
    $LibtorchLib = Join-Path $LibtorchDir "lib"
    $TchVersion = "0.17"
    $env:LIBTORCH = $LibtorchDir
    Write-Host "[LibTorch] Using local cache: $LibtorchDir (tch = $TchVersion)"
}

$SrcDir = Join-Path $ProjectDir "src"
New-Item -ItemType Directory -Force -Path $SrcDir | Out-Null
Copy-Item -Force $DepthEstimRs (Join-Path $SrcDir "depthestim.rs")

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$ProjectAbs = (Resolve-Path $ProjectDir).Path

[System.IO.File]::WriteAllText((Join-Path $ProjectAbs ".libtorch_lib_path"), $LibtorchLib, $utf8NoBom)

$CargoToml = @"
[package]
name = "depthestim_runner"
version = "0.1.0"
edition = "2021"

[dependencies]
tch = { version = "$TchVersion", default-features = false }
"@
$CargoTomlPath = Join-Path $ProjectAbs "Cargo.toml"
if (-not (Test-Path $CargoTomlPath) -or ([System.IO.File]::ReadAllText($CargoTomlPath) -ne $CargoToml)) {
    [System.IO.File]::WriteAllText($CargoTomlPath, $CargoToml, $utf8NoBom)
}

$MainRs = @'
mod depthestim;

use std::collections::HashMap;
use std::time::Instant;
use tch::{Device, TchError, Tensor};
use depthestim::{DepthEstim, DepthEstimConfig};

// On Windows, MSVC drops unused DLL imports (torch_hip.dll / torch_cuda.dll),
// so ATen GPU kernels are not registered unless we explicitly load the DLL at startup.
#[cfg(target_os = "windows")]
extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut std::ffi::c_void;
}

fn load_tensor_map(path: &str, device: Device) -> Result<HashMap<String, Tensor>, TchError> {
    let pairs = Tensor::load_multi(path)?;
    Ok(pairs.into_iter().map(|(k, v)| (k, v.to_device(device))).collect())
}

fn main() -> Result<(), TchError> {
    #[cfg(target_os = "windows")]
    unsafe {
        for dll in [
            b"c10_hip.dll\0".as_slice(),
            b"torch_hip.dll\0".as_slice(),
            b"c10_cuda.dll\0".as_slice(),
            b"torch_cuda.dll\0".as_slice(),
        ] {
            let handle = LoadLibraryA(dll.as_ptr());
            if !handle.is_null() {
                let name = std::str::from_utf8(&dll[..dll.len() - 1]).unwrap_or("");
                println!("[Rust DepthEstim] Loaded GPU backend DLL: {name}");
            }
        }
    }

    let device = Device::cuda_if_available();
    println!(
        "[Rust DepthEstim] CUDA/ROCm: {}, cuDNN/MIOpen: {}, Device: {:?}",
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
        .expect("Missing parameter 'tensor' in empty_text_embed.pt")
        .set_requires_grad(false);

    let mut model = DepthEstim::new(
        backend,
        depthestim::DdimScheduler::marigold_default(device),
        empty_text_embed,
        config,
    );

    let mut inputs = load_tensor_map(&format!("{io_dir}/inputs.pt"), device)?;
    let y1 = inputs.remove("y1").expect("Missing y1");
    let y2 = inputs.remove("y2").expect("Missing y2");
    let k1 = inputs.remove("k1").expect("Missing k1");
    let k2 = inputs.remove("k2").expect("Missing k2");
    let t_1_to_2 = inputs.remove("t_1_to_2").expect("Missing t_1_to_2");

    println!(
        "[Rust DepthEstim] Start: shape={:?}, steps={num_steps}, ensemble={ensemble_size}, lr_latent={lr_latent}",
        y1.size()
    );
    let t0 = Instant::now();

    let pred_depth = model.forward(&y1, &y2, &k1, &k2, &t_1_to_2, num_steps, ensemble_size, None)?;

    println!(
        "[Rust DepthEstim] Done in {:.3} s. Output: {:?}",
        t0.elapsed().as_secs_f64(),
        pred_depth.size()
    );

    let out_path = format!("{io_dir}/pred_depth.pt");
    Tensor::save_multi(&[("pred_depth", &pred_depth.to_device(Device::Cpu))], &out_path)?;
    println!("[Rust DepthEstim] Depth map saved to {out_path}");
    Ok(())
}
'@
[System.IO.File]::WriteAllText((Join-Path (Join-Path $ProjectAbs "src") "main.rs"), $MainRs, $utf8NoBom)

$env:PATH = "$LibtorchLib;$env:PATH"

Write-Host "[Cargo] Building depthestim_runner.exe (--release, default-features = false)..."
Push-Location $ProjectDir
try {
    cargo build --release
    if ($LASTEXITCODE -ne 0) {
        throw "Cargo build failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

Write-Host "[OK] Built binary: $(Resolve-Path (Join-Path $ProjectDir 'target\release\depthestim_runner.exe'))"
