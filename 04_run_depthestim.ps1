# Step 4 (Windows PowerShell): Run compiled depthestim_runner.exe with full DLL PATH (torch + rocm).
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\04_run_depthestim.ps1
#   powershell -ExecutionPolicy Bypass -File .\04_run_depthestim.ps1 -NumSteps 15 -EnsembleSize 1 -LrLatent 0.01 -VaeCheckpoint 1

param(
    [int]$NumSteps = 15,
    [int]$EnsembleSize = 1,
    [double]$LrLatent = 0.01,
    [int]$VaeCheckpoint = 1,
    [string]$TsDir = ".\marigold_ts",
    [string]$IoDir = ".\depthestim_io"
)

$ErrorActionPreference = "Stop"

$Binary = ".\depthestim_runner\target\release\depthestim_runner.exe"
if (-not (Test-Path $Binary)) {
    Write-Error "Binary '$Binary' not found. Run .\03_build_rust.ps1 first."
    exit 1
}

$PathHint = ".\depthestim_runner\.libtorch_lib_path"
if (Test-Path $PathHint) {
    $LibtorchLib = (Get-Content $PathHint -Raw).Trim()
} else {
    $LibtorchLib = (Resolve-Path ".\libtorch_cache\libtorch\lib").Path
}

$env:PATH = "$LibtorchLib;$env:PATH"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:PYTORCH_JIT_USE_NVRTC = "0"

$TsAbs = (Resolve-Path $TsDir).Path
$IoAbs = (Resolve-Path $IoDir).Path
$BinAbs = (Resolve-Path $Binary).Path

& $BinAbs $TsAbs $IoAbs $NumSteps $EnsembleSize $LrLatent $VaeCheckpoint
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
