# Start the Qwen4-35B-A3B XDNA 2 NPU OpenAI server (TriHelix v2.2 / zig-xdna v0.13.4).
# Zero-config: env vars override optional recipe.conf; auto-discovers .\bin & .\kernels,
# and auto-downloads missing .xdna weights from Hugging Face (or auto-forges from QWEN4_GGUF).
# Usage: .\start.ps1 [-Foreground]

param([switch]$Foreground)

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot
$ConfFile = Join-Path $RepoRoot "recipe.conf"
$LogFile = Join-Path $RepoRoot ".serve.log"
$ErrFile = Join-Path $RepoRoot ".serve.err.log"
$PidFile = Join-Path $RepoRoot ".serve.pid"

# 1. Load optional recipe.conf ONLY for variables not already set in the caller's environment
if (Test-Path $ConfFile) {
    Get-Content $ConfFile | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#")) {
            $idx = $line.IndexOf("=")
            if ($idx -gt 0) {
                $k = $line.Substring(0, $idx).Trim()
                $v = $line.Substring($idx + 1).Trim().Trim('"').Trim("'")
                if (-not [System.Environment]::GetEnvironmentVariable($k, "Process")) {
                    [System.Environment]::SetEnvironmentVariable($k, $v, "Process")
                }
            }
        }
    }
}

function Get-Cfg($names, $default) {
    foreach ($n in $names) {
        $v = [System.Environment]::GetEnvironmentVariable($n, "Process")
        if ($v) { return $v }
    }
    return $default
}

$HostAddr = Get-Cfg @("HOST", "ZIG_XDNA_HOST") "0.0.0.0"
$Port = Get-Cfg @("PORT", "ZIG_XDNA_PORT") "8080"
$ModelDir = Get-Cfg @("MODEL_DIR") (Join-Path $RepoRoot "models\qwen4-35b-a3b")
$HfRepo = Get-Cfg @("HF_REPO") "hutubros-lab/Qwen4-35B-A3B-XDNA2"
$AutoDownload = Get-Cfg @("AUTO_DOWNLOAD") "1"
$UseEngram = Get-Cfg @("ENGRAM") "1"
$UseDflash = Get-Cfg @("DFLASH") "1"

$defaults = @{
    "ZIG_XDNA_THREADS" = (Get-Cfg @("THREADS", "ZIG_XDNA_THREADS") "16")
    "ZIG_XDNA_DENSE_Q8" = "1"
    "ZIG_XDNA_PIN_MOE" = "1"
    "ZIG_XDNA_DFLASH_LM_CHUNKS" = "4"
    "ZIG_XDNA_MTP_K" = "1"
    "ZIG_XDNA_MTP_LM_CHUNKS" = "8"
    "ZIG_XDNA_LM_NPU_CHUNKS" = "10"
    "ZIG_XDNA_QKV_MODE" = "2"
    "ZIG_XDNA_HC_INT4" = "0"
    "ZIG_XDNA_VK_PREFILL" = (Get-Cfg @("VK_PREFILL", "ZIG_XDNA_VK_PREFILL") "1")
    "ZIG_XDNA_VK_QKV_PCT" = "88"
    "ZIG_XDNA_VK_OUT_PCT" = "88"
    "ZIG_XDNA_VK_MOE_PCT" = "72"
    "ZIG_XDNA_GATHER_EARLY" = (Get-Cfg @("GATHER_EARLY", "ZIG_XDNA_GATHER_EARLY") "1")
    "ZIG_XDNA_CTX" = (Get-Cfg @("CTX", "ZIG_XDNA_CTX") "65536")
    "ZIG_XDNA_MAX_TOKENS" = "16384"
    "ZIG_XDNA_THINK" = (Get-Cfg @("THINK", "ZIG_XDNA_THINK") "0")
    "ZIG_XDNA_THINK_AS_CONTENT" = "1"
    "ZIG_XDNA_LIVE_LOG" = "1"
    "ZIG_XDNA_SUFFIX_DRAFT" = "1"
}
foreach ($kv in $defaults.GetEnumerator()) {
    if (-not [System.Environment]::GetEnvironmentVariable($kv.Key, "Process")) {
        [System.Environment]::SetEnvironmentVariable($kv.Key, $kv.Value, "Process")
    }
}

# 2. Check if already running on this specific PORT
try {
    $resp = Invoke-RestMethod -Uri "http://127.0.0.1:${Port}/health" -TimeoutSec 1
    Write-Host "[recipe] Already running at http://127.0.0.1:${Port} -> $($resp | ConvertTo-Json -Compress)"
    exit 0
} catch {}

# 3. Auto-discover engine binary, hrx.dll, and XDNA 2 kernels
$Exe = Get-Cfg @("ZIG_XDNA_EXE", "TRIHELIX_BIN") ""
if (-not $Exe) {
    foreach ($cand in @(
        (Join-Path $RepoRoot "bin\trihelix.exe"),
        (Join-Path $RepoRoot "bin\zig-xdna.exe")
    )) {
        if (Test-Path $cand) { $Exe = $cand; break }
    }
}
if (-not $Exe) {
    Write-Error "Engine binary not found. Set ZIG_XDNA_EXE / TRIHELIX_BIN or place zig-xdna.exe in .\bin\"
    exit 1
}

if (-not $env:HRX_DLL -and (Test-Path (Join-Path $RepoRoot "bin\hrx.dll"))) {
    $env:HRX_DLL = Join-Path $RepoRoot "bin\hrx.dll"
}
if (-not $env:ZIG_XDNA_UNIV_B4_DIR -and (Test-Path (Join-Path $RepoRoot "kernels\build-univ-b4"))) {
    $env:ZIG_XDNA_UNIV_B4_DIR = Join-Path $RepoRoot "kernels\build-univ-b4"
}
if (-not $env:ZIG_XDNA_UNIV_B16_DIR -and (Test-Path (Join-Path $RepoRoot "kernels\build-univ-b16"))) {
    $env:ZIG_XDNA_UNIV_B16_DIR = Join-Path $RepoRoot "kernels\build-univ-b16"
}

function Fetch-HfFile($fname) {
    New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
    Write-Host "[recipe] Downloading $fname from $HfRepo -> $ModelDir..."
    if (Get-Command hf -ErrorAction SilentlyContinue) {
        & hf download $HfRepo $fname --local-dir $ModelDir
    } elseif (Get-Command huggingface-cli -ErrorAction SilentlyContinue) {
        & huggingface-cli download $HfRepo $fname --local-dir $ModelDir
    } else {
        Write-Error "Missing huggingface CLI ('hf' or 'huggingface-cli'). Install with: pip install huggingface_hub"
        exit 1
    }
}

# 4. Auto-discover, auto-forge, or auto-download models
$ModelFile = Get-Cfg @("QWEN4_MODEL") (Join-Path $ModelDir "Qwen4-35B-A3B-v2.xdna")
if (-not (Test-Path $ModelFile)) {
    if ($env:QWEN4_GGUF -and (Test-Path $env:QWEN4_GGUF)) {
        $ForgeExe = Join-Path (Split-Path $Exe -Parent) "trihelix-forge.exe"
        if (-not (Test-Path $ForgeExe)) { $ForgeExe = Join-Path (Split-Path $Exe -Parent) "xdna-forge.exe" }
        if (Test-Path $ForgeExe) {
            New-Item -ItemType Directory -Force -Path (Split-Path $ModelFile -Parent) | Out-Null
            Write-Host "[recipe] Auto-forging $ModelFile from $($env:QWEN4_GGUF)..."
            & $ForgeExe quantize $env:QWEN4_GGUF $ModelFile
        }
    }
    if (-not (Test-Path $ModelFile)) {
        if ($AutoDownload -eq "1") { Fetch-HfFile "Qwen4-35B-A3B-v2.xdna" }
        else { Write-Error "Missing model $ModelFile"; exit 1 }
    }
}

if ($UseDflash -eq "1") {
    $DflashFile = Get-Cfg @("ZIG_XDNA_DFLASH") (Join-Path $ModelDir "Qwen4-DFlash2.xdna")
    if (-not (Test-Path $DflashFile) -and $AutoDownload -eq "1") { Fetch-HfFile "Qwen4-DFlash2.xdna" }
    if (Test-Path $DflashFile) { $env:ZIG_XDNA_DFLASH = $DflashFile }
}

if ($UseEngram -eq "1") {
    $Engram = Get-Cfg @("QWEN4_ENGRAM_GGUF") (Join-Path $ModelDir "Qwen4-35B-A3B-engram-Q8_0.gguf_file")
    if (-not (Test-Path $Engram) -and $AutoDownload -eq "1") { Fetch-HfFile "Qwen4-35B-A3B-engram-Q8_0.gguf_file" }
} else {
    $Engram = "none"
}

if (-not $env:ZIG_XDNA_UNIV_B4_DIR) {
    Write-Error "XDNA 2 B4 kernel directory not found. Set ZIG_XDNA_UNIV_B4_DIR or place kernels in .\kernels\build-univ-b4\"
    exit 1
}
if ($Foreground) {
    & $Exe serve $env:ZIG_XDNA_UNIV_B4_DIR $ModelFile $Engram $Port $HostAddr
    exit $LASTEXITCODE
}

Write-Host "[recipe] Starting Qwen4-35B-A3B (TriHelix / XDNA 2 NPU) on ${HostAddr}:${Port} (log: $LogFile)..."
$proc = Start-Process -FilePath $Exe `
    -ArgumentList "serve", "`"$($env:ZIG_XDNA_UNIV_B4_DIR)`"", "`"$ModelFile`"", "`"$Engram`"", $Port, $HostAddr `
    -WindowStyle Hidden `
    -PassThru `
    -RedirectStandardOutput $LogFile `
    -RedirectStandardError $ErrFile
$proc.Id | Out-File -FilePath $PidFile -Encoding ascii

for ($i = 0; $i -lt 45; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:${Port}/health" -TimeoutSec 1
        Write-Host "[recipe] READY at http://127.0.0.1:${Port}/v1 -> $($resp | ConvertTo-Json -Compress)"
        Write-Host "[recipe] Stop anytime with: .\stop.ps1"
        exit 0
    } catch {
        Start-Sleep -Seconds 1
    }
}

Write-Error "[recipe] Timed out waiting for /health on port ${Port}. Check $LogFile"
exit 1
