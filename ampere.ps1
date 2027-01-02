# AMPERE Windows entry point (PowerShell counterpart to ampere.sh).
# Honors AMPERE_CACHE, AMPERE_QUANT_DIR, AE_ARCH, ROCM_PATH / HIP_PATH, and TEMP / TMP.
param(
    [Parameter(Position = 0)]
    [string]$Command = "run",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

foreach ($d in @($env:AMPERE_CACHE, $env:AMPERE_QUANT_DIR, $env:TEMP)) {
    if ($d) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
}

switch ($Command) {
    "engine-build" {
        & "$Root\engine\build_win.ps1" @Rest
        exit $LASTEXITCODE
    }
    "vision-build" {
        & "$Root\engine\build_vision_win.ps1" @Rest
        exit $LASTEXITCODE
    }
    "dflash2" {
        & python -m ampere.dflash2 setup @Rest
        exit $LASTEXITCODE
    }
    "plan" {
        & python -m ampere plan @Rest
        exit $LASTEXITCODE
    }
    "run" {
        $dll = "$Root\engine\build\ampere_engine.dll"
        if (-not (Test-Path $dll)) {
            Write-Host "[ampere] ampere_engine.dll missing, building..." -ForegroundColor Cyan
            & "$Root\engine\build_win.ps1"
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
        & python -m ampere run @Rest
        exit $LASTEXITCODE
    }
    default {
        & python -m ampere $Command @Rest
        exit $LASTEXITCODE
    }
}
