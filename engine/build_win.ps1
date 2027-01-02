# Builds AMPERE native HIP engine (ampere_engine.dll) on Windows for RDNA3 (gfx11xx) / RDNA4 (gfx12xx).
param(
    [string]$Arch = $(if ($env:AE_ARCH) { $env:AE_ARCH } else { "" }),
    [string]$RocmPath = $(if ($env:ROCM_PATH) { $env:ROCM_PATH } elseif ($env:HIP_PATH) { $env:HIP_PATH } else { "" }),
    [switch]$Rebuild
)

$ErrorActionPreference = "Stop"
$EngineDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $EngineDir

# Locate hipcc.exe
$Candidates = @()
if ($RocmPath) { $Candidates += (Join-Path $RocmPath "bin\hipcc.exe") }
$Candidates += (Get-ChildItem "C:\Program Files\AMD\ROCm\*\bin\hipcc.exe" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | ForEach-Object { $_.FullName })
$InPath = Get-Command hipcc.exe -ErrorAction SilentlyContinue
if ($InPath) { $Candidates += $InPath.Source }

$Hipcc = $Candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
if (-not $Hipcc) {
    Write-Error "hipcc.exe not found. Install AMD HIP SDK for Windows (https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html) or pass -RocmPath."
    exit 1
}
$RocmBin = Split-Path -Parent $Hipcc
$RocmRoot = Split-Path -Parent $RocmBin
$env:ROCM_PATH = $RocmRoot
$env:HIP_PATH  = $RocmRoot
$env:PATH = "$RocmBin;$env:PATH"

# Auto-detect GPU target architecture via hipInfo.exe when not explicitly set
if (-not $Arch) {
    $HipInfo = Join-Path $RocmBin "hipInfo.exe"
    if (Test-Path $HipInfo) {
        $match = & $HipInfo 2>$null | Select-String -Pattern 'gcnArchName:\s*(\S+)' | Select-Object -First 1
        if ($match) {
            $Arch = ($match.Matches[0].Groups[1].Value -split ':')[0]
        }
    }
    if (-not $Arch) { $Arch = "gfx1200" }
}
Write-Host "[ampere] Using hipcc: $Hipcc (arch=$Arch)" -ForegroundColor Cyan

# Import MSVC environment via vswhere.exe if cl.exe is not already on PATH
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $SavedTemp = $env:TEMP
    $SavedTmp  = $env:TMP
    $VcVars = $null
    $VsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $VsWhere) {
        $VsPath = & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($VsPath) {
            $cand = Join-Path $VsPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $cand) { $VcVars = $cand }
        }
    }
    if (-not $VcVars) {
        Write-Error "MSVC Build Tools (vcvars64.bat) not found. Install Visual Studio Build Tools with the C++ Desktop workload."
        exit 1
    }
    Write-Host "[ampere] Loading MSVC environment from $VcVars" -ForegroundColor Cyan
    $envLines = cmd /c "`"$VcVars`" >nul 2>&1 && set"
    foreach ($line in $envLines) {
        if ($line -match '^([^=]+)=(.*)$') {
            Set-Item -Path "Env:$($matches[1])" -Value $matches[2]
        }
    }
    if ($SavedTemp) { $env:TEMP = $SavedTemp }
    if ($SavedTmp)  { $env:TMP  = $SavedTmp }
}

New-Item -ItemType Directory -Force -Path "build" | Out-Null

$Units = @("kernels", "mega", "mega8", "batch", "engine")
$ExtraFlags = if ($env:AE_CFLAGS) { $env:AE_CFLAGS -split '\s+' } else { @() }
$Headers = Get-ChildItem "src\*.hpp"
$NewestHeader = ($Headers | Sort-Object LastWriteTime -Descending | Select-Object -First 1).LastWriteTime

foreach ($u in $Units) {
    $src = "src\$u.hip"
    $obj = "build\$u.obj"
    $srcTime = (Get-Item $src).LastWriteTime
    $needBuild = $Rebuild -or (-not (Test-Path $obj)) -or ((Get-Item $obj).LastWriteTime -lt $srcTime) -or ((Get-Item $obj).LastWriteTime -lt $NewestHeader)
    if (-not $needBuild) {
        Write-Host "[ampere] Up to date: $obj (skipping)" -ForegroundColor DarkGray
        continue
    }
    Write-Host "[ampere] Compiling $src -> $obj ..." -ForegroundColor Cyan
    $args = @(
        "-O3", "-std=c++20",
        "--offload-arch=$Arch",
        "-DAE_BUILD_DLL",
        "-D_CRT_SECURE_NO_WARNINGS"
    ) + $ExtraFlags + @("-c", $src, "-o", $obj)
    & $Hipcc @args
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed compiling $src (exit $LASTEXITCODE)"
        exit $LASTEXITCODE
    }
}

Write-Host "[ampere] Linking build\ampere_engine.dll ..." -ForegroundColor Cyan
$Objs = $Units | ForEach-Object { "build\$_.obj" }
& $Hipcc "--offload-arch=$Arch" -shared @Objs -o "build\ampere_engine.dll"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed linking ampere_engine.dll (exit $LASTEXITCODE)"
    exit $LASTEXITCODE
}

Write-Host "[ampere] Built $EngineDir\build\ampere_engine.dll successfully!" -ForegroundColor Green
