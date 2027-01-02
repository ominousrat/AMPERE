# Builds AMPERE's CPU image encoder (build/cpu/bin/ampere_vision.dll) on Windows using MSVC + CMake.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$Llama = Join-Path $Root "third_party\llama.cpp"
if (-not (Test-Path (Join-Path $Llama "CMakeLists.txt"))) {
    $Pin = (Get-Content (Join-Path $Root "third_party\llama.cpp.pin")).Trim()
    Write-Host "[ampere] Fetching llama.cpp $Pin ..." -ForegroundColor Cyan
    git init -q $Llama
    git -C $Llama remote add origin https://github.com/ggml-org/llama.cpp.git 2>$null
    git -C $Llama fetch -q --depth 1 origin $Pin
    git -C $Llama checkout -q FETCH_HEAD
    git -C $Llama apply --whitespace=nowarn "..\..\patches\0002-gpu-resident-moe-cache.patch"
}

# Import MSVC environment via vswhere.exe if cl.exe is not already on PATH
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $SavedTemp = $env:TEMP; $SavedTmp = $env:TMP
    $VsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $VsPath = & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
    $VcVars = Join-Path $VsPath "VC\Auxiliary\Build\vcvars64.bat"
    Write-Host "[ampere] Loading MSVC environment from $VcVars" -ForegroundColor Cyan
    $envLines = cmd /c "`"$VcVars`" >nul 2>&1 && set"
    foreach ($line in $envLines) {
        if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "Env:$($matches[1])" -Value $matches[2] }
    }
    if ($SavedTemp) { $env:TEMP = $SavedTemp }
    if ($SavedTmp)  { $env:TMP  = $SavedTmp }
}

$Out = Join-Path $Root "build\cpu"
if (-not (Test-Path (Join-Path $Out "CMakeCache.txt"))) {
    Write-Host "[ampere] Configuring CPU llama.cpp (mtmd) in $Out ..." -ForegroundColor Cyan
    cmake -S $Llama -B $Out -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=ON
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "[ampere] Building mtmd target ..." -ForegroundColor Cyan
cmake --build $Out --target mtmd -j
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$BinDir = Join-Path $Out "bin"
$DllOut = Join-Path $BinDir "ampere_vision.dll"
$MtmdLib  = (Get-ChildItem $Out -Recurse -Filter "mtmd.lib"      | Select-Object -First 1).FullName
$LlamaLib = (Get-ChildItem $Out -Recurse -Filter "llama.lib"     | Select-Object -First 1).FullName
$GgmlLib  = (Get-ChildItem $Out -Recurse -Filter "ggml.lib"      | Select-Object -First 1).FullName
$BaseLib  = (Get-ChildItem $Out -Recurse -Filter "ggml-base.lib" | Select-Object -First 1).FullName

Write-Host "[ampere] Compiling engine\vision\vision.cpp -> $DllOut ..." -ForegroundColor Cyan
cl.exe /nologo /O2 /EHsc /std:c++17 /LD `
    /I"$Llama\include" /I"$Llama\ggml\include" /I"$Llama\tools\mtmd" `
    "$Root\engine\vision\vision.cpp" `
    /Fe:"$DllOut" /Fo:"$Out\vision.obj" `
    /link "$MtmdLib" "$LlamaLib" "$GgmlLib" "$BaseLib"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[ampere] Built $DllOut successfully!" -ForegroundColor Green
