$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BinDir = Join-Path $Root "bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

$origPath = $env:PATH
$cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"

Write-Host "=== Building C++20 SIMD audio_dsp.dll ==="
if (Test-Path "C:\Strawberry\c\bin") { $env:PATH = "C:\Strawberry\c\bin;$origPath" }
$gpp = Get-Command g++ -ErrorAction Stop
$cppSrc = Join-Path $Root "audio_dsp.cpp"
$dllOut = Join-Path $BinDir "audio_dsp.dll"
& $gpp.Source -std=c++20 -O3 -shared -static -static-libgcc -static-libstdc++ -Wall -Wextra -o $dllOut $cppSrc
if ($LASTEXITCODE -ne 0) { throw "C++ build failed with exit code $LASTEXITCODE" }
Write-Host "Built: $dllOut"

Write-Host "=== Building Rust transcriber_rs.exe (self-contained rustup GNU toolchain) ==="
# Exclude Strawberry MinGW-w64 from PATH when invoking rustc/cargo to avoid CRT/linker mismatch.
$env:PATH = "$cargoBin;$env:SystemRoot\System32;$env:SystemRoot"
$cargo = Get-Command cargo -ErrorAction Stop
$rsDir = Join-Path $Root "transcriber_rs"
Push-Location $rsDir
try {
    & $cargo.Source build --release
    if ($LASTEXITCODE -ne 0) { throw "Rust build failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
    $env:PATH = $origPath
}
$rsBuilt = Join-Path $rsDir "target\release\transcriber_rs.exe"
$rsOut = Join-Path $BinDir "transcriber_rs.exe"
Copy-Item -Force $rsBuilt $rsOut
Write-Host "Built: $rsOut"

Write-Host "=== Building Rust tinyasr_rs.exe (vendored TinyASR INT4 Zipformer) ==="
$env:PATH = "$cargoBin;$env:SystemRoot\System32;$env:SystemRoot"
$tinyDir = Join-Path $Root "tinyasr_rs"
Push-Location $tinyDir
try {
    & $cargo.Source build --release
    if ($LASTEXITCODE -ne 0) { throw "TinyASR Rust build failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
    $env:PATH = $origPath
}
$tinyBuilt = Join-Path $tinyDir "target\release\tinyasr_rs.exe"
$tinyOut = Join-Path $BinDir "tinyasr_rs.exe"
Copy-Item -Force $tinyBuilt $tinyOut
Write-Host "Built: $tinyOut"
