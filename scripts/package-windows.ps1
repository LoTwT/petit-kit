<#
.SYNOPSIS
    Build a self-contained Windows x64 portable package of petit-kit.
.DESCRIPTION
    Cleans stale output artifacts, runs `nsh package app --target windows --out app/.nsh/out`,
    removes any asset-less setup installer produced by Inno Setup, synchronizes the locked
    ONNX models, bundled pure-CPU Windows x64 ONNX Runtime binaries/licenses, and optional
    cooking template README into `app/.nsh/out/petit-kit/assets/`, verifies all 4 `.onnx`
    models and 2 `.dll` binaries exist and are non-empty, and repacks `app/.nsh/out/petit-kit.zip`.
#>

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$OutRoot = Join-Path $RepoRoot "app\.nsh\out"
$PkgDir = Join-Path $OutRoot "petit-kit"
$ZipPath = Join-Path $OutRoot "petit-kit.zip"
$SetupExePath = Join-Path $OutRoot "petit-kit-setup.exe"

Write-Host "[1/4] Cleaning stale output and packaging NSH Windows app..."
if (Test-Path -LiteralPath $PkgDir) {
    Remove-Item -LiteralPath $PkgDir -Recurse -Force
}
if (Test-Path -LiteralPath $ZipPath) {
    Remove-Item -LiteralPath $ZipPath -Force
}
if (Test-Path -LiteralPath $SetupExePath) {
    Remove-Item -LiteralPath $SetupExePath -Force
}

Push-Location $RepoRoot
try {
    & nsh package app --target windows --out $OutRoot
    if ($LASTEXITCODE -ne 0) {
        throw "nsh package app --target windows --out $OutRoot failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

if (Test-Path -LiteralPath $SetupExePath) {
    Write-Host "  Removing asset-less Inno Setup installer: $SetupExePath"
    Remove-Item -LiteralPath $SetupExePath -Force
}

if (-not (Test-Path -LiteralPath $PkgDir -PathType Container)) {
    throw "Expected packaged output directory not found: $PkgDir"
}

Write-Host "[2/4] Syncing locked runtime assets into $PkgDir\assets..."

$RequiredModels = @(
    "assets\models\inland\inland_seg.onnx",
    "assets\models\coastal\coastal_seg.onnx",
    "assets\models\fish\fish_det.onnx",
    "assets\models\coastal\reticle_cls.onnx"
)

$RequiredRuntimeFiles = @(
    "assets\runtime\win-x64\onnxruntime.dll",
    "assets\runtime\win-x64\onnxruntime_providers_shared.dll",
    "assets\runtime\win-x64\LICENSE",
    "assets\runtime\win-x64\ThirdPartyNotices.txt",
    "assets\runtime\win-x64\README.md"
)

$RequiredTemplateDocs = @(
    "assets\templates\cooking\README.md"
)

$AllCopyFiles = $RequiredModels + $RequiredRuntimeFiles + $RequiredTemplateDocs

foreach ($rel in $AllCopyFiles) {
    $src = Join-Path $RepoRoot $rel
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "Required source asset missing: $src"
    }
    $dst = Join-Path $PkgDir $rel
    $dstParent = Split-Path -Path $dst -Parent
    if (-not (Test-Path -LiteralPath $dstParent -PathType Container)) {
        New-Item -ItemType Directory -Path $dstParent -Force | Out-Null
    }
    Copy-Item -LiteralPath $src -Destination $dst -Force
}

Write-Host "[3/4] Verifying 4 ONNX models and 2 ONNX Runtime DLLs are present and non-empty..."

$BinaryCheckList = $RequiredModels + @(
    "assets\runtime\win-x64\onnxruntime.dll",
    "assets\runtime\win-x64\onnxruntime_providers_shared.dll"
)

foreach ($rel in $BinaryCheckList) {
    $target = Join-Path $PkgDir $rel
    if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
        throw "Verification failed: missing binary $target"
    }
    $item = Get-Item -LiteralPath $target
    if ($item.Length -le 0) {
        throw "Verification failed: empty (0-byte) binary $target"
    }
    Write-Host ("  OK  {0} ({1:N0} bytes)" -f $rel, $item.Length)
}

Write-Host "[4/4] Repacking portable archive -> $ZipPath..."
if (Test-Path -LiteralPath $ZipPath) {
    Remove-Item -LiteralPath $ZipPath -Force
}
Compress-Archive -Path $PkgDir -DestinationPath $ZipPath -Force

$zipItem = Get-Item -LiteralPath $ZipPath
Write-Host ("Done! Portable package ready: {0} ({1:N2} MiB)" -f $ZipPath, ($zipItem.Length / 1MB))
