param(
    [switch]$UninstallRuntime
)

$ErrorActionPreference = "Stop"
$BackupDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $BackupDir
$FilesRoot = Join-Path $BackupDir "files"

Write-Host "[Restore] Restoring files from $FilesRoot to $RepoRoot ..."
Get-ChildItem -Path $FilesRoot -Recurse -File | ForEach-Object {
    $rel = $_.FullName.Substring($FilesRoot.Length).TrimStart('\', '/')
    $dest = Join-Path $RepoRoot $rel
    $destDir = Split-Path -Parent $dest
    if (-not (Test-Path $destDir)) {
        New-Item -ItemType Directory -Force -Path $destDir | Out-Null
    }
    Copy-Item -Path $_.FullName -Destination $dest -Force
    Write-Host "  Restored: $rel"
}

$NewFiles = @(
    "src\onnx_hand_tracker.py",
    "tests\test_onnx_hand_tracker.py",
    "models\palm_detection_mediapipe_2023feb.onnx",
    "models\handpose_estimation_mediapipe_2023feb.onnx"
)
foreach ($nf in $NewFiles) {
    $p = Join-Path $RepoRoot $nf
    if (Test-Path $p) {
        Remove-Item -Path $p -Force
        Write-Host "  Removed:  $nf"
    }
}

if ($UninstallRuntime) {
    Write-Host "[Restore] Uninstalling onnxruntime-directml / onnxruntime-gpu ..."
    python -m pip uninstall -y onnxruntime-directml onnxruntime-gpu | Out-Host
}

Write-Host "[Restore] Done. Workspace restored to pre-GPU state."
