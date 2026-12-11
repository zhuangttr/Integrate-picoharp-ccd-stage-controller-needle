<#
.SYNOPSIS
    QD Single-Photon Finder — 新規 Windows PC 向けワンコマンド導入スクリプト
.DESCRIPTION
    1. Python 3.10+ の検出と .venv 仮想環境の作成
    2. requirements.txt の導入（およびローカル Thorlabs TSI SDK があれば自動導入）
    3. check_environment.py による DLL / ドライバ / COM ポート診断
    4. オフスクリーン全自動テスト (pytest) の実行
#>
param(
    [switch]$SkipTests,
    [switch]$ProbeHardware
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== [1/4] Python 3.10+ の検出 ===" -ForegroundColor Cyan
$pyCmd = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    $pyVer = & py -3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
    if ($LASTEXITCODE -eq 0) { $pyCmd = @("py", "-3") }
}
if (-not $pyCmd -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $pyCmd = @("python")
}
if (-not $pyCmd) {
    Write-Error "Python 3.10 以上が見つかりません。https://www.python.org/downloads/ からインストールしてください。"
    exit 1
}

$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "=== [2/4] 仮想環境 (.venv) を作成中 ===" -ForegroundColor Cyan
    if ($pyCmd.Length -eq 2) {
        & $pyCmd[0] $pyCmd[1] -m venv .venv
    } else {
        & $pyCmd[0] -m venv .venv
    }
}

Write-Host "=== [2/4] Python 依存パッケージをインストール中 ===" -ForegroundColor Cyan
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install -r requirements.txt

# Thorlabs TSI SDK のローカルアーカイブがあれば任意で導入（DCx カメラは uc480_64.dll で動作するため失敗しても継続）
$tsiZip = "C:\Program Files\Thorlabs\Scientific Imaging\Scientific Camera Support\Scientific_Camera_Interfaces.zip"
if (Test-Path $tsiZip) {
    $hasTsi = & $venvPy -c "import importlib.util; print(1 if importlib.util.find_spec('thorlabs_tsi_sdk') else 0)" 2>$null
    if ($hasTsi -ne "1") {
        Write-Host "[INFO] Thorlabs TSI SDK ローカルアーカイブを検出。導入を試行します..." -ForegroundColor Yellow
        $tmpDir = Join-Path $env:TEMP "thorlabs_tsi_extract"
        try {
            if (Test-Path $tmpDir) { Remove-Item $tmpDir -Recurse -Force }
            Expand-Archive -Path $tsiZip -DestinationPath $tmpDir -Force
            $innerZip = Get-ChildItem $tmpDir -Recurse -Filter "thorlabs_tsi_camera_python_sdk_package.zip" | Select-Object -First 1
            if ($innerZip) {
                & $venvPy -m pip install $innerZip.FullName
            }
        } catch {
            Write-Warning "TSI SDK 自動導入をスキップしました（DCC1545M 等の DCx カメラは uc480_64.dll で動作します）。"
        } finally {
            if (Test-Path $tmpDir) { Remove-Item $tmpDir -Recurse -Force -ErrorAction SilentlyContinue }
        }
    }
}

Write-Host "=== [3/4] 環境・ドライバ・COMポート診断 ===" -ForegroundColor Cyan
if ($ProbeHardware) {
    & $venvPy check_environment.py --probe-hw
} else {
    & $venvPy check_environment.py
}

if (-not $SkipTests) {
    Write-Host "=== [4/4] 自動テスト (pytest) を実行中 ===" -ForegroundColor Cyan
    $env:QT_QPA_PLATFORM = "offscreen"
    & $venvPy -m pytest -v
    if ($LASTEXITCODE -ne 0) {
        Write-Error "テストに失敗しました。上記ログを確認してください。"
        exit $LASTEXITCODE
    }
}

Write-Host "`n導入完了！起動コマンド: .\setup_and_run.bat または .\setup_and_run.bat --sim" -ForegroundColor Green
