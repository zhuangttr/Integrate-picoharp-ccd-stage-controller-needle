<#
.SYNOPSIS
    QD Single-Photon Finder — 新規 Windows PC 向けワンコマンド導入スクリプト
.DESCRIPTION
    1. Python 3.10+ (64-bit) の検出と .venv 仮想環境の作成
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
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}

function Test-PythonCandidate {
    param([string[]]$CmdParts)
    $exe = $CmdParts[0]
    $resolved = Get-Command $exe -ErrorAction SilentlyContinue
    if (-not $resolved) { return $null }
    if ($resolved.Source -and ($resolved.Source -like "*\WindowsApps\*")) { return $null }

    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $pyArgs = @()
        if ($CmdParts.Length -gt 1) {
            $pyArgs = $CmdParts[1..($CmdParts.Length - 1)]
        }
        $probeOutput = & $exe @pyArgs -c "import sys, struct; print(sys.version_info.major, sys.version_info.minor, sys.version_info.micro, struct.calcsize('P')*8, sep='.')" 2>$null
        $rc = $LASTEXITCODE
    } catch {
        return $null
    } finally {
        $ErrorActionPreference = $prevEap
    }

    if ($rc -ne 0 -or -not $probeOutput) { return $null }
    $line = ("$($probeOutput | Select-Object -Last 1)").Trim()
    $tokens = $line.Split('.')
    if ($tokens.Length -ne 4) { return $null }

    $verStr = "$($tokens[0]).$($tokens[1]).$($tokens[2])"
    try {
        $ver = [version]$verStr
    } catch {
        return $null
    }
    $bits = 0
    if (-not [int]::TryParse($tokens[3], [ref]$bits)) { return $null }

    if ($ver -ge [version]"3.10.0" -and $bits -eq 64) {
        return @{ Cmd = $CmdParts; Version = $verStr; Bits = $bits }
    }
    Write-Warning "検出した Python ($($CmdParts -join ' ')) は要件未達です (v$verStr, ${bits}-bit; Python 3.10+ 64-bit が必要)。"
    return $null
}

# OneDrive / LongPaths の事前警告（インストール自体は継続）
$oneDriveRoots = @($env:OneDrive, $env:OneDriveConsumer, $env:OneDriveCommercial) | Where-Object { $_ }
foreach ($od in $oneDriveRoots) {
    if ($PSScriptRoot.StartsWith($od, [System.StringComparison]::OrdinalIgnoreCase)) {
        Write-Warning "リポジトリが OneDrive 配下にあります ($PSScriptRoot)。.venv の同期負荷・ファイルロック (WinError 32) やパス長制限に注意してください。"
        break
    }
}
try {
    $lpVal = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -ErrorAction Stop).LongPathsEnabled
    if ($lpVal -ne 1 -and $PSScriptRoot.Length -ge 80) {
        Write-Warning "Windows の LongPathsEnabled が無効 ($lpVal) で、現在のパスが長めです ($($PSScriptRoot.Length) 文字)。MAX_PATH (260 文字) 超過リスクがあります。"
    }
} catch {
    # レジストリ参照不可の制限環境ではスキップ
}

Write-Host "=== [1/4] Python 3.10+ (64-bit) の検出 ===" -ForegroundColor Cyan
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$pyInfo = $null
if (-not (Test-Path $venvPy)) {
    foreach ($candidate in @(@("py", "-3"), @("python"))) {
        $pyInfo = Test-PythonCandidate -CmdParts $candidate
        if ($pyInfo) { break }
    }
    if (-not $pyInfo) {
        Write-Error "Python 3.10 以上 (64-bit) が見つかりません。https://www.python.org/downloads/ から 64-bit 版をインストールしてください。"
        exit 1
    }
    $pyCmd = $pyInfo.Cmd
    Write-Host "[OK] 検出: $($pyCmd -join ' ') (v$($pyInfo.Version), $($pyInfo.Bits)-bit)" -ForegroundColor Green

    Write-Host "=== [2/4] 仮想環境 (.venv) を作成中 ===" -ForegroundColor Cyan
    if ($pyCmd.Length -eq 2) {
        & $pyCmd[0] $pyCmd[1] -m venv .venv
    } else {
        & $pyCmd[0] -m venv .venv
    }
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $venvPy)) {
        Write-Error "仮想環境 (.venv) の作成に失敗しました (exit=$LASTEXITCODE)。"
        exit 1
    }
} else {
    $venvInfo = Test-PythonCandidate -CmdParts @($venvPy)
    if (-not $venvInfo) {
        Write-Error "既存の .venv ($venvPy) が破損しているか Python 3.10+ 64-bit 要件を満たしていません。.venv を削除して再実行してください。"
        exit 1
    }
    Write-Host "[OK] 既存の .venv を使用: v$($venvInfo.Version) ($($venvInfo.Bits)-bit)" -ForegroundColor Green
}

Write-Host "=== [2/4] Python 依存パッケージをインストール中 ===" -ForegroundColor Cyan
& $venvPy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    Write-Warning "pip のアップグレードに失敗しました (exit=$LASTEXITCODE)。現在の pip で継続します。"
}
& $venvPy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Error "requirements.txt のインストールに失敗しました (exit=$LASTEXITCODE)。"
    exit $LASTEXITCODE
}

# Thorlabs TSI SDK のローカルアーカイブがあれば任意で導入（DCx カメラは uc480_64.dll で動作するため失敗しても継続）
$tsiZip = "C:\Program Files\Thorlabs\Scientific Imaging\Scientific Camera Support\Scientific_Camera_Interfaces.zip"
if (Test-Path $tsiZip) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $hasTsi = & $venvPy -c "import importlib.util; print(1 if importlib.util.find_spec('thorlabs_tsi_sdk') else 0)" 2>$null
        $tsiCheckRc = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($tsiCheckRc -eq 0 -and ("$hasTsi").Trim() -ne "1") {
        Write-Host "[INFO] Thorlabs TSI SDK ローカルアーカイブを検出。導入を試行します..." -ForegroundColor Yellow
        $tmpDir = Join-Path $env:TEMP ("thorlabs_tsi_extract_" + $PID)
        try {
            if (Test-Path $tmpDir) { Remove-Item $tmpDir -Recurse -Force }
            Expand-Archive -Path $tsiZip -DestinationPath $tmpDir -Force
            $innerZip = Get-ChildItem $tmpDir -Recurse -Filter "thorlabs_tsi_camera_python_sdk_package.zip" | Select-Object -First 1
            if ($innerZip) {
                & $venvPy -m pip install $innerZip.FullName
                if ($LASTEXITCODE -ne 0) {
                    Write-Warning "TSI SDK の pip install に失敗しました (exit=$LASTEXITCODE)。DCx カメラは uc480_64.dll で動作します。"
                }
            } else {
                Write-Warning "TSI SDK アーカイブ内に Python パッケージ zip が見つかりませんでした。"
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
$checkExit = $LASTEXITCODE
if ($checkExit -ne 0) {
    Write-Warning "環境診断で [NG] 項目が検出されました (exit=$checkExit)。上記ログを確認してください。"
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

if ($checkExit -ne 0) {
    Write-Warning "`nセットアップは完了しましたが、環境診断で [NG] が残っています。解消後に起動してください。"
    exit $checkExit
}

Write-Host "`n導入完了！起動コマンド: .\setup_and_run.bat または .\setup_and_run.bat --sim" -ForegroundColor Green
