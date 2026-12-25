param(
    [switch]$Force
)
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$src = Join-Path $scriptDir "StageBtHub.cs"
$out = Join-Path $scriptDir "StageBtHub.exe"

if (-not $Force -and (Test-Path $out) -and ((Get-Item $out).LastWriteTimeUtc -ge (Get-Item $src).LastWriteTimeUtc)) {
    Write-Output "StageBtHub.exe is up to date: $out"
    exit 0
}

$csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
$refDir = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319"
$wm = "C:\Windows\System32\WinMetadata"

if (-not (Test-Path $csc)) {
    throw "csc.exe not found at $csc"
}

& $csc /nologo /target:exe /platform:x64 /optimize+ /out:$out `
    /r:"$refDir\System.Runtime.dll" `
    /r:"$refDir\System.Runtime.InteropServices.WindowsRuntime.dll" `
    /r:"$refDir\System.Web.Extensions.dll" `
    /r:"$wm\Windows.Devices.winmd" `
    /r:"$wm\Windows.Foundation.winmd" `
    /r:"$wm\Windows.Storage.winmd" `
    $src

if ($LASTEXITCODE -ne 0) {
    throw "StageBtHub build failed with exit code $LASTEXITCODE"
}

Write-Output "Built native x64 StageBtHub.exe: $out"
