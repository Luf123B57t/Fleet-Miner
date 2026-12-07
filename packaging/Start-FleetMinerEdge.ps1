[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$EdgeExecutable,
    [Parameter(Mandatory)][string]$ApplicationUrl,
    [Parameter(Mandatory)][string]$UserDataDirectory,
    [Parameter(Mandatory)][string]$StartupLogPath,
    [string]$LaunchStatusPath
)

$ErrorActionPreference = "Stop"
try {
    if (-not (Test-Path -LiteralPath $EdgeExecutable -PathType Leaf)) { throw "Edge executable was not found: $EdgeExecutable" }
    if ([string]::IsNullOrWhiteSpace($ApplicationUrl)) { throw "Fleet Miner application URL is required." }
    if ([string]::IsNullOrWhiteSpace($UserDataDirectory)) { throw "Fleet Miner Edge profile directory is required." }
    $edgeProcess = Start-Process -FilePath $EdgeExecutable -ArgumentList @("--app=$ApplicationUrl", ('--user-data-dir="{0}"' -f $UserDataDirectory), "--no-first-run") -PassThru
    if ($null -eq $edgeProcess) { throw "Fleet Miner Edge process creation failed." }
    if (-not [string]::IsNullOrWhiteSpace($LaunchStatusPath)) {
        [System.IO.File]::WriteAllText($LaunchStatusPath, "UI_OPENED$([Environment]::NewLine)", [System.Text.Encoding]::ASCII)
    }
    Add-Content -LiteralPath $StartupLogPath -Value "UI_OPENED"
    $edgeProcess.WaitForExit()
    exit 0
}
catch {
    Add-Content -LiteralPath $StartupLogPath -Value "Fleet Miner Edge launch failed: $($_.Exception.Message)"
    exit 20
}
