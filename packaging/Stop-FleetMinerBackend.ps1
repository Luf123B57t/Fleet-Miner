[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateRange(1, [int]::MaxValue)][int]$BackendProcessId,
    [int]$TerminationTimeoutSeconds = 10,
    [Parameter(Mandatory)][string]$StartupLogPath
)

$ErrorActionPreference = "Stop"
function Test-BackendProcessExists { param([int]$ProcessId) $null -ne (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue) }
if (-not (Test-BackendProcessExists $BackendProcessId)) { exit 0 }
& taskkill.exe /F /T /PID $BackendProcessId | Out-Null
$deadline = [DateTime]::UtcNow.AddSeconds($TerminationTimeoutSeconds)
while ((Test-BackendProcessExists $BackendProcessId) -and [DateTime]::UtcNow -lt $deadline) { Start-Sleep -Milliseconds 100 }
if (-not (Test-BackendProcessExists $BackendProcessId)) { exit 0 }
Add-Content -LiteralPath $StartupLogPath -Value "Backend process $BackendProcessId remained alive after forced cleanup."
exit 20
