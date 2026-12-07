[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateRange(1, 65535)]
    [int]$Port,

    [Parameter(Mandatory)]
    [ValidateRange(1, [int]::MaxValue)]
    [int]$BackendProcessId,

    [Parameter(Mandatory)]
    [string]$StartupLogPath,

    [ValidateRange(1, 3600)]
    [int]$SoftWarningSeconds = 90,

    [ValidateRange(1, 3600)]
    [int]$HardTimeoutSeconds = 300,

    [ValidateRange(50, 60000)]
    [int]$PollIntervalMilliseconds = 1000,

    [ValidateRange(1, 30)]
    [int]$HealthRequestTimeoutSeconds = 2
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Exit codes are stable for LAUNCH_APP.bat: 0=READY, 10=process exited,
# 20=timeout after a final health check, 30=unexpected helper failure.
$ReadyExitCode = 0
$BackendProcessExitedExitCode = 10
$StartupTimeoutExitCode = 20
$InternalCheckFailureExitCode = 30

function Write-StartupDiagnostic {
    param([Parameter(Mandatory)][string]$Message)

    $logDirectory = Split-Path -Parent $StartupLogPath
    if ($logDirectory) { New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null }
    Add-Content -LiteralPath $StartupLogPath -Value "[$([DateTime]::Now.ToString('s'))] $Message" -Encoding utf8
}

function Test-FleetMinerHealth {
    try {
        $response = Invoke-WebRequest -UseBasicParsing -TimeoutSec $HealthRequestTimeoutSeconds -Uri "http://127.0.0.1:$Port/api/health"
        return $response.StatusCode -eq 200
    }
    catch {
        return $false
    }
}

function Test-BackendProcessAlive {
    return $null -ne (Get-Process -Id $BackendProcessId -ErrorAction SilentlyContinue)
}

try {
    if ($SoftWarningSeconds -gt $HardTimeoutSeconds) {
        throw "SoftWarningSeconds cannot exceed HardTimeoutSeconds."
    }
    $startupStopwatch = [System.Diagnostics.Stopwatch]::StartNew()
    $softWarningLogged = $false
    while ($true) {
        if (Test-FleetMinerHealth) { exit $ReadyExitCode }
        if (-not (Test-BackendProcessAlive)) {
            Write-StartupDiagnostic "Backend owner process exited before Fleet Miner became ready."
            exit $BackendProcessExitedExitCode
        }
        if (-not $softWarningLogged -and $startupStopwatch.Elapsed.TotalSeconds -ge $SoftWarningSeconds) {
            Write-StartupDiagnostic "Startup is taking longer than usual; Fleet Miner is still starting."
            $softWarningLogged = $true
        }
        if ($startupStopwatch.Elapsed.TotalSeconds -ge $HardTimeoutSeconds) {
            if (Test-FleetMinerHealth) { exit $ReadyExitCode }
            Write-StartupDiagnostic "Fleet Miner did not become ready before the hard startup timeout."
            exit $StartupTimeoutExitCode
        }
        Start-Sleep -Milliseconds $PollIntervalMilliseconds
    }
}
catch {
    try { Write-StartupDiagnostic "Readiness helper failed: $($_.Exception.Message)" } catch {}
    exit $InternalCheckFailureExitCode
}
