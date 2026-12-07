[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$PythonExecutable,
    [Parameter(Mandatory)][string]$ApplicationDirectory,
    [Parameter(Mandatory)][ValidateRange(1, 65535)][int]$Port,
    [Parameter(Mandatory)][string]$StandardOutputLogPath,
    [Parameter(Mandatory)][string]$StandardErrorLogPath
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path -LiteralPath $PythonExecutable -PathType Leaf)) { throw "Python executable was not found: $PythonExecutable" }
if (-not (Test-Path -LiteralPath $ApplicationDirectory -PathType Container)) { throw "Application directory was not found: $ApplicationDirectory" }
$applicationSourceDirectory = Join-Path $ApplicationDirectory "src"
$backendArguments = @("-m", "uvicorn", "--app-dir", ('"{0}"' -f $applicationSourceDirectory), "fleet_miner.api.main:app", "--host", "127.0.0.1", "--port", $Port.ToString([System.Globalization.CultureInfo]::InvariantCulture))
$backendProcess = Start-Process -FilePath $PythonExecutable -ArgumentList $backendArguments -WorkingDirectory $ApplicationDirectory -WindowStyle Hidden -RedirectStandardOutput $StandardOutputLogPath -RedirectStandardError $StandardErrorLogPath -PassThru
if ($null -eq $backendProcess) { throw "Fleet Miner backend process creation failed." }
$backendProcess.Id
