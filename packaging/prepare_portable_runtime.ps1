[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string]$OutputRoot,

    [Parameter(Mandatory)]
    [string]$HostPythonExe,

    # Python 3.11.15 publishes source-only releases; 3.11.9 is the official
    # CPython 3.11 release that still provides a Windows x64 embeddable ZIP.
    [string]$PythonVersion = "3.11.9",

    [string]$OpenClipCheckpoint,

    [string]$ExpectedOpenClipConfigHash = "2bb311c568b912bccc744ff9319b857106cc1059b36c16b3af2b1efdb69d8254",

    [switch]$ForceRebuild
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Test-ValidZip([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    try {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $archive = [System.IO.Compression.ZipFile]::OpenRead($Path)
        $valid = $archive.Entries.Count -gt 0
        $archive.Dispose()
        return $valid
    }
    catch { return $false }
}

function Invoke-Checked([string]$FilePath, [string[]]$Arguments, [string]$FailureMessage) {
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$FailureMessage (exit code $LASTEXITCODE)" }
}

function Invoke-PythonCode([string]$PythonExe, [string]$Code, [string]$Name, [string[]]$Arguments = @()) {
    $scriptPath = Join-Path $env:TEMP ("fleet-miner-$Name-" + [Guid]::NewGuid().ToString("N") + ".py")
    [System.IO.File]::WriteAllText($scriptPath, $Code, [System.Text.UTF8Encoding]::new($false))
    try {
        $output = @(& $PythonExe $scriptPath @Arguments)
        if ($LASTEXITCODE -ne 0) { throw "Python $Name smoke failed (exit code $LASTEXITCODE)" }
        return $output
    }
    finally {
        Remove-Item -LiteralPath $scriptPath -Force -ErrorAction SilentlyContinue
    }
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$requirementsPath = Join-Path $repoRoot "requirements.txt"
$outputRootPath = [System.IO.Path]::GetFullPath($OutputRoot)
$runtimeCache = Join-Path $outputRootPath ".runtime-cache"
$downloads = Join-Path $runtimeCache "downloads"
$wheelhouse = Join-Path $runtimeCache "wheelhouse"
$portableRoot = Join-Path $runtimeCache "python_portable"
$portableSitePackages = Join-Path $portableRoot "Lib\site-packages"
$buildTools = Join-Path $outputRootPath ".build-tools"
$dotnetRoot = Join-Path $buildTools "dotnet"
$dotnetExe = Join-Path $dotnetRoot "dotnet.exe"
$manifestPath = Join-Path $runtimeCache "portable-runtime-manifest.json"
$requirementsHash = (Get-FileHash -LiteralPath $requirementsPath -Algorithm SHA256).Hash.ToLowerInvariant()

if (-not (Test-Path -LiteralPath $HostPythonExe -PathType Leaf)) {
    throw "Host Python executable was not found: $HostPythonExe"
}

New-Item -ItemType Directory -Force -Path $outputRootPath, $runtimeCache, $downloads, $wheelhouse, $buildTools | Out-Null
$env:TEMP = Join-Path $runtimeCache "tmp"
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $runtimeCache "pip-cache"
$env:PIP_NO_INPUT = "1"
$env:DOTNET_CLI_HOME = Join-Path $buildTools "dotnet-home"
$env:NUGET_PACKAGES = Join-Path $buildTools "nuget"
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONPATH = ""
New-Item -ItemType Directory -Force -Path $env:TEMP, $env:PIP_CACHE_DIR, $env:DOTNET_CLI_HOME, $env:NUGET_PACKAGES | Out-Null

$hostVersion = (& $HostPythonExe -c "import platform, sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}|{platform.architecture()[0]}')").Trim()
if ($LASTEXITCODE -ne 0 -or -not $hostVersion.StartsWith("3.11.") -or -not $hostVersion.EndsWith("64bit")) {
    throw "Host Python must be a 64-bit CPython 3.11 interpreter; found '$hostVersion'."
}

$pythonArchive = Join-Path $downloads "python-$PythonVersion-embed-amd64.zip"
$pythonArchiveUrl = "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip"
if (-not (Test-ValidZip $pythonArchive)) {
    if (Test-Path -LiteralPath $pythonArchive) { Remove-Item -LiteralPath $pythonArchive -Force }
    Write-Host "Downloading official CPython embeddable runtime: $pythonArchiveUrl"
    Invoke-WebRequest -Uri $pythonArchiveUrl -OutFile $pythonArchive
    if (-not (Test-ValidZip $pythonArchive)) { throw "Downloaded CPython archive is invalid: $pythonArchive" }
}

$wheelhouseMarker = Join-Path $wheelhouse "requirements.sha256"
$wheelhouseReady = (Test-Path -LiteralPath $wheelhouseMarker -PathType Leaf) -and
    ((Get-Content -LiteralPath $wheelhouseMarker -Raw).Trim() -eq $requirementsHash) -and
    (Get-ChildItem -LiteralPath $wheelhouse -File -Filter "*.whl" | Measure-Object).Count -gt 0
if (-not $wheelhouseReady) {
    Invoke-Checked $HostPythonExe @("-m", "pip", "download", "--dest", $wheelhouse, "--only-binary=:all:", "--platform", "win_amd64", "--implementation", "cp", "--python-version", "311", "--abi", "cp311", "-r", $requirementsPath) "Wheelhouse dependency download failed"
    Invoke-Checked $HostPythonExe @("-m", "pip", "download", "--dest", $wheelhouse, "--only-binary=:all:", "--platform", "win_amd64", "--implementation", "cp", "--python-version", "311", "--abi", "cp311", "pip") "Wheelhouse pip bootstrap download failed"
    [System.IO.File]::WriteAllText($wheelhouseMarker, $requirementsHash + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
}

$portablePython = Join-Path $portableRoot "python.exe"
$portableReady = (Test-Path -LiteralPath $portablePython -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $portableSitePackages "pip\__init__.py") -PathType Leaf)
if (($ForceRebuild -or -not $portableReady) -and (Test-Path -LiteralPath $portableRoot)) {
    Remove-Item -LiteralPath $portableRoot -Recurse -Force
    $portableReady = $false
}
if (-not $portableReady -or -not (Test-Path -LiteralPath $portablePython -PathType Leaf)) {
    New-Item -ItemType Directory -Force -Path $portableRoot | Out-Null
    Expand-Archive -LiteralPath $pythonArchive -DestinationPath $portableRoot -Force
    New-Item -ItemType Directory -Force -Path $portableSitePackages, (Join-Path $portableRoot "Scripts") | Out-Null
    $pthPath = Join-Path $portableRoot "python311._pth"
    @"
python311.zip
.
Lib
Lib\site-packages
import site
"@ | Set-Content -LiteralPath $pthPath -Encoding ascii

    $env:PORTABLE_SITE_PACKAGES = $portableSitePackages
    $env:PORTABLE_WHEELHOUSE = $wheelhouse
    $pipBootstrap = @'
import glob
import os
import sys

wheelhouse = os.environ["PORTABLE_WHEELHOUSE"]
site_packages = os.environ["PORTABLE_SITE_PACKAGES"]
pip_wheels = sorted(glob.glob(os.path.join(wheelhouse, "pip-*.whl")))
if not pip_wheels:
    raise SystemExit("wheelhouse does not contain a pip wheel")
sys.path.insert(0, pip_wheels[-1])
from pip._internal.cli.main import main
raise SystemExit(main(["install", "--no-index", "--find-links", wheelhouse, "--only-binary=:all:", "--ignore-installed", "--target", site_packages, "pip"]))
'@
    Invoke-PythonCode (Join-Path $portableRoot "python.exe") $pipBootstrap "bootstrap-pip" | Out-Null
    Invoke-Checked (Join-Path $portableRoot "python.exe") @("-m", "pip", "install", "--no-index", "--find-links", $wheelhouse, "--only-binary=:all:", "--ignore-installed", "--target", $portableSitePackages, "-r", $requirementsPath) "Portable dependency installation failed"
    Remove-Item Env:PORTABLE_SITE_PACKAGES, Env:PORTABLE_WHEELHOUSE -ErrorAction SilentlyContinue
}

$portablePython = Join-Path $portableRoot "python.exe"
$isolationSmoke = @'
import importlib
import json
import os
import site
import sys
from pathlib import Path

portable = Path(sys.executable).resolve().parent
paths = [Path(value).resolve() for value in sys.path if value]
outside = [str(path) for path in paths if not path.is_relative_to(portable)]
if outside:
    raise SystemExit(f"portable sys.path escaped python_portable: {outside}")
if site.getusersitepackages() in sys.path:
    raise SystemExit("user site-packages is enabled")

modules = ["fastapi", "uvicorn", "pydantic", "pydantic_settings", "dotenv", "PIL", "torch", "torchvision", "transformers", "ultralytics", "open_clip", "sklearn", "scipy", "matplotlib", "label_studio_sdk"]
origins = {}
for name in modules:
    module = importlib.import_module(name)
    origin = Path(getattr(module, "__file__", "")).resolve()
    if not origin.is_relative_to(portable):
        raise SystemExit(f"{name} resolved outside python_portable: {origin}")
    origins[name] = str(origin)

import torch
import torchvision
if torch.__version__ != "2.13.0+cu130":
    raise SystemExit(f"unexpected torch version: {torch.__version__}")
if torchvision.__version__ != "0.28.0+cu130":
    raise SystemExit(f"unexpected torchvision version: {torchvision.__version__}")
if torch.version.cuda != "13.0":
    raise SystemExit(f"unexpected torch CUDA version: {torch.version.cuda}")
left = torch.tensor([[1.0, 2.0]])
right = torch.tensor([[3.0], [4.0]])
if float((left @ right).item()) != 11.0:
    raise SystemExit("torch CPU smoke failed")
cuda_available = torch.cuda.is_available()
if cuda_available:
    value = torch.tensor([2.0], device="cuda") * 3
    torch.cuda.synchronize()
    if float(value.cpu().item()) != 6.0:
        raise SystemExit("torch CUDA smoke failed")
print(json.dumps({"python_version": sys.version.split()[0], "torch_version": torch.__version__, "torchvision_version": torchvision.__version__, "torch_cuda_version": torch.version.cuda, "cuda_available": cuda_available, "origins": origins}, sort_keys=True))
'@
$smokeOutput = @(Invoke-PythonCode $portablePython $isolationSmoke "isolation")
$smoke = ($smokeOutput | Select-Object -Last 1) | ConvertFrom-Json
Write-Host "[PASS] CPU runtime"
if ($smoke.cuda_available) { Write-Host "[PASS] CUDA runtime" } else { Write-Host "[INFO] CUDA unavailable on this machine" }
foreach ($name in "torch", "torchvision", "transformers", "ultralytics", "open_clip") { Write-Host "${name}: $($smoke.origins.$name)" }

$fleetSmoke = @'
import sys
from pathlib import Path

source = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(source))
import fleet_miner
import fleet_miner.api.main
import fleet_miner.application.preflight
import fleet_miner.application.model_factory
import fleet_miner.inference.embedding
if not Path(fleet_miner.__file__).resolve().is_relative_to(source):
    raise SystemExit("fleet_miner did not resolve from the explicitly supplied source")
print(fleet_miner.__file__)
'@
$fleetSource = Join-Path $repoRoot "src"
$fleetSmokePath = @(Invoke-PythonCode $portablePython $fleetSmoke "fleet-import" @($fleetSource) | Select-Object -Last 1)
Write-Host "fleet_miner: $fleetSmokePath"

$openClipHash = $null
if ($OpenClipCheckpoint) {
    $checkpointPath = [System.IO.Path]::GetFullPath($OpenClipCheckpoint)
    if (-not (Test-Path -LiteralPath $checkpointPath -PathType Leaf)) { throw "OpenCLIP checkpoint was not found: $OpenClipCheckpoint" }
    $openClipSmoke = @'
import os
import sys
from pathlib import Path

source = Path(sys.argv[1]).resolve()
checkpoint = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(source))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from PIL import Image
from fleet_miner.inference.embedding import EmbeddingExtractor, openclip_checkpoint_identity, openclip_encoder_config_hash, resolve_production_image_encoder

identity = openclip_checkpoint_identity(checkpoint)
config_hash = openclip_encoder_config_hash(encoder_name="OpenCLIP-ViT-B-32", encoder_version="v1", checkpoint_identity=identity, pretrained_tag="local-checkpoint")
encoder = resolve_production_image_encoder(encoder_name="OpenCLIP-ViT-B-32", pretrained_tag="local-checkpoint", encoder_version="v1", device="cpu", checkpoint_ref=str(checkpoint))
encoder.prepare()
image = Image.new("RGB", (32, 32), color="black")
vector = encoder.encode_batch((image,))[0]
if len(vector) != 512:
    raise SystemExit(f"unexpected OpenCLIP embedding dimension: {len(vector)}")
print(config_hash)
'@
    $openClipHash = (@(Invoke-PythonCode $portablePython $openClipSmoke "openclip" @($fleetSource, $checkpointPath)) | Select-Object -Last 1).Trim()
    if ($ExpectedOpenClipConfigHash -and $openClipHash -ne $ExpectedOpenClipConfigHash) {
        throw "OpenCLIP config hash mismatch: expected $ExpectedOpenClipConfigHash, got $openClipHash"
    }
    Write-Host "[PASS] OpenCLIP production identity/load smoke: $openClipHash"
}

if (-not (Test-Path -LiteralPath $dotnetExe -PathType Leaf)) {
    $dotnetInstallScript = Join-Path $downloads "dotnet-install.ps1"
    if (-not (Test-Path -LiteralPath $dotnetInstallScript -PathType Leaf)) {
        Invoke-WebRequest -Uri "https://dot.net/v1/dotnet-install.ps1" -OutFile $dotnetInstallScript
    }
    Invoke-Checked "powershell.exe" @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $dotnetInstallScript, "-Channel", "8.0", "-Architecture", "x64", "-InstallDir", $dotnetRoot, "-NoPath") "Local .NET SDK installation failed"
}
if (-not (Test-Path -LiteralPath $dotnetExe -PathType Leaf)) { throw "Local .NET SDK did not create $dotnetExe" }
$dotnetSdkVersion = (& $dotnetExe --version).Trim()
$dotnetSdks = @(& $dotnetExe --list-sdks)
if ($LASTEXITCODE -ne 0 -or -not ($dotnetSdks | Where-Object { $_ -match "^8\." })) {
    throw "Local dotnet.exe does not expose an 8.x SDK: $dotnetExe"
}
& $dotnetExe --info
if ($LASTEXITCODE -ne 0) { throw "Local dotnet --info failed" }

$portableSize = (Get-ChildItem -LiteralPath $portableRoot -File -Recurse | Measure-Object -Property Length -Sum).Sum
$pythonArchiveHash = (Get-FileHash -LiteralPath $pythonArchive -Algorithm SHA256).Hash.ToLowerInvariant()
$manifest = [ordered]@{
    python_version = $smoke.python_version
    architecture = "win-amd64"
    torch_version = $smoke.torch_version
    torchvision_version = $smoke.torchvision_version
    torch_cuda_version = $smoke.torch_cuda_version
    requirements_sha256 = $requirementsHash
    python_archive_sha256 = $pythonArchiveHash
    created_at = (Get-Date).ToUniversalTime().ToString("o")
    portable_python = $portablePython
    wheelhouse = $wheelhouse
    dotnet_exe = $dotnetExe
    dotnet_sdk_version = $dotnetSdkVersion
    python_portable_bytes = $portableSize
    cuda_available_on_build_machine = [bool]$smoke.cuda_available
    openclip_encoder_config_hash = $openClipHash
}
$manifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $manifestPath -Encoding utf8
Write-Host "Portable runtime prepared: $portableRoot"
Write-Host "Manifest: $manifestPath"
