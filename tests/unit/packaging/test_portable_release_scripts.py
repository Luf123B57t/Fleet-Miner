import json
from pathlib import Path

from fleet_miner.application import roots

ROOT = Path(__file__).resolve().parents[3]


def test_builder_uses_canonical_checkpoint_identity_without_legacy_normalizers() -> None:
    builder = (ROOT / "packaging" / "build_portable.ps1").read_text(encoding="utf-8")

    assert "[Parameter(Mandatory)]\n    [string]$OpenClipCheckpoint" in builder
    assert "openclip_checkpoint_identity" in builder
    assert "openclip_encoder_config_hash" in builder
    assert '"ViT-B-32-openclip-state-dict.pth"' in builder
    assert "classify_openclip_checkpoint" in builder
    assert "SUPPORTED_STATE_DICT" in builder
    assert "novelty.json" not in builder
    assert "rarity.json" not in builder
    assert "calibration encoder identity matches" not in builder
    assert "[PASS] canonical checkpoint identity can be calculated" in builder
    assert "[PASS] canonical encoder config hash can be calculated" in builder
    assert "[PASS] canonical OpenCLIP state-dict format verified" in builder
    assert "DEVICE=auto" in builder
    assert "EMBEDDING_BATCH_SIZE=32" in builder
    assert "EMBEDDING_CHECKPOINT_REF=$relativeCheckpoint" in builder


def test_builder_starts_all_calibration_caches_empty_and_supports_dotnet_override() -> None:
    builder = (ROOT / "packaging" / "build_portable.ps1").read_text(encoding="utf-8")

    assert "$releaseModelRiskCalibrationDirectory" in builder
    assert "$releaseSelectionNormalizerDirectory" in builder
    assert 'Join-Path $repoRoot "runtime\\calibration\\model-risk"' not in builder
    assert "model-risk and selection-normalizer calibration caches start clean" in builder
    assert "calibration cache starts non-empty" in builder
    assert "Wait-ForFleetMinerReady.ps1" in builder
    assert "Start-FleetMinerBackend.ps1" in builder
    assert "[string]$DotnetExe" in builder
    assert "-DotnetExe <path-to-dotnet.exe>" in builder
    assert "function Grant-ReleaseRuntimeWriteAccess" in builder
    assert "WindowsIdentity]::GetCurrent().User.Value" in builder
    assert 'icacls.exe $RuntimePath /inheritance:d' in builder
    assert 'icacls.exe $RuntimePath /remove:g "*S-1-5-11"' in builder
    assert 'icacls.exe $RuntimePath /grant "*${currentUserSid}:(OI)(CI)M" /T /C' in builder
    assert "Grant-ReleaseRuntimeWriteAccess -RuntimePath $runtimeRoot" in builder
    assert "Authenticated Users" not in builder.split("function Grant-ReleaseRuntimeWriteAccess", 1)[1].split(
        "$repoRoot", 1
    )[0]
    assert "Everyone" not in builder.split("function Grant-ReleaseRuntimeWriteAccess", 1)[1].split("$repoRoot", 1)[0]
    assert "(OI)(CI)F" not in builder
    assert 'Filter "*.legacy-backup"' in builder
    assert "$recoveredCheckpoint" in builder
    assert "source-openclip-checkpoint.pth" in builder


def test_builder_allows_blank_integration_placeholders_but_rejects_values() -> None:
    builder = (ROOT / "packaging" / "build_portable.ps1").read_text(encoding="utf-8")

    assert "(CVAT_URL|CVAT_TOKEN|LABEL_STUDIO_URL|LABEL_STUDIO_TOKEN)=[^\\r\\n]+$" in builder


def test_production_preflight_routes_normalization_through_lifecycle() -> None:
    preflight = (ROOT / "src" / "fleet_miner" / "application" / "preflight.py").read_text(encoding="utf-8")
    call_body = preflight.split("    def __call__(self, command: CreateRunCommand) -> None:", 1)[1].split(
        "    def validate_dataset", 1
    )[0]

    assert "self.validate_selection_normalizers(command, known_memory)" in call_body
    assert "validate_normalizers" not in call_body
    assert '"Legacy explicit-profile validation seam; production uses L lifecycle."' in preflight


def test_final_calibration_manifest_matches_active_provenance() -> None:
    calibration = ROOT / "runtime" / "calibration"
    novelty = json.loads((calibration / "novelty.json").read_text(encoding="utf-8"))
    rarity = json.loads((calibration / "rarity.json").read_text(encoding="utf-8"))
    manifest = json.loads((calibration / "FINAL_CALIBRATION_MANIFEST.json").read_text(encoding="utf-8"))
    selection_weights = json.loads((calibration / "selection-weights.json").read_text(encoding="utf-8"))

    assert novelty["encoder_config_hash"] == rarity["encoder_config_hash"]
    assert manifest["novelty"] == novelty
    assert manifest["rarity"] == rarity
    assert manifest["selection_weights"] == selection_weights
    assert not manifest["calibration_root"].startswith("/")


def test_launcher_delegates_readiness_to_the_release_local_helper() -> None:
    launcher = (ROOT / "packaging" / "LAUNCH_APP.bat").read_text(encoding="utf-8")
    helper = (ROOT / "packaging" / "Wait-ForFleetMinerReady.ps1").read_text(encoding="utf-8")
    backend_helper = (ROOT / "packaging" / "Start-FleetMinerBackend.ps1").read_text(encoding="utf-8")
    stop_helper = (ROOT / "packaging" / "Stop-FleetMinerBackend.ps1").read_text(encoding="utf-8")
    edge_helper = (ROOT / "packaging" / "Start-FleetMinerEdge.ps1").read_text(encoding="utf-8")

    assert "Get-CimInstance Win32_Process" not in launcher
    assert "ParentProcessId" not in launcher
    assert "-PassThru; $shell.Id" not in launcher
    assert "BACKEND_TREE_PID" not in launcher
    assert "BACKEND_PROCESS_ID" in launcher
    assert "BACKEND_PID_FILE" in launcher
    assert 'set /p BACKEND_PROCESS_ID=<"%BACKEND_PID_FILE%"' in launcher
    assert "for /f \"usebackq delims=\" %%P in (`powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"%BACKEND_START_HELPER%\"" not in launcher
    assert "Start-FleetMinerBackend.ps1" in launcher
    assert "--app-dir" in backend_helper
    assert "$PythonExecutable" in backend_helper
    assert "ComSpec" not in backend_helper
    assert 'if exist "%~1\\" exit /b 0' in launcher
    assert "Wait-ForFleetMinerReady.ps1" in launcher
    assert "ATTEMPTS" not in launcher
    assert "startup_failed" not in launcher
    assert "Stop-FleetMinerBackend.ps1" in launcher
    assert "Start-FleetMinerEdge.ps1" in launcher
    assert 'start "" /wait "%EDGE_EXE%"' not in launcher
    assert "Start-Process" in edge_helper
    assert "$edgeProcess.WaitForExit()" in edge_helper
    assert "--user-data-dir" in edge_helper
    assert "taskkill" not in edge_helper
    assert "taskkill.exe /F /T /PID $BackendProcessId" in stop_helper
    assert "TerminationTimeoutSeconds = 10" in stop_helper
    assert "Get-CimInstance" not in stop_helper
    assert "ParentProcessId" not in stop_helper
    assert 'set "BACKEND_STOP_EXIT_CODE=%ERRORLEVEL%"' in launcher
    stop_body = launcher.split(":stop_backend", 1)[1].split(":failure", 1)[0]
    assert stop_body.index('set "BACKEND_STOP_EXIT_CODE=%ERRORLEVEL%"') < stop_body.index('set "BACKEND_PROCESS_ID="')
    assert 'set "CLEANUP_EXIT_CODE=%ERRORLEVEL%"' in launcher
    assert 'if not "%CLEANUP_EXIT_CODE%"=="0" goto cleanup_failed' in launcher
    assert 'endlocal & exit /b %CLEANUP_EXIT_CODE%' in launcher
    assert "TcpListener" in launcher
    assert "startup.log" in launcher
    assert "UserGpuPreferences" not in launcher
    assert "netstat" not in launcher
    assert "/api/health" in helper
    assert "$SoftWarningSeconds = 90" in helper
    assert "$HardTimeoutSeconds = 300" in helper
    assert "Startup is taking longer than usual; Fleet Miner is still starting." in helper
    assert "Start-Sleep -Milliseconds $PollIntervalMilliseconds" in helper
    assert "if (Test-FleetMinerHealth) { exit $ReadyExitCode }" in helper
    assert "Get-Process -Id $BackendProcessId" in helper
    assert "Get-CimInstance" not in helper
    assert "ParentProcessId" not in helper
    assert "call :write_status INITIALIZING" in launcher
    assert "call :write_status STARTING_BACKEND" in launcher
    assert "call :write_status WAITING_FOR_READY" in launcher
    assert "call :write_status OPENING_UI" in launcher
    assert "call :write_status CLEANUP" in launcher
    assert "call :write_status FAILED" in launcher
    assert ":launch_edge" in launcher
    assert 'set "EDGE_EXIT_CODE=%ERRORLEVEL%"' in launcher
    assert "if defined EDGE_EXE (" not in launcher
    assert 'start "" "http://127.0.0.1:%PORT%"' not in launcher
    assert "call :stop_backend\nif not defined FLEET_ERROR" in launcher
    assert "taskkill" not in launcher
    assert "LAUNCHER_STARTED" in launcher
    assert "BACKEND_START_REQUESTED" in launcher
    assert "BACKEND_READY" in launcher
    assert "UI_CLOSED" in launcher
    assert "BACKEND_STOPPED" in launcher
    assert "-LaunchStatusPath" in launcher
    assert "[System.IO.File]::WriteAllText($LaunchStatusPath" in edge_helper
    assert "UI_OPENED" in edge_helper


def test_native_launcher_owns_the_batch_lifecycle_while_showing_truthful_startup_ui() -> None:
    program = (ROOT / "packaging" / "Program.cs").read_text(encoding="utf-8")

    assert "var launcherProcess = Process.Start" in program
    assert "if (launcherProcess is null)" in program
    assert "launcherProcess.EnableRaisingEvents = true;" in program
    assert "launcherProcess.Exited" in program
    assert "application.ExitThread();" in program
    assert "class StartupForm : Form" in program
    assert "ProgressBarStyle.Marquee" in program
    assert "System.Windows.Forms.Timer" in program
    assert "Đã chờ:" in program
    assert ">= 90" in program
    assert "FLEET_MINER_LAUNCH_STATUS" in program
    assert "UI_OPENED" in program
    assert "Hide();" in program
    assert "CreateNoWindow = true" in program
    assert "WaitForExit" not in program
    assert "Get-CimInstance" not in program
    assert "ParentProcessId" not in program
    assert "python.exe" not in program


def test_launcher_exposes_release_root_for_blank_image_export_destination(monkeypatch, tmp_path: Path) -> None:
    launcher = (ROOT / "packaging" / "LAUNCH_APP.bat").read_text(encoding="utf-8")
    release_root = tmp_path / "Demo" / "FleetMiner_Release"
    (release_root / "System_Core").mkdir(parents=True)
    monkeypatch.setenv(roots.RELEASE_ROOT_ENV, str(release_root))

    assert 'set "FLEET_MINER_RELEASE_ROOT=%%~fI"' in launcher
    assert roots.default_image_export_root() == release_root.parent.resolve()
