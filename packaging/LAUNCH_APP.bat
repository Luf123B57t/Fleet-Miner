@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "APP_DIR=%CD%"
for %%I in ("%APP_DIR%\..") do set "FLEET_MINER_RELEASE_ROOT=%%~fI"
set "PYTHON_EXE=%APP_DIR%\python_portable\python.exe"
set "PYTHONPATH=%APP_DIR%\src"
set "STARTUP_LOG=%APP_DIR%\runtime\logs\startup.log"
set "ENV_FILE=%APP_DIR%\.env"
set "READINESS_HELPER=%APP_DIR%\Wait-ForFleetMinerReady.ps1"
set "BACKEND_START_HELPER=%APP_DIR%\Start-FleetMinerBackend.ps1"
set "BACKEND_STOP_HELPER=%APP_DIR%\Stop-FleetMinerBackend.ps1"
set "EDGE_START_HELPER=%APP_DIR%\Start-FleetMinerEdge.ps1"
set "BACKEND_STDOUT_LOG=%APP_DIR%\runtime\logs\backend.stdout.log"
set "BACKEND_STDERR_LOG=%APP_DIR%\runtime\logs\backend.stderr.log"
set "BACKEND_PID_FILE=%APP_DIR%\runtime\logs\backend.pid.tmp"

if not exist "%APP_DIR%\runtime\logs" mkdir "%APP_DIR%\runtime\logs" >nul 2>&1
call :write_status INITIALIZING
call :log LAUNCHER_STARTED
call :require_file "%PYTHON_EXE%" "Fleet Miner Python runtime is missing. Please install a complete portable release."
if errorlevel 1 goto failure
call :require_dir "%APP_DIR%\src\fleet_miner" "Fleet Miner application files are missing. Please reinstall the release."
if errorlevel 1 goto failure
call :require_file "%APP_DIR%\frontend_dist\index.html" "Fleet Miner frontend files are missing. Please reinstall the release."
if errorlevel 1 goto failure
call :require_file "%ENV_FILE%" "Fleet Miner configuration is missing. Please reinstall the release."
if errorlevel 1 goto failure
call :require_file "%READINESS_HELPER%" "Fleet Miner startup helper is missing. Please reinstall the release."
if errorlevel 1 goto failure
call :require_file "%BACKEND_START_HELPER%" "Fleet Miner backend helper is missing. Please reinstall the release."
if errorlevel 1 goto failure
call :require_file "%BACKEND_STOP_HELPER%" "Fleet Miner backend cleanup helper is missing. Please reinstall the release."
if errorlevel 1 goto failure
call :require_file "%EDGE_START_HELPER%" "Fleet Miner Edge helper is missing. Please reinstall the release."
if errorlevel 1 goto failure

for /f "usebackq tokens=1,* delims==" %%A in ("%ENV_FILE%") do (
    if /I "%%A"=="EMBEDDING_CHECKPOINT_REF" set "EMBEDDING_CHECKPOINT_REF=%%B"
    if /I "%%A"=="HF_HOME" set "HF_HOME=%%B"
    if /I "%%A"=="TORCH_HOME" set "TORCH_HOME=%%B"
)
if not defined EMBEDDING_CHECKPOINT_REF (
    set "FLEET_ERROR=The bundled OpenCLIP checkpoint is not configured. Please reinstall the release."
    goto failure
)
if not exist "%EMBEDDING_CHECKPOINT_REF%" (
    set "FLEET_ERROR=The bundled OpenCLIP checkpoint is missing. Please reinstall the release."
    goto failure
)

set "PATH=%APP_DIR%\python_portable;%APP_DIR%\python_portable\Scripts;%APP_DIR%\python_portable\Lib\site-packages\torch\lib;%PATH%"
set "KMP_DUPLICATE_LIB_OK=TRUE"

for /f "usebackq delims=" %%P in (`powershell.exe -NoProfile -Command "$listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Any, 0); try { $listener.Start(); $listener.LocalEndpoint.Port } finally { $listener.Stop() }"`) do set "PORT=%%P"
if not defined PORT (
    set "FLEET_ERROR=Fleet Miner could not reserve a local network port. Please close other applications and try again."
    goto failure
)

call :log BACKEND_START_REQUESTED
call :write_status STARTING_BACKEND
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%BACKEND_START_HELPER%" -PythonExecutable "%PYTHON_EXE%" -ApplicationDirectory "%APP_DIR%" -Port %PORT% -StandardOutputLogPath "%BACKEND_STDOUT_LOG%" -StandardErrorLogPath "%BACKEND_STDERR_LOG%" > "%BACKEND_PID_FILE%"
set "BACKEND_START_EXIT_CODE=%ERRORLEVEL%"
if not "%BACKEND_START_EXIT_CODE%"=="0" (
    set "FLEET_ERROR=Fleet Miner could not start. See runtime\logs\startup.log for details."
    goto failure
)
set /p BACKEND_PROCESS_ID=<"%BACKEND_PID_FILE%"
del /q "%BACKEND_PID_FILE%" >nul 2>&1
for /f "delims=0123456789" %%P in ("%BACKEND_PROCESS_ID%") do set "BACKEND_PROCESS_ID="
if not defined BACKEND_PROCESS_ID (
    set "FLEET_ERROR=Fleet Miner could not start. See runtime\\logs\\startup.log for details."
    goto failure
)
call :log BACKEND_STARTED

call :write_status WAITING_FOR_READY
call :log WAITING_FOR_HEALTH
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%READINESS_HELPER%" -Port %PORT% -BackendProcessId %BACKEND_PROCESS_ID% -StartupLogPath "%STARTUP_LOG%"
set "READINESS_EXIT_CODE=%errorlevel%"
if "%READINESS_EXIT_CODE%"=="0" goto backend_ready
if "%READINESS_EXIT_CODE%"=="10" set "FLEET_ERROR=Fleet Miner could not start. See runtime\logs\startup.log for details."
if "%READINESS_EXIT_CODE%"=="20" set "FLEET_ERROR=Fleet Miner is taking longer than expected to start and is not ready. Please try again or see runtime\logs\startup.log."
if not defined FLEET_ERROR set "FLEET_ERROR=Fleet Miner startup checks failed. See runtime\logs\startup.log for details."
goto readiness_failed

:backend_ready
call :log BACKEND_READY
:open_browser
set "EDGE_EXE="
for %%E in (
    "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
    "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
    "%LocalAppData%\Microsoft\Edge\Application\msedge.exe"
) do if not defined EDGE_EXE if exist "%%~E" set "EDGE_EXE=%%~E"
if not defined EDGE_EXE for /f "usebackq delims=" %%E in (`powershell.exe -NoProfile -Command "$edge = (Get-ItemProperty -Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\msedge.exe' -ErrorAction SilentlyContinue).'(default)'; if ($edge) { $edge }"`) do set "EDGE_EXE=%%E"
set "EDGE_PROFILE=%TEMP%\FleetMinerEdge-%RANDOM%%RANDOM%%RANDOM%"
if not defined EDGE_EXE goto edge_unavailable
call :launch_edge
if errorlevel 1 goto edge_launch_failed
goto cleanup

:launch_edge
call :write_status OPENING_UI
call :log OPENING_UI
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%EDGE_START_HELPER%" -EdgeExecutable "%EDGE_EXE%" -ApplicationUrl "http://127.0.0.1:%PORT%" -UserDataDirectory "%EDGE_PROFILE%" -StartupLogPath "%STARTUP_LOG%" -LaunchStatusPath "%FLEET_MINER_LAUNCH_STATUS%"
set "EDGE_EXIT_CODE=%ERRORLEVEL%"
if "%EDGE_EXIT_CODE%"=="0" call :log UI_CLOSED
exit /b %EDGE_EXIT_CODE%

:edge_unavailable
set "FLEET_ERROR=Microsoft Edge was not found. Please install or repair Microsoft Edge, then try again."
goto edge_launch_failed

:edge_launch_failed
call :stop_backend
if not defined FLEET_ERROR set "FLEET_ERROR=Fleet Miner could not open its Edge application window. See runtime\logs\startup.log for details."
goto failure

:readiness_failed
call :stop_backend
goto failure

:cleanup
call :write_status CLEANUP
call :log CLEANUP_STARTED
call :stop_backend
set "CLEANUP_EXIT_CODE=%ERRORLEVEL%"
if defined EDGE_PROFILE rmdir /s /q "%EDGE_PROFILE%" >nul 2>&1
if not "%CLEANUP_EXIT_CODE%"=="0" goto cleanup_failed
call :log BACKEND_STOPPED
endlocal
exit /b 0

:cleanup_failed
endlocal & exit /b %CLEANUP_EXIT_CODE%

:stop_backend
if not defined BACKEND_PROCESS_ID exit /b 0
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%BACKEND_STOP_HELPER%" -BackendProcessId %BACKEND_PROCESS_ID% -StartupLogPath "%STARTUP_LOG%"
set "BACKEND_STOP_EXIT_CODE=%ERRORLEVEL%"
set "BACKEND_PROCESS_ID="
exit /b %BACKEND_STOP_EXIT_CODE%

:failure
call :write_status FAILED
endlocal
exit /b 1

:require_file
if exist "%~1" exit /b 0
set "FLEET_ERROR=%~2"
exit /b 1

:require_dir
if exist "%~1\" exit /b 0
set "FLEET_ERROR=%~2"
exit /b 1

:write_status
if not defined FLEET_MINER_LAUNCH_STATUS exit /b 0
> "%FLEET_MINER_LAUNCH_STATUS%" echo %~1
exit /b 0

:log
>> "%STARTUP_LOG%" echo [%date% %time%] %~1
exit /b 0
