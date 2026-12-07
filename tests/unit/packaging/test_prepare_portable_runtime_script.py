from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def test_prepare_runtime_uses_embedded_cpython_and_owned_build_locations() -> None:
    script = (ROOT / "packaging" / "prepare_portable_runtime.ps1").read_text(encoding="utf-8")

    assert "python-$PythonVersion-embed-amd64.zip" in script
    assert "https://www.python.org/ftp/python/$PythonVersion" in script
    assert 'Join-Path $runtimeCache "python_portable"' in script
    assert 'Join-Path $runtimeCache "wheelhouse"' in script
    assert 'Join-Path $buildTools "dotnet"' in script
    assert "Copy-Item" not in script
    assert "anaconda3" not in script.lower()


def test_prepare_runtime_configures_isolation_and_offline_wheel_install() -> None:
    script = (ROOT / "packaging" / "prepare_portable_runtime.ps1").read_text(encoding="utf-8")

    assert "python311._pth" in script
    assert "Lib\\site-packages" in script
    assert "import site" in script
    assert "function Invoke-PythonCode" in script
    assert 'Join-Path $env:TEMP' in script
    assert '$env:PYTHONNOUSERSITE = "1"' in script
    assert "portable sys.path escaped python_portable" in script
    assert '"--no-index", "--find-links", $wheelhouse' in script
    assert '"--target", $portableSitePackages' in script


def test_prepare_runtime_has_required_smokes_and_local_dotnet_install() -> None:
    script = (ROOT / "packaging" / "prepare_portable_runtime.ps1").read_text(encoding="utf-8")

    for package in ("fastapi", "torch", "torchvision", "transformers", "ultralytics", "open_clip", "label_studio_sdk"):
        assert f'"{package}"' in script
    assert "torch CPU smoke failed" in script
    assert "torch CUDA smoke failed" in script
    assert "openclip_checkpoint_identity" in script
    assert "resolve_production_image_encoder" in script
    assert "HF_HUB_OFFLINE" in script
    assert "dot.net/v1/dotnet-install.ps1" in script
    assert '"-InstallDir", $dotnetRoot' in script
    assert "-NoPath" in script
    assert "[switch]$ForceRebuild" in script
    assert 'Join-Path $portableSitePackages "pip\\__init__.py"' in script
