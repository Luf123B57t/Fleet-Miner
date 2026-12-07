import pytest

import fleet_miner
from fleet_miner.config import Settings, load_settings
from fleet_miner.domain.errors import ConfigurationError


def test_import_fleet_miner_package():
    assert fleet_miner.__version__


def test_default_config_loads_without_secret():
    settings = Settings(_env_file=None)

    assert settings.device == "auto"
    assert settings.cors_origin_list == ["http://localhost:3000", "http://localhost:5173"]


def test_partial_cvat_configuration_reports_clear_error(monkeypatch):
    monkeypatch.setenv("CVAT_URL", "http://cvat.example")
    monkeypatch.delenv("CVAT_TOKEN", raising=False)

    with pytest.raises(ConfigurationError, match="CVAT_URL and CVAT_TOKEN"):
        load_settings()


def test_partial_label_studio_configuration_reports_clear_error(monkeypatch):
    monkeypatch.setenv("LABEL_STUDIO_TOKEN", "token")
    monkeypatch.delenv("LABEL_STUDIO_URL", raising=False)

    with pytest.raises(ConfigurationError, match="LABEL_STUDIO_URL and LABEL_STUDIO_TOKEN"):
        load_settings()
