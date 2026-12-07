from functools import lru_cache
from typing import Literal

from pydantic import Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

from fleet_miner.domain.errors import ConfigurationError


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    cors_origins: str = "http://localhost:3000,http://localhost:5173"

    data_dir: str = "./data"
    artifact_dir: str = "./artifacts"
    database_url: str = "sqlite:///./data/fleet_miner.db"
    embedding_checkpoint_ref: str = ""
    embedding_batch_size: int = Field(default=16, ge=1, le=256)
    calibration_dir: str = "./calibration"

    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"

    cvat_url: str = ""
    cvat_token: str = ""
    label_studio_url: str = ""
    label_studio_token: str = ""
    labeling_timeout_seconds: float = Field(default=15.0, gt=0, le=120)
    cvat_verify_tls: bool = True
    label_studio_verify_tls: bool = True

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @model_validator(mode="after")
    def validate_labeling_credentials(self) -> "Settings":
        if bool(self.cvat_url) != bool(self.cvat_token):
            raise ValueError("CVAT_URL and CVAT_TOKEN must be configured together")
        if bool(self.label_studio_url) != bool(self.label_studio_token):
            raise ValueError("LABEL_STUDIO_URL and LABEL_STUDIO_TOKEN must be configured together")

        return self


def load_settings() -> Settings:
    try:
        return Settings()
    except (SettingsError, ValidationError) as exc:
        raise ConfigurationError(f"Invalid Fleet Miner configuration: {exc}") from exc


@lru_cache
def get_settings() -> Settings:
    return load_settings()
