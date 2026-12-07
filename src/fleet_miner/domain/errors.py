class FleetMinerError(Exception):
    """Base error for Fleet Miner."""


class ConfigurationError(FleetMinerError):
    """Raised when runtime configuration is invalid."""


class IntegrationNotEnabledError(FleetMinerError):
    """Raised when an optional integration is called while disabled."""


class OptionalDependencyMissingError(FleetMinerError):
    """Raised when an optional integration package is not installed."""


class SchemaValidationError(FleetMinerError):
    """Raised when an external or internal payload violates the expected schema."""
