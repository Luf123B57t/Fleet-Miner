"""Dataset-ingestion exception hierarchy."""


class DatasetError(Exception):
    """Base exception for expected dataset ingestion failures."""


class DatasetValidationError(DatasetError):
    """Expected profile or canonical-manifest validation failure."""


class DataSourceError(DatasetError):
    """A fatal dataset-level error that prevents indexing."""


class AnnotationResolverNotSupportedError(DataSourceError):
    """No resolver is registered for the requested source, task, and dialect."""


class MissingOptionalDependencyError(DataSourceError):
    """Native dataset decoding requires an unavailable optional dependency."""


class IndexingError(DatasetError):
    """A strict-mode item error or an invalid final index."""
