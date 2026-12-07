"""Safe resolution of local paths and file URIs."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote, urlparse


class LocalURIError(ValueError):
    """Raised when a reference is not a supported local path or file URI."""


def normalize_user_path_input(value: str) -> str:
    """Normalize a path pasted from a file dialog without hiding malformed quotes."""

    if not isinstance(value, str):
        raise LocalURIError("local path must be a non-empty string")
    normalized = value.strip()
    if normalized.startswith('"') and normalized.endswith('"'):
        normalized = normalized[1:-1].strip()
    if '"' in normalized:
        raise LocalURIError("local path contains unmatched double quotes")
    if not normalized:
        raise LocalURIError("local path must be a non-empty string")
    return normalized


def is_windows_absolute_path(value: str) -> bool:
    """Return whether *value* starts with a Windows drive-rooted path."""

    return (
        isinstance(value, str)
        and len(value) >= 3
        and value[0].isalpha()
        and value[1] == ":"
        and value[2] in ("\\", "/")
    )


def local_path_from_uri(uri: str, *, allow_file_localhost: bool = True) -> Path:
    """Resolve a local path or supported ``file://`` URI.

    Windows drive paths are checked before ``urlparse`` so their drive letter
    cannot be mistaken for a URI scheme. Remote URI schemes and network file
    hosts are rejected fail-closed.
    """

    uri = normalize_user_path_input(uri)
    if is_windows_absolute_path(uri):
        return Path(uri)

    parsed = urlparse(uri)
    if parsed.scheme not in ("", "file"):
        raise LocalURIError("remote artifact references are not supported")
    if parsed.scheme == "file":
        allowed_hosts = ("", "localhost") if allow_file_localhost else ("")
        if parsed.netloc not in allowed_hosts:
            raise LocalURIError("file URI host is not supported")
        raw_path = unquote(parsed.path)
        if len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":":
            raw_path = raw_path[1:]
        return Path(raw_path)
    return Path(uri)
