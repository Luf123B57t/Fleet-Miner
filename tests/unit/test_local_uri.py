from pathlib import Path

import pytest

from fleet_miner.local_uri import LocalURIError, is_windows_absolute_path, local_path_from_uri, normalize_user_path_input


def test_windows_paths_are_classified_before_url_parsing() -> None:
    assert is_windows_absolute_path(r"F:\data\fleet\artifact.npy")
    assert is_windows_absolute_path("F:/data/fleet/artifact.npy")
    assert not is_windows_absolute_path("https://example.com/a.npy")


def test_windows_file_uri_drops_artificial_leading_slash() -> None:
    assert str(local_path_from_uri("file:///F:/data/a.npy")).replace("\\", "/") == "F:/data/a.npy"
    assert str(local_path_from_uri("file://localhost/F:/data/a.npy")).replace("\\", "/") == "F:/data/a.npy"


def test_posix_paths_and_file_uris_resolve_to_same_path(tmp_path: Path) -> None:
    artifact = tmp_path / "a.npy"
    assert local_path_from_uri(str(artifact)) == artifact
    assert local_path_from_uri(artifact.as_uri()) == artifact


@pytest.mark.parametrize("uri", ["https://example.com/a.npy", "http://example.com/a.npy", "s3://bucket/a.npy", "gs://bucket/a.npy", "ftp://server/a.npy"])
def test_remote_uris_are_rejected(uri: str) -> None:
    with pytest.raises(LocalURIError):
        local_path_from_uri(uri)


def test_remote_file_host_is_rejected() -> None:
    with pytest.raises(LocalURIError):
        local_path_from_uri("file://remote-server/data/a.npy")


def test_user_paths_strip_only_matching_outer_double_quotes() -> None:
    assert normalize_user_path_input('  "F:\\data\\fleet"  ') == r"F:\data\fleet"
    with pytest.raises(LocalURIError, match="unmatched"):
        normalize_user_path_input('"F:\\data')
    with pytest.raises(LocalURIError):
        normalize_user_path_input('""')


def test_generic_user_path_parser_still_rejects_an_empty_value() -> None:
    with pytest.raises(LocalURIError):
        normalize_user_path_input("")
