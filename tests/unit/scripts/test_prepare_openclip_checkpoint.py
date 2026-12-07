from pathlib import Path

import pytest
import torch

from scripts.prepare_openclip_checkpoint import convert


def test_prepare_openclip_checkpoint_removes_only_metadata(tmp_path: Path) -> None:
    module = torch.jit.script(torch.nn.Linear(2, 2))
    source = tmp_path / "source.pt"
    output = tmp_path / "prepared.pth"
    module.save(source)
    removed, count, digest = convert(source, output)
    assert removed == []
    assert count == 2
    assert len(digest) == 64
    assert output.is_file()


def test_prepare_openclip_checkpoint_refuses_overwrite(tmp_path: Path) -> None:
    source = tmp_path / "source.pth"
    output = tmp_path / "prepared.pth"
    torch.save({"input_resolution": 224, "weight": torch.ones(1)}, source)
    output.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        convert(source, output)
