from pathlib import Path

import pytest

from jobman.board import BoardError, load_registry


def test_empty_yaml_assignment_key_means_no_assignments(tmp_path: Path):
    path = tmp_path / "board.yaml"
    path.write_text("""version: 1
experiments:
  - id: waiting
    title: Waiting experiment
    compatible_accelerators: [v6e-8]
    allowed_regions: [us-east5]
    assigned_resource_ids:
""")
    config = load_registry(path)
    assert config.experiments[0].assigned_resource_ids == []
    assert config.model_dump()["experiments"][0]["assigned_resource_ids"] == []


@pytest.mark.parametrize("invalid", ["q:0", "false", "1", "{}", "[q:0, q:0]"])
def test_invalid_assignment_lists_still_fail_closed(tmp_path: Path, invalid: str):
    path = tmp_path / "board.yaml"
    path.write_text("""version: 1
experiments:
  - id: waiting
    title: Waiting experiment
    compatible_accelerators: [v6e-8]
    allowed_regions: [us-east5]
    assigned_resource_ids: """ + invalid + "\n")
    with pytest.raises(BoardError):
        load_registry(path)
