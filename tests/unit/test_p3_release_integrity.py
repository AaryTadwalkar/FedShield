"""Guard the original release hashes on every checkout."""

from hashlib import file_digest
import json
from pathlib import Path

import pytest


RELEASES = Path(__file__).resolve().parents[2] / "from person 2"
CPU_RELEASE = "fedshield_v1_dev101_axis_r8_demo_v1"


@pytest.mark.parametrize(
    ("directory", "index", "expected_digest", "expected_count"),
    [
        (
            RELEASES / CPU_RELEASE / CPU_RELEASE,
            "sha256_index.json",
            "cdaa2affd0411c67cf0424000b5ca1492047ba5ba5101e5d25cac232d177ab62",
            17,
        ),
        (
            RELEASES / "fedshield_person2_research_evidence_v1",
            "SHA256SUMS.json",
            "2dbf78c6285084ac2ce4c1b4602f251b914c1466570a8907d12f11672bb6e924",
            81,
        ),
    ],
    ids=["cpu-model", "research-evidence"],
)
def test_release_keeps_original_byte_hashes(directory, index, expected_digest, expected_count):
    with (directory / index).open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == expected_digest
    entries = json.loads((directory / index).read_bytes())
    assert len(entries) == expected_count
    for relative_path, expected in entries.items():
        with (directory / relative_path).open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == expected, relative_path
