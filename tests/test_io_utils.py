import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from douyin_style_profiler.io_utils import atomic_write_json, atomic_write_text


def test_atomic_write_json_supports_concurrent_writers(tmp_path):
    target = tmp_path / "shared.json"

    def write_many(writer: int) -> None:
        for sequence in range(12):
            atomic_write_json(
                {
                    "writer": writer,
                    "sequence": sequence,
                    "payload": str(writer) * 4096,
                },
                target,
            )

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(write_many, range(8)))

    result = json.loads(target.read_text(encoding="utf-8"))
    assert result["writer"] in range(8)
    assert result["sequence"] in range(12)
    assert result["payload"] == str(result["writer"]) * 4096
    assert not list(tmp_path.glob(f".{target.name}.*.tmp"))


def test_atomic_write_text_cleans_temp_file_when_replace_fails(tmp_path, monkeypatch):
    target = tmp_path / "report.md"
    target.write_text("previous", encoding="utf-8")

    def fail_replace(self, other):
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail_replace)

    with pytest.raises(OSError, match="replace failed"):
        atomic_write_text("partial", target)

    assert target.read_text(encoding="utf-8") == "previous"
    assert not list(tmp_path.glob(f".{target.name}.*.tmp"))
