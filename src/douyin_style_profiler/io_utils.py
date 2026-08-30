from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4


def atomic_write_text(content: str, path: str | Path, *, encoding: str = "utf-8") -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        temp.write_text(content, encoding=encoding)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return str(target)


def atomic_write_json(value: Any, path: str | Path) -> str:
    return atomic_write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        path,
    )
