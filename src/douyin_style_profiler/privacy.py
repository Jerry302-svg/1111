from __future__ import annotations

import hashlib
import re
from copy import deepcopy
from typing import Any, Dict


SENSITIVE_PATTERNS = (
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[手机号已隐藏]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[邮箱已隐藏]"),
    (
        re.compile(
            r"(?i)(?:微信|vx|v信|wechat)(?:\s*(?:微信|vx|v信|wechat))*\s*[:：]?\s*[A-Za-z][A-Za-z0-9_-]{5,19}"
        ),
        "[联系方式已隐藏]",
    ),
    (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "[证件号已隐藏]"),
)


def redact_sensitive_text(value: Any) -> str:
    text = str(value or "")
    for pattern, replacement in SENSITIVE_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def pseudonymize(value: str, prefix: str = "账号") -> str:
    clean = str(value or "").strip()
    if not clean:
        return prefix
    digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}-{digest}"


def sanitize_profile_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Create a share-safe copy without changing the internal analysis data."""
    sanitized = _redact_value(deepcopy(payload))
    sanitized["nickname"] = pseudonymize(str(payload.get("nickname") or ""))
    if sanitized.get("source_url"):
        sanitized["source_url"] = "[来源链接已隐藏]"
    for sample in sanitized.get("samples") or []:
        if isinstance(sample, dict) and sample.get("url"):
            sample["url"] = "[视频链接已隐藏]"
    for evidence in sanitized.get("evidence_index") or []:
        if isinstance(evidence, dict) and evidence.get("url"):
            evidence["url"] = "[视频链接已隐藏]"
    return sanitized


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact_value(item) for key, item in value.items()}
    return value
