from __future__ import annotations

from typing import Any, Dict

from .schemas import STYLE_MODULE_KEYS


SPEECH_ONLY_KEYS = ("expression_style", "cta", "emotion_analysis", "signature_mark")


def evaluate_style_profile(data: Dict[str, Any]) -> Dict[str, Any]:
    """Return deterministic quality metrics for local and CI regression checks."""
    required = ["summary", *STYLE_MODULE_KEYS]
    present = [key for key in required if _has_value(data.get(key))]
    completeness = round(len(present) / len(required), 3)

    evidence_index = data.get("evidence_index") or []
    observations = [
        observation
        for sample in evidence_index
        if isinstance(sample, dict)
        for observation in (sample.get("validated_observations") or [])
        if isinstance(observation, dict)
    ]
    grounded = [item for item in observations if item.get("evidence") and item.get("claim")]
    grounded_rate = round(len(grounded) / len(observations), 3) if observations else 1.0
    generator = (data.get("analysis_metadata") or {}).get("generator")
    llm_has_validated_observations = generator != "llm" or bool(observations)

    unsupported_speech_claims = 0
    if data.get("analysis_mode") == "metadata_only":
        for key in SPEECH_ONLY_KEYS:
            value = data.get(key) or {}
            if not isinstance(value, dict) or value.get("evidence_status") != "insufficient":
                unsupported_speech_claims += 1

    checks = {
        "required_fields_complete": completeness == 1.0,
        "all_observations_grounded": grounded_rate == 1.0,
        "llm_has_validated_observations": llm_has_validated_observations,
        "metadata_mode_is_honest": unsupported_speech_claims == 0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "required_field_rate": completeness,
            "validated_observation_count": len(observations),
            "grounded_observation_rate": grounded_rate,
            "unsupported_speech_claims": unsupported_speech_claims,
            "transcript_coverage": float(data.get("transcript_coverage") or 0.0),
        },
    }


def _has_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, dict):
        return any(_has_value(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_has_value(item) for item in value)
    return True
