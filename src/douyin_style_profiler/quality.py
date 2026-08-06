from __future__ import annotations

from typing import Any, Dict

from .schemas import STYLE_MODULE_KEYS


SPEECH_ONLY_KEYS = ("expression_style", "cta", "emotion_analysis", "signature_mark")
CHECK_RECOMMENDATIONS = {
    "required_fields_complete": "补齐摘要和 10 个风格模块后再使用报告。",
    "all_observations_grounded": "删除无法在原始摘录中逐字找到的证据，或重新提取对应样本。",
    "llm_has_validated_observations": "至少保留一条通过逐字校验的模型观察。",
    "llm_observation_coverage_sufficient": "补充或重试证据提取，使至少一半样本拥有可回溯观察。",
    "metadata_mode_is_honest": "仅标题模式下不要推断口播句式、停顿、语速或情绪曲线。",
    "script_templates_available": "根据已验证结构重新生成至少一个可复用脚本模板。",
    "generation_tips_avoid_identity_copying": "移除照搬昵称、身份、口头禅或原句的建议。",
    "generation_tips_avoid_sensitive_collection": "移除索要聊天记录、流水、电话等敏感材料的建议。",
}


def evaluate_style_profile(data: Dict[str, Any]) -> Dict[str, Any]:
    """Return deterministic quality metrics for local and CI regression checks."""
    required = ["summary", *STYLE_MODULE_KEYS]
    present = [key for key in required if _has_value(data.get(key))]
    completeness = round(len(present) / len(required), 3)

    evidence_index = data.get("evidence_index") or []
    observation_sources = [
        (observation, str(sample.get("source_excerpt") or ""))
        for sample in evidence_index
        if isinstance(sample, dict)
        for observation in (sample.get("validated_observations") or [])
        if isinstance(observation, dict)
    ]
    observations = [item for item, _ in observation_sources]
    observed_sample_count = len(
        [
            sample
            for sample in evidence_index
            if isinstance(sample, dict) and bool(sample.get("validated_observations"))
        ]
    )
    evidence_sample_count = len([sample for sample in evidence_index if isinstance(sample, dict)])
    observation_coverage = (
        round(observed_sample_count / evidence_sample_count, 3) if evidence_sample_count else 0.0
    )
    grounded = [
        item
        for item, source in observation_sources
        if item.get("evidence") and item.get("claim") and str(item["evidence"]) in source
    ]
    grounded_rate = round(len(grounded) / len(observations), 3) if observations else 1.0
    generator = (data.get("analysis_metadata") or {}).get("generator")
    llm_has_validated_observations = generator != "llm" or bool(observations)
    timestamped_observations = [
        item for item in observations if item.get("start_ms") is not None and item.get("end_ms") is not None
    ]
    media_feature_samples = [
        item
        for item in evidence_index
        if isinstance(item, dict) and _has_successful_media_component(item.get("media_features") or {})
    ]

    unsupported_speech_claims = 0
    identity_copy_tips = [
        tip
        for tip in (data.get("generation_tips") or [])
        if any(marker in str(tip) for marker in ("自称固定", "称呼对方为", "复刻原句", "照搬"))
    ]
    unsafe_generation_tips = [
        tip
        for tip in (data.get("generation_tips") or [])
        if any(
            marker in str(tip)
            for marker in ("后台发资料", "聊天记录和流水", "数据必须具象", "口语词密度", "电话号码")
        )
    ]
    if data.get("analysis_mode") == "metadata_only":
        for key in SPEECH_ONLY_KEYS:
            value = data.get(key) or {}
            if not isinstance(value, dict) or value.get("evidence_status") != "insufficient":
                unsupported_speech_claims += 1

    checks = {
        "required_fields_complete": completeness == 1.0,
        "all_observations_grounded": grounded_rate == 1.0,
        "llm_has_validated_observations": llm_has_validated_observations,
        "llm_observation_coverage_sufficient": generator != "llm" or observation_coverage >= 0.5,
        "metadata_mode_is_honest": unsupported_speech_claims == 0,
        "script_templates_available": bool(data.get("script_templates")),
        "generation_tips_avoid_identity_copying": not identity_copy_tips,
        "generation_tips_avoid_sensitive_collection": not unsafe_generation_tips,
    }
    failed_checks = [key for key, passed in checks.items() if not passed]
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "failed_checks": failed_checks,
        "recommendations": [CHECK_RECOMMENDATIONS[key] for key in failed_checks],
        "metrics": {
            "required_field_rate": completeness,
            "validated_observation_count": len(observations),
            "evidence_sample_count": evidence_sample_count,
            "observed_sample_count": observed_sample_count,
            "observation_sample_coverage": observation_coverage,
            "grounded_observation_rate": grounded_rate,
            "unsupported_speech_claims": unsupported_speech_claims,
            "transcript_coverage": float(data.get("transcript_coverage") or 0.0),
            "timestamped_observation_count": len(timestamped_observations),
            "media_feature_sample_count": len(media_feature_samples),
            "style_evolution_status": (data.get("style_evolution") or {}).get("status", "unknown"),
            "identity_copy_tip_count": len(identity_copy_tips),
            "unsafe_generation_tip_count": len(unsafe_generation_tips),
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


def _has_successful_media_component(features: Dict[str, Any]) -> bool:
    if features.get("successful_components"):
        return True
    return features.get("status") == "success"
