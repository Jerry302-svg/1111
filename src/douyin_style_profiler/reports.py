from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from .schemas import StyleProfile
from .privacy import sanitize_profile_payload
from .quality import evaluate_style_profile


SECTION_TITLES = [
    ("hook", "1. 开头钩子"),
    ("content_structure", "2. 内容结构"),
    ("expression_style", "3. 表达方式"),
    ("cta", "4. 互动引导"),
    ("topic_selection", "5. 选题方式"),
    ("overall_tone", "6. 整体语气"),
    ("emotion_analysis", "7. 情绪曲线"),
    ("user_psychology", "8. 用户心理"),
    ("signature_mark", "9. 标志性表达"),
    ("generation_tips", "10. 生成建议"),
]


def render_markdown_report(profile: StyleProfile) -> str:
    quality_result = evaluate_style_profile(profile.to_dict())
    quality_metrics = quality_result["metrics"]
    media_features = [
        item.get("media_features") or {}
        for item in profile.evidence_index
        if item.get("media_features")
    ]
    media_success = sum(item.get("status") == "success" for item in media_features)
    media_partial = sum(item.get("status") == "partial" for item in media_features)
    lines = [
        f"# {profile.nickname} 风格分析报告",
        "",
        f"- 来源链接：{profile.source_url or '未提供'}",
        f"- 样本数量：{profile.sample_count}",
        f"- 生成时间：{profile.created_at}",
        f"- 一句话总结：{profile.summary}",
        "",
        "## 证据质量",
        "",
        f"- 自动质量门禁：{'通过' if quality_result['passed'] else '需要复核'}",
        f"- 分析模式：{_analysis_mode_label(profile.analysis_mode)}（{profile.analysis_mode}）",
        f"- 转写覆盖率：{profile.transcript_coverage:.0%}",
        f"- 生成方式：{profile.analysis_metadata.get('generator', 'unknown')}",
        f"- 已校验逐字证据：{profile.analysis_metadata.get('observation_count', 0)} 条",
        f"- 样本证据覆盖率：{quality_metrics['observation_sample_coverage']:.0%}",
        f"- 带时间戳样本：{sum(bool(item.get('timestamp_segment_count')) for item in profile.evidence_index)} 条",
        f"- 媒体特征：完整 {media_success} 条，部分可用 {media_partial} 条",
    ]
    if profile.quality_warnings:
        lines.append("- 质量提醒：")
        for warning in profile.quality_warnings:
            lines.append(f"  - {warning}")
    else:
        lines.append("- 质量提醒：当前样本证据完整。")
    cache_stats = profile.analysis_metadata.get("analysis_cache") or {}
    if cache_stats:
        lines.append(
            f"- 分析缓存：复用观察 {cache_stats.get('observation_hits', 0)} 条，"
            f"证据重试 {cache_stats.get('observation_retries', 0)} 次，"
            f"复用综合报告 {cache_stats.get('synthesis_hits', 0)} 次"
        )
    if not quality_result["passed"]:
        lines.append("- 质量修复建议：")
        for recommendation in quality_result["recommendations"]:
            lines.append(f"  - {recommendation}")
    lines.append("")
    lines.extend(_render_next_actions(profile))
    lines.append("")
    lines.extend(_render_quick_replication_checklist(profile))
    lines.append("")
    data = profile.to_dict()
    for key, title in SECTION_TITLES:
        lines.extend([f"## {title}", ""])
        value = data.get(key)
        lines.extend(_render_value(value))
        lines.append("")
    if profile.samples:
        lines.extend(["## 样本明细", ""])
        for sample in profile.samples:
            title = _short_text(sample.get("title") or f"样本 {sample.get('index', '')}".strip(), limit=72)
            url = _link("打开原视频", sample.get("url") or "")
            chars = sample.get("transcript_chars", 0)
            source = "转写稿" if sample.get("has_transcript") else "标题/描述"
            lines.append(f"- {title}（{source}，{chars} 字）：{url}")
            credibility = sample.get("credibility") or "未评级"
            evidence_source = sample.get("evidence_source") or source
            quality_score = sample.get("quality_score")
            score_text = f"，质量分：{quality_score}" if quality_score is not None else ""
            notes = sample.get("quality_notes") or []
            notes_text = f"，说明：{_compact(notes)}" if notes else ""
            lines.append(f"  - 可信度：{credibility}；证据：{evidence_source}{score_text}{notes_text}")
            preview = sample.get("preview") or sample.get("transcript_preview") or ""
            if preview:
                lines.append(f"  - 预览：{preview}")
            sample_id = sample.get("sample_id") or f"S{sample.get('index', '')}"
            evidence_entry = next(
                (item for item in profile.evidence_index if item.get("sample_id") == sample_id),
                {},
            )
            for observation in (evidence_entry.get("validated_observations") or [])[:4]:
                timestamp = _format_timestamp_range(observation.get("start_ms"), observation.get("end_ms"))
                lines.append(
                    f"  - 已校验证据{timestamp}（{observation.get('dimension', 'pattern')}）："
                    f"{observation.get('claim', '')} <- “{observation.get('evidence', '')}”"
                )
        lines.append("")
    lines.extend(["## 风格变化", ""])
    lines.extend(_render_value(profile.style_evolution))
    lines.append("")
    lines.extend(["## 可复用脚本模板", ""])
    for template in profile.script_templates:
        lines.append(f"### {template.get('name', '模板')}")
        lines.append("")
        lines.append(f"- 开头：{template.get('hook', '')}")
        lines.append(f"- 结构：{_compact(template.get('beats') or [])}")
        lines.append(f"- 互动：{template.get('cta', '')}")
        lines.append("")
    lines.extend([
        "## 原创迁移提示词",
        "",
        render_style_prompt(profile),
        "",
    ])
    return "\n".join(lines).strip() + "\n"


def render_style_prompt(profile: StyleProfile) -> str:
    if profile.analysis_mode == "metadata_only":
        return (
            f"请只参考该样本集合在标题和描述中可验证的内容包装方式："
            f"{_prompt_safe_text(profile.summary, profile.nickname)}\n"
            "当前没有口播转写，不要模仿句长、停顿、口头禅、语速或情绪曲线。\n"
            f"标题钩子：{_prompt_safe_text(_first_compact(profile.hook, ['common_patterns', 'pattern']), profile.nickname)}\n"
            f"内容结构：{_prompt_safe_text(_first_compact(profile.content_structure, ['stable_patterns', 'pattern']), profile.nickname)}\n"
            f"选题方式：{_prompt_safe_text(_first_compact(profile.topic_selection, ['stable_patterns', 'pattern']), profile.nickname)}\n"
            f"生成建议：{'；'.join(profile.generation_tips[:8])}"
        )
    return (
        f"请参考该样本集合的结构特征：{_prompt_safe_text(profile.summary, profile.nickname)}\n"
        "只学习结构、节奏、钩子、口语密度和互动方式，不复制原文、事实、身份或具体案例。\n"
        "必须使用创作者自己的真实身份和原创措辞；出现姓名、昵称、口头禅或具体数字案例时重新表达。\n"
        "涉及需要专业判断的高风险事实时，必须核验公开来源并经过对应领域审核。\n"
        f"开头方式：{_prompt_safe_text(_first_compact(profile.hook, ['common_patterns', 'pattern', 'text']), profile.nickname)}\n"
        f"内容结构：{_prompt_safe_text(_first_compact(profile.content_structure, ['stable_patterns', 'pattern', 'stages']), profile.nickname)}\n"
        f"表达方式：{_prompt_safe_text(_first_compact(profile.expression_style, ['sentence_length', 'sentence', 'tone']), profile.nickname)}\n"
        "互动引导：使用与内容相关的低风险互动，不收集聊天记录、流水、身份或其他个案材料，不承诺结果。\n"
        f"生成建议：{'；'.join(_prompt_safe_text(item, profile.nickname) for item in profile.generation_tips[:8])}"
    )


def _render_quick_replication_checklist(profile: StyleProfile) -> list[str]:
    tips = profile.generation_tips[:3]
    return [
        "## 结构迁移清单",
        "",
        f"- **钩子**：{_first_compact(profile.hook, ['common_patterns', 'pattern', 'text', 'templates'])}",
        f"- **结构**：{_first_compact(profile.content_structure, ['pattern', 'type', 'rhythm', 'text', 'stages'])}",
        f"- **口吻**：{_first_compact(profile.expression_style, ['sentence', 'sentence_length', 'tone', 'text'])}",
        f"- **互动**：{_first_compact(profile.cta, ['primary', 'pattern', 'common_forms', 'text'])}",
        f"- **先做**：{_compact(tips) if tips else '先复刻开头钩子、三段结构和结尾互动，不复制原事实。'}",
    ]


def _render_next_actions(profile: StyleProfile) -> list[str]:
    if profile.analysis_mode == "metadata_only":
        first = "先补充至少 3 条有效转写，再判断口播节奏、停顿、情绪曲线和真实互动方式。"
    elif profile.transcript_coverage < 0.8:
        first = "优先补齐缺失转写；当前只迁移有逐字证据支持的结构和表达特征。"
    else:
        first = "先用“结构迁移清单”制作一条原创样稿，再用脚本审计检查来源相似度和敏感信息。"
    return [
        "## 下一步动作",
        "",
        f"- {first}",
        "- 选择至少两个样本共同支持的稳定模式，不把单条视频的偶然表达当成账号固定风格。",
        "- 发布后记录 3 秒留存、完播和互动数据，用真实结果验证迁移策略。",
    ]


def _analysis_mode_label(value: str) -> str:
    return {
        "full_transcript": "完整转写分析",
        "mixed_evidence": "混合证据分析",
        "metadata_only": "仅标题与描述",
    }.get(value, "未知")


def write_outputs(profile: StyleProfile, output_dir: str | Path, *, redact_export: bool = False) -> Dict[str, str]:
    import json

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    profile_json = target / "style_profile.json"
    report_md = target / "style_report.md"
    prompt_txt = target / "style_prompt.txt"
    quality_json = target / "style_quality.json"
    _write_text_atomic(profile_json, json.dumps(profile.to_dict(), ensure_ascii=False, indent=2))
    _write_text_atomic(report_md, render_markdown_report(profile))
    _write_text_atomic(prompt_txt, render_style_prompt(profile))
    _write_text_atomic(
        quality_json,
        json.dumps(evaluate_style_profile(profile.to_dict()), ensure_ascii=False, indent=2),
    )
    outputs = {
        "style_profile": str(profile_json),
        "style_report": str(report_md),
        "style_prompt": str(prompt_txt),
        "style_quality": str(quality_json),
    }
    if redact_export:
        safe_payload = sanitize_profile_payload(profile.to_dict())
        safe_profile = StyleProfile(**safe_payload)
        safe_json = target / "style_profile.share.json"
        safe_report = target / "style_report.share.md"
        _write_text_atomic(safe_json, json.dumps(safe_payload, ensure_ascii=False, indent=2))
        _write_text_atomic(safe_report, render_markdown_report(safe_profile))
        outputs["share_profile"] = str(safe_json)
        outputs["share_report"] = str(safe_report)
    return outputs


def _write_text_atomic(path: Path, content: str) -> None:
    temp = path.with_suffix(f"{path.suffix}.tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def _format_timestamp_range(start_ms: Any, end_ms: Any) -> str:
    if start_ms is None and end_ms is None:
        return ""

    def display(value: Any) -> str:
        seconds = max(0, int(value or 0) // 1000)
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    return f" [{display(start_ms)}-{display(end_ms)}]"


def _render_value(value: Any) -> list[str]:
    if isinstance(value, dict):
        if set(value.keys()) == {"text"}:
            return [f"- {_compact(value.get('text'))}"]
        lines: list[str] = []
        for key, item in value.items():
            if _is_complex(item):
                lines.append(f"- **{key}**：")
                lines.extend(_render_nested(item, indent=2))
            else:
                lines.append(f"- **{key}**：{_compact(item)}")
        return lines
    if isinstance(value, list):
        return _render_nested(value, indent=0)
    return [str(value)]


def _render_nested(value: Any, indent: int = 0) -> list[str]:
    prefix = " " * indent
    if isinstance(value, list):
        lines: list[str] = []
        for item in value:
            if isinstance(item, dict):
                lines.extend(_render_nested(item, indent=indent + 2))
            elif isinstance(item, list):
                lines.extend(_render_nested(item, indent=indent + 2))
            else:
                lines.append(f"{prefix}- {_compact(item)}")
        return lines
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            if _is_complex(item):
                lines.append(f"{prefix}- {key}：")
                lines.extend(_render_nested(item, indent=indent + 2))
            else:
                lines.append(f"{prefix}- {key}：{_compact(item)}")
        return lines
    return [f"{prefix}- {_compact(value)}"]


def _compact(value: Any) -> str:
    if isinstance(value, dict):
        if set(value.keys()) == {"text"}:
            return _compact(value.get("text"))
        return "；".join(f"{key}: {_compact(item)}" for key, item in value.items())
    if isinstance(value, list):
        return "、".join(_compact(item) for item in value)
    return str(value)


def _first_compact(data: Dict[str, Any], preferred_keys: list[str]) -> str:
    if not data:
        return "未提取到稳定模式"
    for key in preferred_keys:
        value = data.get(key)
        if _has_content(value):
            return _short_text(_compact(value), limit=120)
    for value in data.values():
        if _has_content(value):
            return _short_text(_compact(value), limit=120)
    return "未提取到稳定模式"


def _has_content(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, dict):
        return any(_has_content(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_content(item) for item in value)
    return True


def _is_complex(value: Any) -> bool:
    return isinstance(value, (dict, list))


def _link(label: str, url: str) -> str:
    value = (url or "").strip()
    if not value:
        return "未提供"
    return f"[{label}]({value})"


def _short_text(value: Any, limit: int = 72) -> str:
    text = " ".join(str(value or "").split()).strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def _prompt_safe_text(value: Any, nickname: str) -> str:
    import re

    text = str(value or "")
    if nickname:
        text = text.replace(nickname, "该样本账号")
    text = re.sub(r"(?:我是)?[\u4e00-\u9fff]{1,5}律师", "原创身份称谓", text)
    text = re.sub(r"(['\"“]).{1,40}?(['\"”])", "【原创表达槽位】", text)
    text = re.sub(r"e\.g\.[^)]{1,60}", "例子请自行原创", text, flags=re.IGNORECASE)
    text = re.sub(r"evidence_sample_ids:[^；]+", "", text)
    text = re.sub(r"（[^）]{1,100}）", "（示例需原创）", text)
    text = re.sub(
        r"(?:\d+(?:\.\d+)?|[一二三四五六七八九十百千万两零〇]+)(?:万|元|块|%|％)",
        "【量化信息】",
        text,
    )
    text = re.sub(
        r"后台发资料型：[^；]+",
        "低风险互动型：只邀请一般性、非敏感场景，不收集聊天记录、流水或身份材料",
        text,
    )
    text = text.replace("聊天记录和流水", "非敏感的一般场景")
    text = text.replace("私信提供", "避免收集")
    text = text.replace("引导发资料到后台", "不收集敏感材料的互动")
    text = text.replace("律师兜底", "专业边界")
    text = text.replace("律师协助", "专业审核")
    text = text.replace("私信引流", "低风险互动")
    text = text.replace("大姐式", "直接且有陪伴感的")
    text = text.replace("别怪姐说话难听", "【原创口语连接词】")
    text = text.replace("你敢信", "【原创反问】")
    text = text.replace("护身符", "可执行清单")
    text = text.replace("可执行清单清单", "可执行清单")
    text = text.replace("/【", "【").replace("】/", "】")
    text = re.sub(r"(?:懵了吧|傻姑娘|砸锅卖铁|躲被窝里哭)(?:、)?", "", text)
    text = re.sub(r"(?:【原创表达槽位】\s*){2,}", "【原创表达槽位】", text)
    return text
