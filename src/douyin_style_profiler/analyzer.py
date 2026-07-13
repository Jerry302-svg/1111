from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional

from .llm import LLMClient
from .schemas import STYLE_MODULE_KEYS, StyleProfile, VideoItem


def analyze_style(
    transcripts: Iterable[str],
    nickname: str = "对标账号",
    source_url: str = "",
    llm_client: Optional[LLMClient] = None,
    samples: Optional[List[Dict[str, Any]]] = None,
    evidence_samples: Optional[List[Dict[str, Any]]] = None,
    analysis_mode: str = "full_transcript",
    transcript_coverage: float = 1.0,
    quality_warnings: Optional[List[str]] = None,
    observation_limit: int = 8,
) -> StyleProfile:
    clean_transcripts = [text.strip() for text in transcripts if text and text.strip()]
    if not clean_transcripts:
        raise ValueError("至少需要一条转写文本才能生成风格分析")
    if llm_client:
        source_samples = evidence_samples or _transcripts_to_evidence_samples(clean_transcripts)
        observations, observation_warnings = collect_sample_observations(
            source_samples,
            llm_client,
            limit=observation_limit,
        )
        prompt = build_style_prompt(
            clean_transcripts,
            nickname=nickname,
            source_url=source_url,
            evidence_samples=source_samples,
            observations=observations,
            analysis_mode=analysis_mode,
        )
        raw = llm_client.complete(prompt, temperature=0.2, max_tokens=5000)
        missing = style_profile_validation_errors(raw)
        if missing:
            repaired = llm_client.complete(
                build_style_repair_prompt(raw, missing, analysis_mode=analysis_mode),
                temperature=0.0,
                max_tokens=5000,
            )
            repaired_missing = style_profile_validation_errors(repaired)
            if repaired_missing:
                raise ValueError(f"LLM 风格档案缺少必要内容：{', '.join(repaired_missing)}")
            raw = repaired
        profile = parse_llm_style_profile(
            raw,
            nickname=nickname,
            source_url=source_url,
            sample_count=len(clean_transcripts),
            samples=samples or [],
        )
        return _attach_evidence_quality(
            profile,
            evidence_samples=source_samples,
            observations=observations,
            analysis_mode=analysis_mode,
            transcript_coverage=transcript_coverage,
            quality_warnings=[*(quality_warnings or []), *observation_warnings],
            llm_client=llm_client,
        )
    profile = deterministic_style_profile(clean_transcripts, nickname=nickname, source_url=source_url, samples=samples or [])
    if analysis_mode == "metadata_only":
        _degrade_speech_only_sections(profile)
    return _attach_evidence_quality(
        profile,
        evidence_samples=evidence_samples or _transcripts_to_evidence_samples(clean_transcripts),
        observations=[],
        analysis_mode=analysis_mode,
        transcript_coverage=transcript_coverage,
        quality_warnings=quality_warnings or [],
        llm_client=None,
    )


def analyze_video_items(
    videos: Iterable[VideoItem],
    nickname: str = "对标账号",
    source_url: str = "",
    llm_client: Optional[LLMClient] = None,
    sample_limit: int = 0,
    min_transcript_chars: int = 0,
) -> StyleProfile:
    selected, sample_metadata = select_analysis_samples(
        videos,
        sample_limit=sample_limit,
        min_transcript_chars=min_transcript_chars,
    )
    evidence_samples, analysis_mode, transcript_coverage = build_evidence_samples(selected)
    quality_warnings = _analysis_quality_warnings(analysis_mode, transcript_coverage)
    return analyze_style(
        transcripts=[video.transcript or video.title for video in selected],
        nickname=nickname,
        source_url=source_url,
        llm_client=llm_client,
        samples=sample_metadata,
        evidence_samples=evidence_samples,
        analysis_mode=analysis_mode,
        transcript_coverage=transcript_coverage,
        quality_warnings=quality_warnings,
    )


def select_analysis_samples(
    videos: Iterable[VideoItem],
    sample_limit: int = 0,
    min_transcript_chars: int = 0,
) -> tuple[List[VideoItem], List[Dict[str, Any]]]:
    min_chars = max(0, int(min_transcript_chars or 0))
    limit = max(0, int(sample_limit or 0))
    candidates = list(videos)
    selected = [video for video in candidates if len((video.transcript or video.title or "").strip()) >= min_chars]
    if not selected:
        selected = candidates
    selected = sorted(selected, key=lambda item: _sample_quality_score(item) // 20, reverse=True)
    if limit:
        selected = selected[:limit]
    samples = []
    for index, video in enumerate(selected, 1):
        transcript = (video.transcript or "").strip()
        text = transcript or (video.title or "").strip()
        quality_score, quality_notes = _sample_quality_details(video)
        samples.append(
            {
                "index": index,
                "sample_id": f"S{index}",
                "title": video.title or f"样本 {index}",
                "url": video.url,
                "transcript_chars": len(text),
                "has_transcript": bool(transcript),
                "preview": _preview_text(text),
                "quality_score": quality_score,
                "quality_notes": quality_notes,
                "credibility": _sample_credibility(quality_score, bool(transcript)),
                "evidence_source": "完整转写" if transcript else "标题/描述",
            }
        )
    return selected, samples


def build_evidence_samples(videos: Iterable[VideoItem]) -> tuple[List[Dict[str, Any]], str, float]:
    """Build source-labeled excerpts so metadata can never masquerade as speech."""
    items = list(videos)
    evidence_samples: List[Dict[str, Any]] = []
    transcript_count = 0
    for index, video in enumerate(items, 1):
        transcript = (video.transcript or "").strip()
        source_type = "transcript" if transcript else "title_description"
        if transcript:
            transcript_count += 1
        source_text = transcript or (video.title or "").strip()
        evidence_samples.append(
            {
                "sample_id": f"S{index}",
                "title": video.title,
                "url": video.url,
                "source_type": source_type,
                "text": source_text,
                "excerpt": _balanced_excerpt(source_text),
            }
        )
    coverage = round(transcript_count / len(items), 3) if items else 0.0
    if coverage == 1.0:
        mode = "full_transcript"
    elif coverage > 0:
        mode = "mixed_evidence"
    else:
        mode = "metadata_only"
    return evidence_samples, mode, coverage


def _transcripts_to_evidence_samples(transcripts: Iterable[str]) -> List[Dict[str, Any]]:
    return [
        {
            "sample_id": f"S{index}",
            "title": "",
            "url": "",
            "source_type": "transcript",
            "text": text,
            "excerpt": _balanced_excerpt(text),
        }
        for index, text in enumerate(transcripts, 1)
    ]


def _balanced_excerpt(text: str, limit: int = 1800) -> str:
    value = str(text or "").strip()
    if len(value) <= limit:
        return value
    head = int(limit * 0.62)
    tail = limit - head
    return f"{value[:head].rstrip()}\n[中段省略]\n{value[-tail:].lstrip()}"


def _analysis_quality_warnings(analysis_mode: str, transcript_coverage: float) -> List[str]:
    if analysis_mode == "metadata_only":
        return ["当前没有成功转写，只能分析标题/描述；不能可靠判断真实口播句长、停顿、情绪曲线和实际 CTA。"]
    if analysis_mode == "mixed_evidence":
        return [f"只有 {transcript_coverage:.0%} 的样本具有转写；口播类结论只应参考有转写的样本。"]
    return []


def build_sample_observation_prompt(sample: Dict[str, Any]) -> List[Dict[str, str]]:
    source_type = sample.get("source_type") or "title_description"
    allowed = (
        "可分析钩子、结构、句式、CTA 和情绪推进"
        if source_type == "transcript"
        else "只能分析标题钩子、选题包装和描述中明确出现的 CTA；禁止推断真实口播句长、停顿、语速或情绪曲线"
    )
    system = (
        "你是逐样本证据提取器。只输出严格 JSON object。每条 evidence 必须逐字来自输入，"
        "不得改写、拼接或补充原文。"
    )
    user = (
        f"sample_id={sample.get('sample_id')}\n"
        f"source_type={source_type}\n"
        f"约束：{allowed}\n"
        "输出格式：{\"sample_id\":\"S1\",\"observations\":["
        "{\"dimension\":\"hook\",\"claim\":\"简短判断\",\"evidence\":\"原文短句\"}]}\n\n"
        f"输入：\n{sample.get('excerpt') or ''}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_sample_observation(raw_text: str, *, sample_id: str, source_text: str) -> Dict[str, Any]:
    data = _extract_json(raw_text)
    observations = data.get("observations") or []
    valid: List[Dict[str, str]] = []
    for item in observations if isinstance(observations, list) else []:
        if not isinstance(item, dict):
            continue
        dimension = str(item.get("dimension") or "").strip()
        claim = str(item.get("claim") or "").strip()
        evidence = str(item.get("evidence") or "").strip()
        if not dimension or not claim or not evidence or evidence not in source_text:
            continue
        valid.append({"dimension": dimension, "claim": claim, "evidence": evidence})
    return {"sample_id": sample_id, "observations": valid}


def collect_sample_observations(
    evidence_samples: List[Dict[str, Any]],
    llm_client: LLMClient,
    *,
    limit: int = 8,
) -> tuple[List[Dict[str, Any]], List[str]]:
    observations: List[Dict[str, Any]] = []
    warnings: List[str] = []
    for sample in evidence_samples[: max(1, int(limit or 8))]:
        sample_id = str(sample.get("sample_id") or "")
        try:
            raw = llm_client.complete(build_sample_observation_prompt(sample), temperature=0.1, max_tokens=1000)
            parsed = parse_sample_observation(raw, sample_id=sample_id, source_text=str(sample.get("text") or ""))
            if parsed["observations"]:
                observations.append(parsed)
            else:
                warnings.append(f"{sample_id} 未提取到可回溯的逐字证据。")
        except Exception as exc:
            warnings.append(f"{sample_id} 证据提取失败：{exc}")
    return observations, warnings


def _sample_quality_details(video: VideoItem) -> tuple[int, List[str]]:
    transcript = (video.transcript or "").strip()
    text = transcript or (video.title or "").strip()
    metadata = video.metadata or {}
    try:
        comment_count = int(metadata.get("comment_count") or metadata.get("comments") or 0)
    except (TypeError, ValueError):
        comment_count = 0
    score = min(len(text), 240) // 4
    notes: List[str] = []
    if transcript:
        score += 80
        notes.append("完整转写")
    else:
        score += 20
        notes.append("标题/描述")
    if len(text) >= 80:
        score += 12
        notes.append("文本较长")
    elif not transcript and len(text) < 20:
        score -= 8
        notes.append("文本偏短")
    if video.like_count:
        score += min(int(video.like_count), 10000) // 1000
    if comment_count:
        score += min(comment_count, 300) // 10
        notes.append("评论互动较高")
    return max(0, int(score)), notes


def _sample_quality_score(video: VideoItem) -> int:
    return _sample_quality_details(video)[0]


def _sample_credibility(score: int, has_transcript: bool) -> str:
    if has_transcript and score >= 95:
        return "高"
    if has_transcript:
        return "中高"
    if score >= 45:
        return "中"
    return "低"


def build_style_prompt(
    transcripts: List[str],
    nickname: str,
    source_url: str = "",
    *,
    evidence_samples: Optional[List[Dict[str, Any]]] = None,
    observations: Optional[List[Dict[str, Any]]] = None,
    analysis_mode: str = "full_transcript",
) -> List[Dict[str, str]]:
    source_samples = evidence_samples or _transcripts_to_evidence_samples(transcripts)
    samples = json.dumps(
        [
            {
                "sample_id": item.get("sample_id"),
                "source_type": item.get("source_type"),
                "title": item.get("title"),
                "excerpt": item.get("excerpt"),
            }
            for item in source_samples[:20]
        ],
        ensure_ascii=False,
        indent=2,
    )
    observation_text = json.dumps(observations or [], ensure_ascii=False, indent=2)
    system = (
        "你是短视频对标账号风格分析专家。你只分析表达风格、结构、选题方式和用户心理，"
        "不要评价账号本人，不要复刻具体事实，不要输出营销废话。"
        "输出必须是严格 JSON object，不要 markdown。所有稳定模式都必须列出 evidence_sample_ids；"
        "只把至少两个样本共同支持的模式称为稳定模式，单样本内容必须标为偶发现象。"
    )
    if analysis_mode == "metadata_only":
        system += (
            "当前全部输入都是标题/描述，不是口播转写。禁止推断句长、停顿、语速、真实口头禅、"
            "实际口播 CTA 或情绪曲线；对应字段必须明确写 evidence_status=insufficient。"
        )
    elif analysis_mode == "mixed_evidence":
        system += "当前证据混合了转写和标题描述；口播结论只能引用 source_type=transcript 的样本。"
    user = f"""
请基于以下对标账号视频转写，生成结构化风格档案。

账号昵称：{nickname}
账号链接：{source_url or "未提供"}
分析模式：{analysis_mode}

必须包含这些顶层字段：
summary, hook, content_structure, expression_style, cta, topic_selection, overall_tone,
emotion_analysis, user_psychology, signature_mark, generation_tips

字段要求：
- summary: 一句话概括这个账号的可学习风格。
- hook: 开头钩子的常见方式、句式、禁忌。
- content_structure: 内容推进结构。
- expression_style: 句长、口语密度、停顿、转折、真实口播感。
- cta: 常见互动引导方式。
- topic_selection: 这个账号如何选题、如何放大用户痛点。
- overall_tone: 整体语气。
- emotion_analysis: 情绪曲线。
- user_psychology: 目标用户心理。
- signature_mark: 标志性表达、常用句式、节奏标记。
- generation_tips: 8-12 条可执行生成建议。

经过逐字校验的单样本观察：
{observation_text}

带来源类型的样本：
{samples}
""".strip()
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def style_profile_validation_errors(raw_text: str) -> List[str]:
    try:
        data = _extract_json(raw_text)
    except ValueError:
        return ["valid_json"]
    required = ["summary", *STYLE_MODULE_KEYS]
    return [key for key in required if not _has_value(data.get(key))]


def build_style_repair_prompt(raw_text: str, missing: List[str], *, analysis_mode: str) -> List[Dict[str, str]]:
    system = (
        "你是严格的 JSON 修复器。只返回一个合法 JSON object，不要解释、markdown 或思考过程。"
        "保留原有内容，并补齐缺失字段。不得创造输入中不存在的证据。"
    )
    if analysis_mode == "metadata_only":
        system += " 对口播类字段用 evidence_status=insufficient 明确表示证据不足。"
    user = (
        f"缺失或无效字段：{', '.join(missing)}\n"
        f"必须包含：summary, {', '.join(STYLE_MODULE_KEYS)}\n\n"
        f"待修复输出：\n{raw_text[:14000]}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_llm_style_profile(
    raw_text: str,
    nickname: str = "对标账号",
    source_url: str = "",
    sample_count: int = 0,
    samples: Optional[List[Dict[str, Any]]] = None,
) -> StyleProfile:
    data = _extract_json(raw_text)
    if "style_report" in data and isinstance(data["style_report"], dict):
        nested = data["style_report"]
        for key in ["hook", "content_structure", "expression_style", "cta", "topic_selection", "overall_tone"]:
            data.setdefault(key, nested.get(key))
    tips = data.get("generation_tips") or []
    if isinstance(tips, str):
        tips = [line.strip("- ").strip() for line in tips.splitlines() if line.strip()]
    profile = StyleProfile(
        nickname=nickname,
        source_url=source_url,
        summary=str(data.get("summary") or "").strip(),
        hook=_as_dict(data.get("hook")),
        content_structure=_as_dict(data.get("content_structure")),
        expression_style=_as_dict(data.get("expression_style")),
        cta=_as_dict(data.get("cta")),
        topic_selection=_as_dict(data.get("topic_selection")),
        overall_tone=_as_dict(data.get("overall_tone")),
        emotion_analysis=_as_dict(data.get("emotion_analysis")),
        user_psychology=_as_dict(data.get("user_psychology")),
        signature_mark=_as_dict(data.get("signature_mark")),
        generation_tips=[str(item).strip() for item in tips if str(item).strip()],
        samples=samples or [],
        sample_count=sample_count,
    )
    profile.style_report = profile.to_dict()["style_report"]
    return profile


def deterministic_style_profile(
    transcripts: List[str],
    nickname: str,
    source_url: str = "",
    samples: Optional[List[Dict[str, Any]]] = None,
) -> StyleProfile:
    joined = "\n".join(transcripts)
    first_sentences = _top_sentences(joined, limit=5)
    question_ratio = joined.count("？") + joined.count("?")
    cta_terms = [term for term in ["评论区", "私信", "留言", "收藏", "转发", "关注"] if term in joined]
    filler_terms = [term for term in ["嗯", "其实", "说白了", "你看", "换个说法", "先别急"] if term in joined]
    profile = StyleProfile(
        nickname=nickname,
        source_url=source_url,
        sample_count=len(transcripts),
        summary="短句推进、先降低焦虑，再给目标用户一个可执行动作。",
        hook={
            "pattern": "常用提醒、反问或具体场景开头。",
            "examples": first_sentences,
            "question_density": question_ratio,
        },
        content_structure={
            "pattern": "痛点/误区 -> 解释判断 -> 具体步骤 -> 互动引导",
            "pace": "每段只推进一个小判断，避免长篇理论。",
        },
        expression_style={
            "sentence": "偏短句、口语化、动作导向。",
            "fillers": filler_terms or ["其实", "你看", "说白了"],
            "natural_speech": "允许轻微停顿和换个说法，避免书面报告腔。",
        },
        cta={
            "pattern": "把用户当前卡点留到评论区或私信。",
            "observed_terms": cta_terms or ["评论区"],
        },
        topic_selection={
            "pattern": "优先选择用户容易焦虑、误判或不知道下一步的具体问题。",
            "source": "来自视频转写中的高频场景和问题表达。",
        },
        overall_tone={
            "tone": "稳、直接、有陪伴感",
            "boundary": "可以有冲突感，但不辱骂，不夸大结果。",
        },
        emotion_analysis={
            "opening": "先接住焦虑",
            "middle": "把问题拆小",
            "ending": "给一个低门槛行动",
        },
        user_psychology={
            "surface_need": "想知道这件事该怎么办",
            "deep_fear": "怕走错第一步、浪费时间或被对方拿捏",
            "trust_trigger": "具体场景、明确步骤、保守边界",
        },
        signature_mark={
            "phrases": filler_terms or ["先别急", "说白了", "你看"],
            "rhythm": "先提醒，再解释，再给动作",
        },
        generation_tips=[
            "开头先用一个具体问题或提醒，不要自我介绍。",
            "每 1-2 句推进一个判断，避免长句堆概念。",
            "中段必须给用户一个能马上执行的小动作。",
            "不要复制对标账号的事实、案例和身份，只学习结构和表达。",
            "结尾用评论区/私信引导用户留下具体场景。",
            "语气可以直接，但不要辱骂、恐吓或承诺结果。",
            "加入自然口语连接词，比如“其实”“你看”“说白了”。",
            "保持目标用户视角一致，正文里的“你”只指目标用户。",
        ],
        samples=samples or [],
    )
    profile.style_report = profile.to_dict()["style_report"]
    return profile


def _degrade_speech_only_sections(profile: StyleProfile) -> None:
    insufficient = {
        "evidence_status": "insufficient",
        "reason": "只有标题/描述，没有成功转写，不能可靠判断真实口播表现。",
    }
    profile.expression_style = dict(insufficient)
    profile.cta = dict(insufficient)
    profile.emotion_analysis = dict(insufficient)
    profile.signature_mark = dict(insufficient)
    profile.summary = f"基于标题/描述的有限分析：{profile.summary}"
    profile.style_report = profile.to_dict()["style_report"]


def _attach_evidence_quality(
    profile: StyleProfile,
    *,
    evidence_samples: List[Dict[str, Any]],
    observations: List[Dict[str, Any]],
    analysis_mode: str,
    transcript_coverage: float,
    quality_warnings: List[str],
    llm_client: Optional[LLMClient],
) -> StyleProfile:
    observations_by_id = {item.get("sample_id"): item.get("observations") or [] for item in observations}
    profile.analysis_mode = analysis_mode
    profile.transcript_coverage = transcript_coverage
    profile.quality_warnings = list(dict.fromkeys(warning for warning in quality_warnings if warning))
    profile.evidence_index = [
        {
            "sample_id": item.get("sample_id"),
            "source_type": item.get("source_type"),
            "title": item.get("title"),
            "url": item.get("url"),
            "validated_observations": observations_by_id.get(item.get("sample_id"), []),
        }
        for item in evidence_samples
    ]
    metadata: Dict[str, Any] = {
        "generator": "llm" if llm_client else "rules",
        "observation_count": sum(len(item.get("observations") or []) for item in observations),
    }
    if llm_client is not None:
        metadata["provider"] = llm_client.config.normalized_provider
        metadata["model"] = llm_client.config.model
    profile.analysis_metadata = metadata
    profile.style_report = profile.to_dict()["style_report"]
    return profile


def _extract_json(text: str) -> Dict[str, Any]:
    cleaned = (text or "").strip()
    candidates = _json_candidates(cleaned)
    parsed: List[Dict[str, Any]] = []
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            parsed.append(data)
    if not parsed:
        raise ValueError("LLM 没有返回合法 JSON object")
    return max(parsed, key=_style_json_score)


def _json_candidates(text: str) -> List[str]:
    candidates: List[str] = []
    variants = [text, _remove_thinking_blocks(text)]

    for variant in variants:
        for match in re.finditer(r"```(?:json)?\s*(.*?)\s*```", variant, re.DOTALL | re.IGNORECASE):
            candidates.append(match.group(1).strip())

    for variant in variants:
        stripped = re.sub(r"^```(?:json)?\s*", "", variant.strip(), flags=re.IGNORECASE).strip()
        stripped = re.sub(r"\s*```$", "", stripped).strip()
        candidates.extend(_balanced_json_objects(stripped))

    unique: List[str] = []
    seen = set()
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique


def _remove_thinking_blocks(text: str) -> str:
    return re.sub(r"<think\b[^>]*>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)


def _balanced_json_objects(text: str) -> List[str]:
    objects: List[str] = []
    start: Optional[int] = None
    in_string = False
    escaped = False
    depth = 0
    for index, char in enumerate(text):
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                objects.append(text[start : index + 1])
                start = None
    return objects


def _style_json_score(data: Dict[str, Any]) -> int:
    score = 0
    if _has_value(data.get("summary")):
        score += 2
    if isinstance(data.get("style_report"), dict):
        score += 2
    for key in STYLE_MODULE_KEYS:
        if _has_value(data.get(key)):
            score += 1
    return score


def _has_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set)):
        return any(_has_value(item) for item in value)
    if isinstance(value, dict):
        return any(_has_value(item) for item in value.values())
    return True


def _as_dict(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str) and not value.strip():
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return {"items": value}
    return {"text": str(value)}


def _top_sentences(text: str, limit: int = 5) -> List[str]:
    parts = re.split(r"[。！？!?；;\n]+", text)
    return [part.strip() for part in parts if part.strip()][:limit]


def _preview_text(text: str, limit: int = 80) -> str:
    value = " ".join(str(text or "").split()).strip()
    if len(value) <= limit:
        return value
    return value[:limit].rstrip() + "..."
