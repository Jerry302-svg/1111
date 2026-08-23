from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional

from .analyzer import analyze_video_items
from .collector import collect_profile_topn, load_video_items, save_video_items
from .llm import LLMClient
from .media import collect_and_download_profile, download_video_items, transcribe_video_items
from .quality import evaluate_style_profile
from .reports import write_outputs
from .schemas import VideoItem


Collector = Callable[[str, int, str | Path, bool], Awaitable[List[VideoItem]]]
Downloader = Callable[[Iterable[VideoItem], str | Path, str | Path, bool], List[VideoItem]]
Transcriber = Callable[[Iterable[VideoItem]], List[VideoItem]]

RUN_MANIFEST_SCHEMA_VERSION = 2
RUN_ARTIFACT_FILES = {
    "profile_videos": "profile_videos.json",
    "transcripts": "transcripts.json",
    "style_profile": "style_profile.json",
    "style_report": "style_report.md",
    "style_prompt": "style_prompt.txt",
    "style_quality": "style_quality.json",
    "share_profile": "style_profile.share.json",
    "share_report": "style_report.share.md",
}
REQUIRED_COMPLETED_ARTIFACTS = (
    "profile_videos",
    "transcripts",
    "style_profile",
    "style_report",
    "style_prompt",
    "style_quality",
)
STAGE_PARAMETER_KEYS = {
    "collect": ("profile_url", "top_n", "sample_strategy"),
    "download": ("profile_url", "top_n", "sample_strategy", "download", "keep_video"),
    "transcribe": ("profile_url", "top_n", "sample_strategy", "download", "keep_video", "transcribe"),
    "analyze": (
        "profile_url",
        "top_n",
        "sample_strategy",
        "sample_limit",
        "min_transcript_chars",
        "llm_provider",
        "llm_model",
    ),
}


def write_transcripts(items: Iterable[VideoItem], path: str | Path) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(f"{target.suffix}.tmp")
    temp.write_text(
        json.dumps([item.to_dict() for item in items], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp.replace(target)
    return str(target)


def write_run_manifest(
    *,
    root: str | Path,
    profile_url: str,
    nickname: str,
    top_n: int,
    stages: Dict[str, Dict[str, Any]],
    items: Iterable[VideoItem],
    parameters: Optional[Dict[str, Any]] = None,
    status: str = "completed",
) -> str:
    target = Path(root) / "run_manifest.json"
    payload = {
        "artifact_schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "profile_url": profile_url,
        "nickname": nickname,
        "top_n": top_n,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "status": status,
        "parameters": parameters or {},
        "parameter_hash": _parameter_hash(parameters or {}),
        "stage_parameter_hashes": {
            stage: _stage_parameter_hash(parameters or {}, stage)
            for stage in STAGE_PARAMETER_KEYS
        },
        "stages": stages,
        "items": [_manifest_item(item) for item in items],
        "artifact_hashes": {
            name: _file_hash(Path(root) / filename)
            for name, filename in RUN_ARTIFACT_FILES.items()
            if (Path(root) / filename).exists()
        },
    }
    temp = target.with_suffix(f"{target.suffix}.tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(target)
    return str(target)


def _parameter_hash(parameters: Dict[str, Any]) -> str:
    payload = json.dumps(parameters, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _stage_parameter_hash(parameters: Dict[str, Any], stage: str) -> str:
    keys = STAGE_PARAMETER_KEYS[stage]
    return _parameter_hash({key: parameters.get(key) for key in keys})


def _file_hash(path: str | Path) -> str:
    target = Path(path)
    if not target.exists() or not target.is_file():
        return ""
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def verify_run_manifest(
    path: str | Path,
    *,
    require_quality_pass: bool = True,
) -> Dict[str, Any]:
    target = Path(path)
    if target.is_dir():
        target = target / "run_manifest.json"
    errors: List[str] = []
    warnings: List[str] = []
    verified_artifacts: List[str] = []
    try:
        manifest = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        return {
            "passed": False,
            "manifest": str(target),
            "schema_version": None,
            "status": "unreadable",
            "quality_gate_passed": False,
            "verified_artifacts": [],
            "verified_checks": [],
            "warnings": [],
            "errors": [f"无法读取运行清单：{exc}"],
        }
    if not isinstance(manifest, dict):
        errors.append("运行清单必须是 JSON 对象")
        manifest = {}
    schema_version = manifest.get("artifact_schema_version")
    if schema_version != RUN_MANIFEST_SCHEMA_VERSION:
        errors.append(
            f"运行清单版本不兼容：期望 {RUN_MANIFEST_SCHEMA_VERSION}，实际 {schema_version!r}"
        )
    status = str(manifest.get("status") or "unknown")
    if status != "completed":
        errors.append(f"运行尚未完成：status={status}")
    verified_checks: List[str] = []
    parameters = manifest.get("parameters")
    if not isinstance(parameters, dict):
        errors.append("运行清单缺少有效的 parameters")
        parameters = {}
    elif manifest.get("parameter_hash") != _parameter_hash(parameters):
        errors.append("总参数指纹不匹配")
    else:
        verified_checks.append("parameter_hash")
    stage_parameter_hashes = manifest.get("stage_parameter_hashes")
    if not isinstance(stage_parameter_hashes, dict):
        errors.append("运行清单缺少 stage_parameter_hashes")
    else:
        invalid_stages = [
            stage
            for stage in STAGE_PARAMETER_KEYS
            if stage_parameter_hashes.get(stage) != _stage_parameter_hash(parameters, stage)
        ]
        if invalid_stages:
            errors.append(f"阶段参数指纹不匹配：{', '.join(invalid_stages)}")
        else:
            verified_checks.append("stage_parameter_hashes")
    if manifest.get("profile_url") != parameters.get("profile_url"):
        errors.append("顶层 profile_url 与 parameters 不一致")
    if manifest.get("top_n") != parameters.get("top_n"):
        errors.append("顶层 top_n 与 parameters 不一致")
    if not any(error.startswith("顶层") for error in errors):
        verified_checks.append("run_parameters")
    artifact_hashes = manifest.get("artifact_hashes")
    if not isinstance(artifact_hashes, dict):
        errors.append("运行清单缺少 artifact_hashes")
        artifact_hashes = {}
    for name in REQUIRED_COMPLETED_ARTIFACTS:
        if not artifact_hashes.get(name):
            errors.append(f"缺少核心产物哈希：{name}")
    for name, expected_hash in artifact_hashes.items():
        filename = RUN_ARTIFACT_FILES.get(name)
        if not filename:
            warnings.append(f"跳过未知产物：{name}")
            continue
        if not expected_hash:
            errors.append(f"产物哈希为空：{name}")
            continue
        artifact_path = target.parent / filename
        actual_hash = _file_hash(artifact_path)
        if not actual_hash:
            errors.append(f"产物不存在：{filename}")
        elif actual_hash != expected_hash:
            errors.append(f"产物哈希不匹配：{filename}")
        else:
            verified_artifacts.append(name)
    manifest_items = manifest.get("items")
    if not isinstance(manifest_items, list):
        errors.append("运行清单缺少有效的 items")
    else:
        collection_counts_valid = True
        for name in ("profile_videos", "transcripts"):
            if name not in verified_artifacts:
                collection_counts_valid = False
                continue
            filename = RUN_ARTIFACT_FILES[name]
            try:
                collection = json.loads((target.parent / filename).read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError) as exc:
                errors.append(f"无法读取集合产物 {filename}：{exc}")
                collection_counts_valid = False
                continue
            if not isinstance(collection, list):
                errors.append(f"集合产物格式无效：{filename}")
                collection_counts_valid = False
            elif len(collection) != len(manifest_items):
                errors.append(
                    f"产物条目数不匹配：{filename}={len(collection)}，manifest={len(manifest_items)}"
                )
                collection_counts_valid = False
        if collection_counts_valid:
            verified_checks.append("item_counts")
    quality_gate_passed = False
    quality_state_valid = False
    quality_path = target.parent / RUN_ARTIFACT_FILES["style_quality"]
    try:
        quality_result = json.loads(quality_path.read_text(encoding="utf-8"))
        if not isinstance(quality_result, dict) or not isinstance(
            quality_result.get("passed"), bool
        ):
            errors.append("质量报告缺少布尔 passed 状态")
        else:
            quality_gate_passed = quality_result["passed"]
            quality_state_valid = True
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        errors.append(f"无法读取质量报告：{exc}")
    stages = manifest.get("stages")
    analyze_stage = stages.get("analyze") if isinstance(stages, dict) else None
    if not isinstance(analyze_stage, dict) or not isinstance(
        analyze_stage.get("quality_gate_passed"), bool
    ):
        errors.append("分析阶段缺少质量门禁状态")
    elif quality_state_valid and analyze_stage["quality_gate_passed"] != quality_gate_passed:
        errors.append("分析阶段与质量报告的门禁状态不一致")
    elif quality_state_valid:
        verified_checks.append("quality_gate_consistency")
    if require_quality_pass and not quality_gate_passed:
        errors.append("质量门禁未通过")
    return {
        "passed": not errors,
        "manifest": str(target),
        "schema_version": schema_version,
        "status": status,
        "quality_gate_passed": quality_gate_passed,
        "verified_artifacts": sorted(verified_artifacts),
        "verified_checks": sorted(verified_checks),
        "warnings": warnings,
        "errors": errors,
    }


def _pipeline_parameters(
    *,
    profile_url: str,
    top_n: int,
    download: bool,
    transcribe: bool,
    keep_video: bool,
    max_concurrency: int,
    sample_limit: int,
    min_transcript_chars: int,
    sample_strategy: str,
    redact_export: bool,
    llm_provider: str,
    llm_model: str,
) -> Dict[str, Any]:
    return {
        "profile_url": profile_url,
        "top_n": int(top_n or 0),
        "download": bool(download),
        "transcribe": bool(transcribe),
        "keep_video": bool(keep_video),
        "max_concurrency": int(max_concurrency or 0),
        "sample_limit": int(sample_limit or 0),
        "min_transcript_chars": int(min_transcript_chars or 0),
        "sample_strategy": sample_strategy,
        "redact_export": bool(redact_export),
        "llm_provider": llm_provider,
        "llm_model": llm_model,
    }


def _resume_manifest_matches(
    path: str | Path,
    parameters: Dict[str, Any],
    stage: str = "collect",
) -> bool:
    manifest_path = Path(path)
    if not manifest_path.exists():
        return False
    try:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    if int(previous.get("artifact_schema_version") or 0) != RUN_MANIFEST_SCHEMA_VERSION:
        return False
    expected_stage_hash = _stage_parameter_hash(parameters, stage)
    if (previous.get("stage_parameter_hashes") or {}).get(stage) != expected_stage_hash:
        return False
    root = manifest_path.parent
    artifact_hashes = previous.get("artifact_hashes") or {}
    return any(
        expected
        and expected == _file_hash(root / filename)
        for name, filename in (
            ("profile_videos", "profile_videos.json"),
            ("transcripts", "transcripts.json"),
        )
        if (expected := artifact_hashes.get(name))
    )


def _manifest_artifact_matches(manifest_path: str | Path, name: str, filename: str) -> bool:
    target = Path(manifest_path)
    if not target.exists():
        return False
    try:
        manifest = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    expected = (manifest.get("artifact_hashes") or {}).get(name)
    return bool(expected) and expected == _file_hash(target.parent / filename)


def _manifest_item(item: VideoItem) -> Dict[str, Any]:
    metadata = item.metadata or {}
    return {
        "url": item.url,
        "title": item.title,
        "has_transcript": bool((item.transcript or "").strip()),
        "download_status": metadata.get("download_status", "unknown"),
        "transcribe_status": metadata.get("transcribe_status", "unknown"),
        "audio_path": metadata.get("audio_path", ""),
        "error": metadata.get("transcribe_error") or metadata.get("download_error") or metadata.get("error") or "",
    }


def _item_key(item: VideoItem) -> str:
    return (item.url or item.title or "").strip()


def _merge_resume_items(base_items: List[VideoItem], transcript_items: List[VideoItem]) -> List[VideoItem]:
    if not base_items:
        return transcript_items
    transcript_by_key = {_item_key(item): item for item in transcript_items if _item_key(item)}
    merged: List[VideoItem] = []
    for base in base_items:
        existing = transcript_by_key.get(_item_key(base))
        if not existing:
            merged.append(base)
            continue
        metadata = {**(base.metadata or {}), **(existing.metadata or {})}
        existing.metadata = metadata
        if not existing.title:
            existing.title = base.title
        if not existing.url:
            existing.url = base.url
        merged.append(existing)
    return merged


def _needs_transcribe_retry(item: VideoItem) -> bool:
    metadata = item.metadata or {}
    if (item.transcript or "").strip() and metadata.get("transcribe_status") == "success":
        return False
    audio_path = Path(str(metadata.get("audio_path") or ""))
    return bool(str(metadata.get("audio_path") or "").strip()) and audio_path.exists()


def _needs_download_retry(item: VideoItem, keep_video: bool) -> bool:
    metadata = item.metadata or {}
    if metadata.get("download_status") != "success":
        return True
    if (item.transcript or "").strip() and metadata.get("transcribe_status") == "success":
        video_path = Path(str(metadata.get("video_path") or ""))
        return bool(keep_video and not video_path.exists())
    audio_path = Path(str(metadata.get("audio_path") or ""))
    video_path = Path(str(metadata.get("video_path") or ""))
    return not audio_path.exists() or bool(keep_video and not video_path.exists())


def _replace_items(items: List[VideoItem], replacements: Iterable[VideoItem]) -> List[VideoItem]:
    by_key = {_item_key(item): item for item in replacements if _item_key(item)}
    return [by_key.get(_item_key(item), item) for item in items]


async def _default_full_collector(
    profile_url: str,
    top_n: int,
    storage_state_path: str | Path,
    output_dir: str | Path,
    keep_video: bool,
    max_concurrency: int,
    sample_strategy: str,
    progress_callback: Optional[Callable[[List[VideoItem], int, int], None]] = None,
) -> Dict[str, object]:
    return await collect_and_download_profile(
        profile_url=profile_url,
        output_dir=output_dir,
        top_n=top_n,
        storage_state_path=storage_state_path,
        keep_video=keep_video,
        max_concurrency=max_concurrency,
        sample_strategy=sample_strategy,
        progress_callback=progress_callback,
    )


async def run_profile_pipeline(
    profile_url: str,
    nickname: str,
    top_n: int,
    storage_state_path: str | Path,
    output_dir: str | Path,
    llm_client: Optional[LLMClient],
    headless: bool = True,
    download: bool = True,
    transcribe: bool = True,
    keep_video: bool = True,
    max_concurrency: int = 3,
    resume: bool = False,
    sample_limit: int = 0,
    min_transcript_chars: int = 0,
    sample_strategy: str = "balanced",
    redact_export: bool = False,
    collector: Optional[Collector] = None,
    downloader: Optional[Downloader] = None,
    transcriber: Optional[Transcriber] = None,
) -> Dict[str, str]:
    """Run the full benchmark profile workflow and write all artifacts."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    profile_videos_path = str(root / "profile_videos.json")
    transcripts_path = str(root / "transcripts.json")
    stages: Dict[str, Dict[str, Any]] = {}
    parameters = _pipeline_parameters(
        profile_url=profile_url,
        top_n=top_n,
        download=download,
        transcribe=transcribe,
        keep_video=keep_video,
        max_concurrency=max_concurrency,
        sample_limit=sample_limit,
        min_transcript_chars=min_transcript_chars,
        sample_strategy=sample_strategy,
        redact_export=redact_export,
        llm_provider=llm_client.config.normalized_provider if llm_client else "",
        llm_model=llm_client.config.model if llm_client else "",
    )
    manifest_target = root / "run_manifest.json"
    resume_allowed = resume and _resume_manifest_matches(manifest_target, parameters, "collect")
    transcript_resume_allowed = resume and _resume_manifest_matches(
        manifest_target,
        parameters,
        "transcribe",
    )

    def checkpoint(current_items: Iterable[VideoItem], status: str = "running") -> str:
        return write_run_manifest(
            root=root,
            profile_url=profile_url,
            nickname=nickname,
            top_n=top_n,
            stages=stages,
            items=current_items,
            parameters=parameters,
            status=status,
        )

    def transcribe_with_checkpoints(current_items: List[VideoItem], retry_items: Optional[List[VideoItem]] = None) -> List[VideoItem]:
        targets = retry_items if retry_items is not None else current_items
        if not targets:
            return current_items
        if transcriber is not None:
            processed = transcriber(targets)
            merged = _replace_items(current_items, processed) if retry_items is not None else list(processed)
            write_transcripts(merged, root / "transcripts.json")
            checkpoint(merged)
            return merged

        def on_progress(processed: List[VideoItem], total: int) -> None:
            merged = _replace_items(current_items, processed) if retry_items is not None else [*processed, *current_items[len(processed):]]
            write_transcripts(merged, root / "transcripts.json")
            stages["transcribe"] = {
                "status": "running",
                "items": len(current_items),
                "processed": len(processed),
                "pending": max(0, total - len(processed)),
            }
            checkpoint(merged)

        processed = transcribe_video_items(targets, progress_callback=on_progress)
        return _replace_items(current_items, processed) if retry_items is not None else list(processed)

    async def download_with_checkpoints(
        current_items: List[VideoItem],
        retry_items: Optional[List[VideoItem]] = None,
    ) -> List[VideoItem]:
        targets = retry_items if retry_items is not None else current_items
        if not targets:
            return current_items
        if downloader is not None:
            processed = list(downloader(targets, root, storage_state_path, keep_video=keep_video))
            merged = _replace_items(current_items, processed) if retry_items is not None else processed
            save_video_items(merged, root / "profile_videos.json")
            checkpoint(merged)
            return merged

        def on_progress(snapshot: List[VideoItem], processed_count: int, total: int) -> None:
            merged = _replace_items(current_items, snapshot) if retry_items is not None else snapshot
            save_video_items(merged, root / "profile_videos.json")
            stages["download"] = {
                "status": "running",
                "items": len(current_items),
                "processed": processed_count,
                "pending": max(0, total - processed_count),
            }
            checkpoint(merged)

        processed = await download_video_items(
            targets,
            output_dir=root,
            storage_state_path=storage_state_path,
            keep_video=keep_video,
            max_concurrency=max_concurrency,
            progress_callback=on_progress,
        )
        merged = _replace_items(current_items, processed) if retry_items is not None else list(processed)
        save_video_items(merged, root / "profile_videos.json")
        return merged

    if (
        transcript_resume_allowed
        and Path(transcripts_path).exists()
        and _manifest_artifact_matches(manifest_target, "transcripts", "transcripts.json")
    ):
        transcript_items = load_video_items(transcripts_path)
        base_items = (
            load_video_items(profile_videos_path)
            if _manifest_artifact_matches(manifest_target, "profile_videos", "profile_videos.json")
            else []
        )
        items = _merge_resume_items(base_items, transcript_items)
        if not _manifest_artifact_matches(manifest_target, "profile_videos", "profile_videos.json"):
            profile_videos_path = save_video_items(items, root / "profile_videos.json")
        download_retry_items = [
            item for item in items if download and _needs_download_retry(item, keep_video)
        ]
        if download_retry_items:
            items = await download_with_checkpoints(items, download_retry_items)
        retry_items = [item for item in items if transcribe and _needs_transcribe_retry(item)]
        reused = len(items) - len(retry_items)
        if retry_items:
            items = transcribe_with_checkpoints(items, retry_items)
            transcripts_path = write_transcripts(items, root / "transcripts.json")
        stages["collect"] = {"status": "reused", "items": len(items)}
        stages["download"] = {
            "status": "resumed" if download_retry_items else "reused",
            "items": len(items),
            "retried": len(download_retry_items),
            "success": len([item for item in items if item.metadata.get("download_status") == "success"]),
        }
        stages["transcribe"] = {
            "status": "resumed",
            "items": len(items),
            "reused": reused,
            "retried": len(retry_items),
            "success": len([item for item in items if item.metadata.get("transcribe_status") == "success"]),
        }
    elif (
        resume_allowed
        and Path(profile_videos_path).exists()
        and _manifest_artifact_matches(manifest_target, "profile_videos", "profile_videos.json")
    ):
        items = load_video_items(profile_videos_path)
        stages["collect"] = {"status": "reused", "items": len(items)}
        download_retry_items = [
            item for item in items if download and _needs_download_retry(item, keep_video)
        ]
        if download_retry_items:
            items = await download_with_checkpoints(items, download_retry_items)
        stages["download"] = {
            "status": "resumed" if download_retry_items else "reused" if download else "skipped",
            "items": len(items),
            "retried": len(download_retry_items),
            "success": len([item for item in items if item.metadata.get("download_status") == "success"]),
        }
        if transcribe:
            retry_items = [item for item in items if _needs_transcribe_retry(item)]
            items = transcribe_with_checkpoints(items, retry_items)
        else:
            retry_items = []
        stages["transcribe"] = {
            "status": "completed" if transcribe else "skipped",
            "items": len(items),
            "success": len([item for item in items if item.metadata.get("transcribe_status") == "success"]),
            "reused": len(items) - len(retry_items),
            "retried": len(retry_items),
        }
        transcripts_path = write_transcripts(items, root / "transcripts.json")
    elif download and collector is None and downloader is None:
        def on_default_download_progress(
            snapshot: List[VideoItem],
            processed_count: int,
            total: int,
        ) -> None:
            save_video_items(snapshot, root / "profile_videos.json")
            stages["collect"] = {"status": "completed", "items": len(snapshot)}
            stages["download"] = {
                "status": "running",
                "items": len(snapshot),
                "processed": processed_count,
                "pending": max(0, total - processed_count),
            }
            checkpoint(snapshot)

        full_result = await _default_full_collector(
            profile_url,
            top_n,
            storage_state_path,
            root,
            keep_video,
            max_concurrency,
            sample_strategy,
            progress_callback=on_default_download_progress,
        )
        if full_result.get("error"):
            raise RuntimeError(str(full_result["error"]))
        items = list(full_result.get("items") or [])
        blogger = full_result.get("blogger") or {}
        if isinstance(blogger, dict) and blogger.get("nickname") and nickname == "对标账号":
            nickname = str(blogger["nickname"])
        profile_videos_path = save_video_items(items, root / "profile_videos.json")
        stages["collect"] = {"status": "completed", "items": len(items)}
        stages["download"] = {
            "status": "completed",
            "items": len(items),
            "success": len([item for item in items if item.metadata.get("download_status") == "success"]),
        }
        if transcribe:
            checkpoint(items)
            items = transcribe_with_checkpoints(items)
        stages["transcribe"] = {
            "status": "completed" if transcribe else "skipped",
            "items": len(items),
            "success": len([item for item in items if item.metadata.get("transcribe_status") == "success"]),
            "reused": 0,
            "retried": len(items) if transcribe else 0,
        }
        transcripts_path = write_transcripts(items, root / "transcripts.json")
    else:
        active_collector = collector or collect_profile_topn
        items = await active_collector(profile_url, top_n, storage_state_path, headless)
        stages["collect"] = {"status": "completed", "items": len(items)}
        profile_videos_path = save_video_items(items, root / "profile_videos.json")
        checkpoint(items)
        if download:
            items = await download_with_checkpoints(items)
        stages["download"] = {
            "status": "completed" if download else "skipped",
            "items": len(items),
            "success": len([item for item in items if item.metadata.get("download_status") == "success"]),
        }

        profile_videos_path = save_video_items(items, root / "profile_videos.json")
        if transcribe:
            checkpoint(items)
            items = transcribe_with_checkpoints(items)
        stages["transcribe"] = {
            "status": "completed" if transcribe else "skipped",
            "items": len(items),
            "success": len([item for item in items if item.metadata.get("transcribe_status") == "success"]),
            "reused": 0,
            "retried": len(items) if transcribe else 0,
        }
        transcripts_path = write_transcripts(items, root / "transcripts.json")

    profile = analyze_video_items(
        items,
        nickname=nickname,
        source_url=profile_url,
        llm_client=llm_client,
        sample_limit=sample_limit,
        min_transcript_chars=min_transcript_chars,
        cache_dir=root / ".analysis_cache",
    )
    quality_result = evaluate_style_profile(profile.to_dict())
    stages["analyze"] = {
        "status": "completed",
        "analysis_mode": profile.analysis_mode,
        "transcript_coverage": profile.transcript_coverage,
        "warnings": len(profile.quality_warnings),
        "timestamped_samples": len(
            [item for item in profile.evidence_index if item.get("timestamp_segment_count")]
        ),
        "media_feature_samples": len(
            [
                item
                for item in profile.evidence_index
                if (item.get("media_features") or {}).get("successful_components")
                or (item.get("media_features") or {}).get("status") == "success"
            ]
        ),
        "llm_metrics": profile.analysis_metadata.get("llm_metrics") or {},
        "cache": profile.analysis_metadata.get("analysis_cache") or {},
        "quality_gate_passed": quality_result["passed"],
        "failed_quality_checks": quality_result["failed_checks"],
    }
    outputs = write_outputs(profile, root, redact_export=redact_export)
    manifest_path = checkpoint(items, status="completed")
    return {
        "profile_videos": profile_videos_path,
        "transcripts": transcripts_path,
        "manifest": manifest_path,
        "json": outputs["style_profile"],
        "report": outputs["style_report"],
        "prompt": outputs["style_prompt"],
        "quality": outputs["style_quality"],
        **outputs,
    }
