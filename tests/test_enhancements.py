import json
from pathlib import Path

from douyin_style_profiler.analyzer import analyze_video_items, parse_sample_observation, sanitize_generation_tips
from douyin_style_profiler.media import _timestamp_segments, evaluate_transcript_quality
from douyin_style_profiler.privacy import sanitize_profile_payload
from douyin_style_profiler.reports import write_outputs
from douyin_style_profiler.schemas import STYLE_MODULE_KEYS, VideoItem
from douyin_style_profiler.templates import audit_generated_script


def test_timestamp_segments_make_observations_traceable():
    segments = _timestamp_segments(
        {
            "text": "先告诉你结果再解释原因",
            "sentence_info": [
                {"text": "先告诉你结果", "start": 1200, "end": 3500},
                {"text": "再解释原因", "start": 3500, "end": 5200},
            ],
        },
        "先告诉你结果，再解释原因。",
    )
    parsed = parse_sample_observation(
        '{"observations":[{"dimension":"hook","claim":"结果前置","evidence":"先告诉你结果"}]}',
        sample_id="S1",
        source_text="先告诉你结果，再解释原因。",
        segments=segments,
    )

    assert parsed["observations"][0]["start_ms"] == 1200
    assert parsed["observations"][0]["end_ms"] == 3500
    assert evaluate_transcript_quality("这是一段足够长的正常转写文本，用于检查质量。", segments)["status"] == "good"


def test_profile_contains_media_evolution_and_script_templates():
    videos = []
    for index in range(4):
        videos.append(
            VideoItem(
                url=f"https://example.com/{index}",
                title=f"样本{index}",
                transcript=("这是带时间戳的完整口播，用于观察账号表达风格。" * (index + 1)),
                like_count=(index + 1) * 100,
                metadata={
                    "create_time": 1000 + index,
                    "transcript_segments": [
                        {"text": "这是带时间戳的完整口播", "start_ms": 0, "end_ms": 2200}
                    ],
                    "transcript_quality": {"status": "good"},
                    "media_features": {
                        "status": "success",
                        "average_shot_seconds": 3.0 - index * 0.2,
                        "silence_ratio": 0.1,
                    },
                },
            )
        )

    profile = analyze_video_items(videos)

    assert profile.style_evolution["status"] == "available"
    assert len(profile.script_templates) == 3
    assert profile.evidence_index[0]["timestamp_segment_count"] == 1
    assert profile.evidence_index[0]["media_features"]["status"] == "success"


def test_share_payload_redacts_identity_links_and_contacts():
    payload = {
        "nickname": "真实昵称",
        "source_url": "https://example.com/user/1",
        "summary": "联系微信 wechat: abcdef12，手机 13800138000",
        "samples": [{"url": "https://example.com/video/1"}],
        "evidence_index": [{"url": "https://example.com/video/1"}],
    }

    safe = sanitize_profile_payload(payload)

    assert safe["nickname"].startswith("账号-")
    assert safe["source_url"] == "[来源链接已隐藏]"
    assert "13800138000" not in safe["summary"]
    assert "abcdef12" not in safe["summary"]


def test_script_audit_detects_source_copying():
    profile = analyze_video_items(
        [VideoItem(url="https://example.com/1", transcript="这是一段足够长的口播内容，用于生成风格档案。")]
    )
    copied = "如果你正在遇到这个问题，先别急。" * 12

    result = audit_generated_script(copied, profile, [copied])

    assert result["passed"] is False
    assert result["checks"]["avoids_source_copying"] is False


def test_generation_tips_remove_identity_imitation_instructions():
    tips = sanitize_generation_tips(
        [
            "自称固定为娄律师，称呼对方为大哥。",
            "数据必须具象，最好写受理率和回复率。",
            "CTA 引导后台发资料，让用户私信提供聊天记录和流水。",
            "口语词密度要高：懵了吧、傻姑娘。",
            "电话号码、金额、年份优先用汉字读法。",
            "每段只推进一个判断。",
        ],
        "楼楼律师",
    )

    assert all("自称固定" not in item for item in tips)
    assert all("娄律师" not in item for item in tips)
    assert all("后台发资料" not in item for item in tips)
    assert all("数据必须具象" not in item for item in tips)
    assert all("懵了吧" not in item for item in tips)
    assert all("电话号码、金额" not in item for item in tips)
    assert "每段只推进一个判断。" in tips


def test_style_generation_recovers_when_first_repair_is_still_sparse():
    complete = {"summary": "完整总结", "generation_tips": ["保持原创"]}
    for key in STYLE_MODULE_KEYS:
        if key != "generation_tips":
            complete[key] = {"pattern": key}

    class RecoveringClient:
        class Config:
            normalized_provider = "fake"
            model = "fake-model"

        config = Config()

        def __init__(self):
            self.report_calls = 0

        def complete(self, messages, temperature=0.2, max_tokens=5000):
            if "逐样本证据提取器" in messages[0]["content"]:
                return json.dumps(
                    {
                        "observations": [
                            {"dimension": "hook", "claim": "结果前置", "evidence": "先告诉你结果"}
                        ]
                    },
                    ensure_ascii=False,
                )
            self.report_calls += 1
            if self.report_calls < 3:
                return '{"summary":"仍然不完整"}'
            return json.dumps(complete, ensure_ascii=False)

    client = RecoveringClient()
    profile = analyze_video_items(
        [VideoItem(url="https://example.com/1", transcript="先告诉你结果，再解释原因。")],
        llm_client=client,
    )

    assert profile.summary == "完整总结"
    assert client.report_calls == 3


def test_llm_analysis_cache_reuses_observations_and_final_synthesis(tmp_path):
    complete = {"summary": "先给判断，再拆步骤", "generation_tips": ["保持原创"]}
    for key in STYLE_MODULE_KEYS:
        if key != "generation_tips":
            complete[key] = {"pattern": key, "evidence_sample_ids": ["S1"]}

    class CacheClient:
        class Config:
            normalized_provider = "fake"
            model = "cache-model"

        config = Config()

        def __init__(self):
            self.calls = 0

        def complete(self, messages, temperature=0.2, max_tokens=5000):
            self.calls += 1
            if "逐样本证据提取器" in messages[0]["content"]:
                return json.dumps(
                    {
                        "sample_id": "S1",
                        "observations": [
                            {"dimension": "hook", "claim": "结果前置", "evidence": "先告诉你结果"}
                        ],
                    },
                    ensure_ascii=False,
                )
            return json.dumps(complete, ensure_ascii=False)

    client = CacheClient()
    videos = [
        VideoItem(
            url="https://example.com/1",
            transcript="先告诉你结果，再解释原因。",
        )
    ]

    first = analyze_video_items(videos, llm_client=client, cache_dir=tmp_path / "analysis-cache")
    first_call_count = client.calls
    second = analyze_video_items(videos, llm_client=client, cache_dir=tmp_path / "analysis-cache")

    assert first_call_count == 2
    assert client.calls == first_call_count
    assert first.analysis_metadata["analysis_cache"]["observation_misses"] == 1
    assert second.analysis_metadata["analysis_cache"]["observation_hits"] == 1
    assert second.analysis_metadata["analysis_cache"]["synthesis_hits"] == 1


def test_observation_extraction_retries_once_when_first_quote_is_not_grounded(tmp_path):
    complete = {"summary": "先给判断，再拆步骤", "generation_tips": ["保持原创"]}
    for key in STYLE_MODULE_KEYS:
        if key != "generation_tips":
            complete[key] = {"pattern": key, "evidence_sample_ids": ["S1"]}

    class RetryClient:
        class Config:
            normalized_provider = "fake"
            model = "retry-model"

        config = Config()

        def __init__(self):
            self.observation_calls = 0

        def complete(self, messages, temperature=0.2, max_tokens=5000):
            if "逐样本证据提取器" in messages[0]["content"]:
                self.observation_calls += 1
                evidence = "输入里没有的句子" if self.observation_calls == 1 else "先告诉你结果"
                return json.dumps(
                    {
                        "sample_id": "S1",
                        "observations": [
                            {"dimension": "hook", "claim": "结果前置", "evidence": evidence}
                        ],
                    },
                    ensure_ascii=False,
                )
            return json.dumps(complete, ensure_ascii=False)

    client = RetryClient()
    profile = analyze_video_items(
        [VideoItem(url="https://example.com/1", transcript="先告诉你结果，再解释原因。")],
        llm_client=client,
        cache_dir=tmp_path / "analysis-cache",
    )

    assert client.observation_calls == 2
    assert profile.analysis_metadata["observation_count"] == 1
    assert profile.analysis_metadata["analysis_cache"]["observation_retries"] == 1


def test_write_outputs_includes_machine_readable_quality_report(tmp_path):
    profile = analyze_video_items(
        [VideoItem(url="https://example.com/1", transcript="先告诉你结果，再解释原因。")]
    )

    outputs = write_outputs(profile, tmp_path, redact_export=True)
    quality = json.loads(Path(outputs["style_quality"]).read_text(encoding="utf-8"))

    assert quality["passed"] is True
    assert quality["metrics"]["evidence_sample_count"] == 1
    assert "自动质量门禁：通过" in Path(outputs["style_report"]).read_text(encoding="utf-8")
    assert Path(outputs["share_profile"]).is_file()
    assert Path(outputs["share_report"]).is_file()
    assert not list(tmp_path.glob("*.tmp"))


def test_media_feature_components_do_not_turn_failures_into_zero_values(tmp_path, monkeypatch):
    from douyin_style_profiler import media_features

    source = Path(tmp_path) / "sample.mp4"
    source.write_bytes(b"video")
    monkeypatch.setattr(media_features, "_binary", lambda *args, **kwargs: "ffmpeg")
    probe_result = {
        "format": {"duration": 10},
        "streams": [
            {"codec_type": "video", "width": 720, "height": 1280, "avg_frame_rate": "30/1"},
            {"codec_type": "audio"},
        ],
    }
    monkeypatch.setattr(media_features, "_probe_media", lambda *args, **kwargs: probe_result)
    monkeypatch.setattr(media_features, "_probe_media_with_ffmpeg", lambda *args, **kwargs: probe_result)
    monkeypatch.setattr(
        media_features,
        "_detect_scene_times",
        lambda *args, **kwargs: {"status": "failed", "error": "filter error", "timestamps": []},
    )
    monkeypatch.setattr(
        media_features,
        "_detect_silence_ranges",
        lambda *args, **kwargs: {"status": "success", "ranges": []},
    )
    monkeypatch.setattr(
        media_features,
        "_sample_ocr",
        lambda *args, **kwargs: {"status": "unavailable", "reason": "not installed"},
    )

    result = media_features.extract_media_features(source)

    assert result["status"] == "partial"
    assert result["scene_detection"]["status"] == "failed"
    assert "scene_detection" in result["failed_components"]
    assert result["silence_detection"]["status"] == "success"
