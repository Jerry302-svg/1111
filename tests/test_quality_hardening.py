import asyncio
import json

from douyin_style_profiler.analyzer import (
    build_evidence_samples,
    parse_sample_observation,
)
from douyin_style_profiler.media import select_profile_videos, transcribe_video_items
from douyin_style_profiler.pipeline import run_profile_pipeline
from douyin_style_profiler.reports import render_markdown_report
from douyin_style_profiler.schemas import VideoItem


def test_metadata_samples_are_labeled_and_do_not_claim_transcript_coverage():
    evidence, mode, coverage = build_evidence_samples(
        [VideoItem(url="https://example.com/1", title="标题里的数字钩子", transcript="")]
    )

    assert mode == "metadata_only"
    assert coverage == 0.0
    assert evidence[0]["source_type"] == "title_description"
    assert evidence[0]["sample_id"] == "S1"


def test_long_transcript_excerpt_preserves_opening_and_ending():
    text = "开头钩子" + ("中间内容" * 600) + "结尾互动引导"

    evidence, mode, coverage = build_evidence_samples(
        [VideoItem(url="https://example.com/1", title="样本", transcript=text)]
    )

    assert mode == "full_transcript"
    assert coverage == 1.0
    assert evidence[0]["excerpt"].startswith("开头钩子")
    assert evidence[0]["excerpt"].endswith("结尾互动引导")


def test_sample_observation_discards_quotes_not_found_in_source():
    raw = json.dumps(
        {
            "sample_id": "S1",
            "observations": [
                {"dimension": "hook", "claim": "先给结果", "evidence": "先告诉你结果"},
                {"dimension": "cta", "claim": "引导私信", "evidence": "私信我"},
            ],
        },
        ensure_ascii=False,
    )

    parsed = parse_sample_observation(raw, sample_id="S1", source_text="先告诉你结果，再解释原因。")

    assert parsed["observations"] == [
        {"dimension": "hook", "claim": "先给结果", "evidence": "先告诉你结果"}
    ]


def test_transcription_reports_incremental_progress(tmp_path):
    paths = []
    items = []
    for index in range(2):
        audio = tmp_path / f"{index}.mp3"
        audio.write_bytes(b"audio")
        paths.append(audio)
        items.append(VideoItem(url=f"https://example.com/{index}", metadata={"audio_path": str(audio)}))

    checkpoints = []
    result = transcribe_video_items(
        items,
        transcribe_fn=lambda path: f"已完成 {path.name}",
        progress_callback=lambda processed, total: checkpoints.append(
            ([item.transcript for item in processed], total)
        ),
    )

    assert [item.transcript for item in result] == ["已完成 0.mp3", "已完成 1.mp3"]
    assert checkpoints == [(["已完成 0.mp3"], 2), (["已完成 0.mp3", "已完成 1.mp3"], 2)]


def test_resume_does_not_reuse_artifacts_from_another_profile(tmp_path):
    (tmp_path / "profile_videos.json").write_text(
        json.dumps([{"url": "https://example.com/old", "title": "旧账号", "transcript": "", "metadata": {}}]),
        encoding="utf-8",
    )
    (tmp_path / "transcripts.json").write_text(
        json.dumps([{"url": "https://example.com/old", "title": "旧账号", "transcript": "旧转写内容", "metadata": {"transcribe_status": "success"}}]),
        encoding="utf-8",
    )
    (tmp_path / "run_manifest.json").write_text(
        json.dumps({"profile_url": "https://example.com/profile-a", "top_n": 1, "parameters": {"profile_url": "https://example.com/profile-a", "top_n": 1}}),
        encoding="utf-8",
    )
    calls = []

    async def collector(profile_url, top_n, storage_state_path, headless):
        calls.append(profile_url)
        return [VideoItem(url="https://example.com/new", title="新账号标题")]

    asyncio.run(
        run_profile_pipeline(
            profile_url="https://example.com/profile-b",
            nickname="新账号",
            top_n=1,
            storage_state_path=tmp_path / "state.json",
            output_dir=tmp_path,
            llm_client=None,
            download=False,
            transcribe=False,
            resume=True,
            collector=collector,
        )
    )

    assert calls == ["https://example.com/profile-b"]


def test_balanced_profile_selection_includes_popular_recent_and_typical_samples():
    items = [
        {"aweme_id": str(index), "create_time": index, "statistics": {"digg_count": likes}}
        for index, likes in enumerate([10000, 9000, 200, 180, 160, 140, 120, 100], 1)
    ]

    selected = select_profile_videos(items, limit=5, strategy="balanced")
    selected_ids = {item["aweme_id"] for item in selected}

    assert "1" in selected_ids
    assert "8" in selected_ids
    assert any(item_id in selected_ids for item_id in {"4", "5", "6"})


def test_report_discloses_analysis_mode_and_quality_warning():
    from douyin_style_profiler.analyzer import analyze_video_items

    profile = analyze_video_items(
        [VideoItem(url="https://example.com/1", title="只有标题，没有转写")],
        nickname="降级测试",
    )
    markdown = render_markdown_report(profile)

    assert "证据质量" in markdown
    assert "metadata_only" in markdown
    assert "不能可靠判断真实口播" in markdown


def test_sparse_llm_profile_is_repaired_before_report_is_accepted():
    from douyin_style_profiler.analyzer import analyze_video_items
    from douyin_style_profiler.schemas import STYLE_MODULE_KEYS

    complete_payload = {
        "summary": "先给判断，再拆动作",
        "hook": {"pattern": "结果前置", "evidence_sample_ids": ["S1"]},
        "content_structure": {"pattern": "判断到动作", "evidence_sample_ids": ["S1"]},
        "expression_style": {"pattern": "短句", "evidence_sample_ids": ["S1"]},
        "cta": {"pattern": "收藏", "evidence_sample_ids": ["S1"]},
        "topic_selection": {"pattern": "具体问题", "evidence_sample_ids": ["S1"]},
        "overall_tone": {"pattern": "直接", "evidence_sample_ids": ["S1"]},
        "emotion_analysis": {"pattern": "先紧后松", "evidence_sample_ids": ["S1"]},
        "user_psychology": {"pattern": "降低不确定", "evidence_sample_ids": ["S1"]},
        "signature_mark": {"pattern": "先别急", "evidence_sample_ids": ["S1"]},
        "generation_tips": ["先给判断", "补一个动作", "引用真实证据"],
    }

    class FakeClient:
        class Config:
            normalized_provider = "fake"
            model = "quality-model"

        config = Config()

        def __init__(self):
            self.calls = []

        def complete(self, messages, temperature=0.2, max_tokens=5000):
            self.calls.append(messages)
            system = messages[0]["content"]
            if "逐样本证据提取器" in system:
                return json.dumps(
                    {
                        "sample_id": "S1",
                        "observations": [
                            {"dimension": "hook", "claim": "先给判断", "evidence": "先告诉你结果"}
                        ],
                    },
                    ensure_ascii=False,
                )
            if "JSON 修复器" in system:
                return json.dumps(complete_payload, ensure_ascii=False)
            return json.dumps({"summary": "内容太少", "hook": {"pattern": "结果前置"}}, ensure_ascii=False)

    client = FakeClient()
    profile = analyze_video_items(
        [VideoItem(url="https://example.com/1", title="样本", transcript="先告诉你结果，再解释原因。")],
        llm_client=client,
    )

    assert len(client.calls) == 3
    assert profile.summary == "先给判断，再拆动作"
    assert all(profile.to_dict()[key] for key in STYLE_MODULE_KEYS)


def test_offline_quality_gate_accepts_honest_metadata_degradation():
    from douyin_style_profiler.analyzer import analyze_video_items
    from douyin_style_profiler.quality import evaluate_style_profile

    profile = analyze_video_items([VideoItem(url="https://example.com/1", title="只有标题")])
    result = evaluate_style_profile(profile.to_dict())

    assert result["passed"] is True
    assert result["metrics"]["unsupported_speech_claims"] == 0


def test_offline_quality_gate_rejects_llm_report_without_validated_observations():
    from douyin_style_profiler.analyzer import analyze_video_items
    from douyin_style_profiler.quality import evaluate_style_profile

    profile = analyze_video_items([VideoItem(url="https://example.com/1", title="只有标题")])
    data = profile.to_dict()
    data["analysis_metadata"]["generator"] = "llm"

    result = evaluate_style_profile(data)

    assert result["passed"] is False
    assert result["checks"]["llm_has_validated_observations"] is False
    assert result["metrics"]["validated_observation_count"] == 0
    assert "llm_has_validated_observations" in result["failed_checks"]
    assert any("逐字校验" in item for item in result["recommendations"])

    profile.analysis_metadata["generator"] = "llm"
    markdown = render_markdown_report(profile)
    assert "质量修复建议" in markdown


def test_offline_quality_gate_rechecks_observation_against_source_excerpt():
    from douyin_style_profiler.analyzer import analyze_video_items
    from douyin_style_profiler.quality import evaluate_style_profile

    profile = analyze_video_items(
        [VideoItem(url="https://example.com/1", transcript="先告诉你结果，再解释原因。")]
    )
    data = profile.to_dict()
    data["evidence_index"][0]["validated_observations"] = [
        {"dimension": "hook", "claim": "结果前置", "evidence": "原文里并不存在的句子"}
    ]

    result = evaluate_style_profile(data)

    assert result["passed"] is False
    assert result["checks"]["all_observations_grounded"] is False
    assert result["metrics"]["grounded_observation_rate"] == 0.0
