import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from douyin_style_profiler import pipeline
from douyin_style_profiler.schemas import VideoItem


def write_resume_manifest(
    root,
    items,
    *,
    profile_url="https://v.douyin.com/example/",
    top_n=0,
    download=False,
    transcribe=True,
    sample_limit=0,
    min_transcript_chars=0,
):
    parameters = pipeline._pipeline_parameters(
        profile_url=profile_url,
        top_n=top_n,
        download=download,
        transcribe=transcribe,
        keep_video=True,
        max_concurrency=3,
        sample_limit=sample_limit,
        min_transcript_chars=min_transcript_chars,
        sample_strategy="balanced",
        redact_export=False,
        llm_provider="",
        llm_model="",
    )
    pipeline.write_run_manifest(
        root=root,
        profile_url=profile_url,
        nickname="测试账号",
        top_n=top_n,
        stages={},
        items=items,
        parameters=parameters,
        status="running",
    )


class MediaPipelineTest(unittest.TestCase):
    def test_build_media_paths_sanitizes_title_and_partitions_outputs(self):
        from douyin_style_profiler.media import build_media_paths

        with tempfile.TemporaryDirectory() as tmp:
            paths = build_media_paths(
                output_dir=tmp,
                video=VideoItem(url="https://www.douyin.com/video/123456789", title='这/个:"标题"? 很长很长很长'),
                index=1,
            )

            self.assertTrue(str(paths.video_path).startswith(str(Path(tmp) / "videos")))
            self.assertTrue(str(paths.audio_path).startswith(str(Path(tmp) / "audio")))
            self.assertIn("123456789", paths.video_path.name)
            self.assertNotIn("/", paths.video_path.name)
            self.assertEqual(paths.video_path.suffix, ".mp4")
            self.assertEqual(paths.audio_path.suffix, ".mp3")

    def test_write_netscape_cookie_file_converts_playwright_storage_state(self):
        from douyin_style_profiler.cookies import write_netscape_cookie_file

        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "storage_state.json"
            cookie_path = Path(tmp) / "cookies.txt"
            state_path.write_text(
                json.dumps(
                    {
                        "cookies": [
                            {
                                "name": "sessionid",
                                "value": "abc",
                                "domain": ".douyin.com",
                                "path": "/",
                                "expires": 1999999999,
                                "httpOnly": True,
                                "secure": True,
                            },
                            {
                                "name": "ignore",
                                "value": "x",
                                "domain": ".example.com",
                                "path": "/",
                            },
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            written = write_netscape_cookie_file(state_path, cookie_path)
            content = Path(written).read_text(encoding="utf-8")

            self.assertIn("# Netscape HTTP Cookie File", content)
            self.assertIn(".douyin.com", content)
            self.assertIn("sessionid", content)
            self.assertNotIn("example.com", content)

    def test_cookie_loader_accepts_utf8_bom_from_windows_exports(self):
        from douyin_style_profiler.cookies import load_cookies_from_storage_state

        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "storage_state.json"
            state_path.write_text(
                json.dumps(
                    {"cookies": [{"name": "sessionid", "value": "abc", "domain": ".douyin.com"}]},
                    ensure_ascii=False,
                ),
                encoding="utf-8-sig",
            )

            cookies = load_cookies_from_storage_state(state_path)

            self.assertEqual(cookies["sessionid"], "abc")

    def test_transcribe_video_items_updates_transcript_and_keeps_metadata(self):
        from douyin_style_profiler.media import transcribe_video_items

        with tempfile.TemporaryDirectory() as tmp:
            audio_path = Path(tmp) / "sample.mp3"
            audio_path.write_bytes(b"fake-audio")
            items = [
                VideoItem(
                    url="https://www.douyin.com/video/1",
                    title="样本",
                    metadata={"audio_path": str(audio_path), "video_path": str(Path(tmp) / "sample.mp4")},
                )
            ]

            def fake_transcribe(path):
                self.assertEqual(path, audio_path)
                return "这是一段自动转写出来的口播内容。"

            result = transcribe_video_items(items, transcribe_fn=fake_transcribe)

            self.assertEqual(result[0].transcript, "这是一段自动转写出来的口播内容。")
            self.assertEqual(result[0].metadata["transcribe_status"], "success")
            self.assertEqual(result[0].metadata["audio_path"], str(audio_path))

    def test_download_video_items_checkpoints_each_completed_item(self):
        from douyin_style_profiler.media import download_video_items

        async def fake_download(aweme_id, output_dir, cookies, raw_aweme_data, title, index):
            return {
                "aweme_id": aweme_id,
                "video_path": str(Path(output_dir) / f"{aweme_id}.mp4"),
                "audio_path": str(Path(output_dir) / f"{aweme_id}.mp3"),
                "media_features": {"status": "success"},
                "error": None,
            }

        items = [
            VideoItem(url=f"https://www.douyin.com/video/{index}", metadata={"aweme_id": str(index)})
            for index in range(1, 3)
        ]
        checkpoints = []
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("douyin_style_profiler.media.load_cookies_from_storage_state", return_value={}),
            patch("douyin_style_profiler.media.download_single_video", new=fake_download),
        ):
            result = asyncio.run(
                download_video_items(
                    items,
                    output_dir=tmp,
                    progress_callback=lambda snapshot, processed, total: checkpoints.append(
                        (processed, total)
                    ),
                )
            )

        self.assertEqual(len(result), 2)
        self.assertEqual(len(checkpoints), 2)
        self.assertEqual(sorted(processed for processed, _ in checkpoints), [1, 2])
        self.assertTrue(all(total == 2 for _, total in checkpoints))

    def test_postprocess_transcript_removes_spaces_adds_model_punctuation_and_simplifies(self):
        from douyin_style_profiler.media import postprocess_transcript

        result = postprocess_transcript(
            "這 是 一 段 轉 寫",
            punctuator=lambda text: f"{text}。",
        )

        self.assertEqual(result, "这是一段转写。")

    def test_postprocess_transcript_keeps_simplified_text_when_punctuation_model_fails(self):
        from douyin_style_profiler.media import postprocess_transcript

        def broken_punctuator(text):
            raise RuntimeError("model missing")

        result = postprocess_transcript("這 是 一 段 轉 寫", punctuator=broken_punctuator)

        self.assertEqual(result, "这是一段转写")

    def test_run_profile_pipeline_collects_downloads_transcribes_and_writes_outputs(self):
        from douyin_style_profiler.pipeline import run_profile_pipeline

        async def fake_collector(profile_url, top_n, storage_state_path, headless):
            self.assertEqual(profile_url, "https://v.douyin.com/example/")
            self.assertEqual(top_n, 2)
            return [
                VideoItem(url="https://www.douyin.com/video/1", title="第一条"),
                VideoItem(url="https://www.douyin.com/video/2", title="第二条"),
            ]

        def fake_downloader(items, output_dir, storage_state_path, keep_video=True):
            for index, item in enumerate(items, 1):
                item.metadata["video_path"] = str(Path(output_dir) / "videos" / f"{index}.mp4")
                item.metadata["audio_path"] = str(Path(output_dir) / "audio" / f"{index}.mp3")
                item.metadata["download_status"] = "success"
            return items

        def fake_transcriber(items):
            for item in items:
                item.transcript = f"{item.title} 的完整转写。"
                item.metadata["transcribe_status"] = "success"
            return items

        with tempfile.TemporaryDirectory() as tmp:
            outputs = asyncio.run(
                run_profile_pipeline(
                    profile_url="https://v.douyin.com/example/",
                    nickname="测试账号",
                    top_n=2,
                    storage_state_path=Path(tmp) / "state.json",
                    output_dir=tmp,
                    llm_client=None,
                    headless=True,
                    collector=fake_collector,
                    downloader=fake_downloader,
                    transcriber=fake_transcriber,
                    redact_export=True,
                )
            )

            self.assertTrue(Path(outputs["profile_videos"]).exists())
            self.assertTrue(Path(outputs["transcripts"]).exists())
            self.assertTrue(Path(outputs["json"]).exists())
            self.assertTrue(Path(outputs["quality"]).exists())
            transcripts = json.loads(Path(outputs["transcripts"]).read_text(encoding="utf-8"))
            manifest = json.loads(Path(outputs["manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(len(transcripts), 2)
            self.assertEqual(transcripts[0]["transcript"], "第一条 的完整转写。")
            self.assertTrue(manifest["stages"]["analyze"]["quality_gate_passed"])
            self.assertEqual(manifest["stages"]["analyze"]["failed_quality_checks"], [])
            self.assertTrue(
                {
                    "style_profile",
                    "style_report",
                    "style_prompt",
                    "style_quality",
                    "share_profile",
                    "share_report",
                }
                <= set(manifest["artifact_hashes"])
            )
            verification = pipeline.verify_run_manifest(outputs["manifest"])
            self.assertTrue(verification["passed"])
            self.assertTrue(verification["quality_gate_passed"])
            self.assertTrue(
                {
                    "parameter_hash",
                    "stage_parameter_hashes",
                    "run_parameters",
                    "item_counts",
                    "quality_gate_consistency",
                }
                <= set(verification["verified_checks"])
            )

            manifest_path = Path(outputs["manifest"])
            original_manifest = manifest_path.read_text(encoding="utf-8")
            changed_manifest = json.loads(original_manifest)
            changed_manifest["parameters"]["top_n"] = 99
            manifest_path.write_text(json.dumps(changed_manifest), encoding="utf-8")
            verification = pipeline.verify_run_manifest(manifest_path)
            self.assertFalse(verification["passed"])
            self.assertIn("总参数指纹不匹配", verification["errors"])
            self.assertIn("顶层 top_n 与 parameters 不一致", verification["errors"])

            changed_manifest = json.loads(original_manifest)
            changed_manifest["items"].pop()
            changed_manifest["stages"]["analyze"]["quality_gate_passed"] = False
            manifest_path.write_text(json.dumps(changed_manifest), encoding="utf-8")
            verification = pipeline.verify_run_manifest(manifest_path)
            self.assertFalse(verification["passed"])
            self.assertTrue(any("产物条目数不匹配" in error for error in verification["errors"]))
            self.assertIn("分析阶段与质量报告的门禁状态不一致", verification["errors"])
            manifest_path.write_text(original_manifest, encoding="utf-8")

            quality_path = Path(outputs["quality"])
            original_quality = quality_path.read_text(encoding="utf-8")
            quality_path.write_text(json.dumps({"passed": "false"}), encoding="utf-8")
            changed_manifest = json.loads(original_manifest)
            changed_manifest["artifact_hashes"]["style_quality"] = pipeline._file_hash(
                quality_path
            )
            manifest_path.write_text(json.dumps(changed_manifest), encoding="utf-8")
            verification = pipeline.verify_run_manifest(manifest_path)
            self.assertFalse(verification["passed"])
            self.assertIn("质量报告缺少布尔 passed 状态", verification["errors"])
            quality_path.write_text(original_quality, encoding="utf-8")
            manifest_path.write_text(original_manifest, encoding="utf-8")

            Path(outputs["report"]).write_text("tampered", encoding="utf-8")
            verification = pipeline.verify_run_manifest(outputs["manifest"])
            self.assertFalse(verification["passed"])
            self.assertIn("产物哈希不匹配：style_report.md", verification["errors"])

    def test_run_profile_pipeline_resume_reuses_existing_transcripts_and_filters_samples(self):
        from douyin_style_profiler.pipeline import run_profile_pipeline

        async def forbidden_collector(*args, **kwargs):
            raise AssertionError("resume should not collect again when transcripts exist")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            transcripts_path = root / "transcripts.json"
            transcripts_path.write_text(
                json.dumps(
                    [
                        {
                            "url": "https://www.douyin.com/video/1",
                            "title": "短样本",
                            "transcript": "太短",
                            "metadata": {"transcribe_status": "success"},
                        },
                        {
                            "url": "https://www.douyin.com/video/2",
                            "title": "有效样本一",
                            "transcript": "这是第一条足够长的转写内容，用于分析账号表达节奏。",
                            "metadata": {"transcribe_status": "success"},
                        },
                        {
                            "url": "https://www.douyin.com/video/3",
                            "title": "有效样本二",
                            "transcript": "这是第二条足够长的转写内容，用于补充分析样本。",
                            "metadata": {"transcribe_status": "success"},
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            resume_items = pipeline.load_video_items(transcripts_path)
            write_resume_manifest(
                root,
                resume_items,
                top_n=3,
                download=False,
                transcribe=True,
                sample_limit=1,
                min_transcript_chars=10,
            )

            outputs = asyncio.run(
                run_profile_pipeline(
                    profile_url="https://v.douyin.com/example/",
                    nickname="测试账号",
                    top_n=3,
                    storage_state_path=root / "state.json",
                    output_dir=root,
                    llm_client=None,
                    download=False,
                    resume=True,
                    collector=forbidden_collector,
                    sample_limit=1,
                    min_transcript_chars=10,
                )
            )

            profile = json.loads(Path(outputs["json"]).read_text(encoding="utf-8"))

            self.assertEqual(profile["sample_count"], 1)
            self.assertEqual(profile["samples"][0]["title"], "有效样本一")
            self.assertEqual(profile["samples"][0]["transcript_chars"], len("这是第一条足够长的转写内容，用于分析账号表达节奏。"))

    def test_run_profile_pipeline_resume_transcribes_only_missing_items_and_writes_manifest(self):
        from douyin_style_profiler.pipeline import run_profile_pipeline

        async def forbidden_collector(*args, **kwargs):
            raise AssertionError("resume should reuse existing files")

        def fake_transcriber(items):
            items = list(items)
            self.assertEqual([item.title for item in items], ["失败样本"])
            for item in items:
                item.transcript = "失败样本重新转写成功，这是一段足够长的转写内容。"
                item.metadata["transcribe_status"] = "success"
                item.metadata.pop("transcribe_error", None)
            return items

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "profile_videos.json").write_text(
                json.dumps(
                    [
                        {
                            "url": "https://www.douyin.com/video/1",
                            "title": "成功样本",
                            "transcript": "",
                            "metadata": {"audio_path": str(root / "1.mp3")},
                        },
                        {
                            "url": "https://www.douyin.com/video/2",
                            "title": "失败样本",
                            "transcript": "",
                            "metadata": {"audio_path": str(root / "2.mp3")},
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (root / "1.mp3").write_bytes(b"audio")
            (root / "2.mp3").write_bytes(b"audio")
            (root / "transcripts.json").write_text(
                json.dumps(
                    [
                        {
                            "url": "https://www.douyin.com/video/1",
                            "title": "成功样本",
                            "transcript": "成功样本已有足够长的转写内容，可以直接复用。",
                            "metadata": {"transcribe_status": "success", "audio_path": str(root / "1.mp3")},
                        },
                        {
                            "url": "https://www.douyin.com/video/2",
                            "title": "失败样本",
                            "transcript": "",
                            "metadata": {
                                "transcribe_status": "failed",
                                "transcribe_error": "previous failure",
                                "audio_path": str(root / "2.mp3"),
                            },
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            resume_items = pipeline.load_video_items(root / "transcripts.json")
            write_resume_manifest(
                root,
                resume_items,
                top_n=2,
                download=False,
                transcribe=True,
                min_transcript_chars=10,
            )

            outputs = asyncio.run(
                run_profile_pipeline(
                    profile_url="https://v.douyin.com/example/",
                    nickname="测试账号",
                    top_n=2,
                    storage_state_path=root / "state.json",
                    output_dir=root,
                    llm_client=None,
                    download=False,
                    resume=True,
                    collector=forbidden_collector,
                    transcriber=fake_transcriber,
                    min_transcript_chars=10,
                )
            )

            transcripts = json.loads(Path(outputs["transcripts"]).read_text(encoding="utf-8"))
            manifest = json.loads(Path(outputs["manifest"]).read_text(encoding="utf-8"))

            self.assertEqual(transcripts[0]["transcript"], "成功样本已有足够长的转写内容，可以直接复用。")
            self.assertEqual(transcripts[1]["metadata"]["transcribe_status"], "success")
            self.assertEqual(manifest["stages"]["transcribe"]["reused"], 1)
            self.assertEqual(manifest["stages"]["transcribe"]["retried"], 1)
            self.assertEqual(manifest["items"][1]["transcribe_status"], "success")

    def test_resume_requires_versioned_manifest_hashes_and_uses_stage_fingerprints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile_path = root / "profile_videos.json"
            profile_path.write_text(
                json.dumps([{"url": "https://example.com/1", "title": "样本", "metadata": {}}]),
                encoding="utf-8",
            )
            parameters = pipeline._pipeline_parameters(
                profile_url="https://example.com/profile",
                top_n=1,
                download=False,
                transcribe=False,
                keep_video=True,
                max_concurrency=3,
                sample_limit=1,
                min_transcript_chars=10,
                sample_strategy="balanced",
                redact_export=False,
                llm_provider="",
                llm_model="",
            )

            self.assertFalse(
                pipeline._resume_manifest_matches(root / "run_manifest.json", parameters)
            )

            pipeline.write_run_manifest(
                root=root,
                profile_url="https://example.com/profile",
                nickname="测试账号",
                top_n=1,
                stages={},
                items=pipeline.load_video_items(profile_path),
                parameters=parameters,
                status="running",
            )
            changed_analysis = {**parameters, "sample_limit": 5}

            self.assertTrue(
                pipeline._resume_manifest_matches(root / "run_manifest.json", changed_analysis, "collect")
            )
            self.assertFalse(
                pipeline._resume_manifest_matches(root / "run_manifest.json", changed_analysis, "analyze")
            )

            profile_path.write_text("[]", encoding="utf-8")
            self.assertFalse(
                pipeline._resume_manifest_matches(root / "run_manifest.json", parameters, "collect")
            )


if __name__ == "__main__":
    unittest.main()
