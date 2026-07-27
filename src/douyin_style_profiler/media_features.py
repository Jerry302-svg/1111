from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List


def extract_media_features(video_path: str | Path, *, scene_threshold: float = 0.32) -> Dict[str, Any]:
    """Extract lightweight visual, pacing and audio evidence with ffmpeg tools."""
    source = Path(video_path)
    if not source.exists():
        return {"status": "failed", "error": f"视频文件不存在: {source}"}
    ffmpeg = _binary("ffmpeg")
    ffprobe = _binary("ffprobe", sibling_of=ffmpeg)
    try:
        probe = (
            _probe_media(source, ffprobe)
            if shutil.which(ffprobe) or Path(ffprobe).exists()
            else _probe_media_with_ffmpeg(source, ffmpeg)
        )
        duration = float((probe.get("format") or {}).get("duration") or 0.0)
        video_stream = next(
            (item for item in probe.get("streams") or [] if item.get("codec_type") == "video"),
            {},
        )
        scene_detection = _detect_scene_times(source, ffmpeg, scene_threshold)
        has_audio = any(item.get("codec_type") == "audio" for item in probe.get("streams") or [])
        silence_detection = (
            _detect_silence_ranges(source, ffmpeg, duration)
            if has_audio
            else {"status": "unavailable", "reason": "视频不包含音频流", "ranges": []}
        )
        ocr = _sample_ocr(source, ffmpeg)
        scene_times = list(scene_detection.get("timestamps") or [])
        silence_ranges = list(silence_detection.get("ranges") or [])
        shot_count = max(1, len(scene_times) + 1)
        silence_seconds = round(sum(max(0.0, end - start) for start, end in silence_ranges), 3)
        component_statuses = {
            "scene_detection": scene_detection.get("status"),
            "silence_detection": silence_detection.get("status"),
            "subtitle_ocr": ocr.get("status"),
        }
        failed_components = [
            name
            for name, status in component_statuses.items()
            if status in {"failed", "partial"}
        ]
        return {
            "status": "partial" if failed_components else "success",
            "duration_seconds": round(duration, 3),
            "width": int(video_stream.get("width") or 0),
            "height": int(video_stream.get("height") or 0),
            "fps": round(_fraction(video_stream.get("avg_frame_rate")), 3),
            "scene_change_count": len(scene_times),
            "scene_timestamps_seconds": scene_times[:80],
            "estimated_shot_count": shot_count,
            "average_shot_seconds": round(duration / shot_count, 3) if duration else 0.0,
            "silence_ranges_seconds": [[round(start, 3), round(end, 3)] for start, end in silence_ranges[:40]],
            "silence_ratio": round(silence_seconds / duration, 3) if duration else 0.0,
            "scene_detection": scene_detection,
            "silence_detection": silence_detection,
            "subtitle_ocr": ocr,
            "successful_components": [
                name for name, status in component_statuses.items() if status == "success"
            ],
            "failed_components": failed_components,
        }
    except Exception as exc:  # noqa: BLE001
        return {"status": "failed", "error": str(exc)}


def _binary(name: str, sibling_of: str = "") -> str:
    found = shutil.which(name)
    if found:
        return found
    if sibling_of:
        sibling = Path(sibling_of).with_name(name)
        if sibling.exists():
            return str(sibling)
    return name


def _probe_media(source: Path, ffprobe: str) -> Dict[str, Any]:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height,avg_frame_rate,sample_rate",
            "-of",
            "json",
            str(source),
        ],
        capture_output=True,
        text=True,
        timeout=45,
    )
    if result.returncode != 0:
        raise RuntimeError((result.stderr or "ffprobe 执行失败")[:300])
    return json.loads(result.stdout or "{}")


def _probe_media_with_ffmpeg(source: Path, ffmpeg: str) -> Dict[str, Any]:
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(source), "-f", "null", "-"],
        capture_output=True,
        text=True,
        timeout=45,
    )
    output = result.stderr or ""
    duration_match = re.search(r"Duration:\s*(\d+):(\d+):([0-9.]+)", output)
    duration = 0.0
    if duration_match:
        duration = (
            int(duration_match.group(1)) * 3600
            + int(duration_match.group(2)) * 60
            + float(duration_match.group(3))
        )
    video_match = re.search(
        r"Video:.*?(\d{2,5})x(\d{2,5}).*?(?:,\s*|\s)([0-9.]+)\s*fps",
        output,
        flags=re.IGNORECASE,
    )
    stream: Dict[str, Any] = {"codec_type": "video"}
    if video_match:
        stream.update(
            {
                "width": int(video_match.group(1)),
                "height": int(video_match.group(2)),
                "avg_frame_rate": video_match.group(3),
            }
        )
    if not duration and not video_match:
        raise RuntimeError("ffmpeg 未返回可解析的媒体元数据")
    return {"format": {"duration": duration}, "streams": [stream]}


def _detect_scene_times(source: Path, ffmpeg: str, threshold: float) -> Dict[str, Any]:
    value = max(0.05, min(float(threshold), 0.95))
    result = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-i",
            str(source),
            "-filter:v",
            f"select='gt(scene,{value})',showinfo",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        return {
            "status": "failed",
            "error": (result.stderr or "场景检测失败")[-300:],
            "timestamps": [],
        }
    return {
        "status": "success",
        "timestamps": [
            round(float(item), 3)
            for item in re.findall(r"pts_time:([0-9.]+)", result.stderr or "")
        ],
    }


def _detect_silence_ranges(source: Path, ffmpeg: str, duration: float) -> Dict[str, Any]:
    result = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-i",
            str(source),
            "-af",
            "silencedetect=noise=-35dB:d=0.45",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        return {
            "status": "failed",
            "error": (result.stderr or "静音检测失败")[-300:],
            "ranges": [],
        }
    starts = [float(item) for item in re.findall(r"silence_start: ([0-9.]+)", result.stderr or "")]
    ends = [float(item) for item in re.findall(r"silence_end: ([0-9.]+)", result.stderr or "")]
    if len(starts) > len(ends) and duration:
        ends.append(duration)
    return {
        "status": "success",
        "ranges": [(start, end) for start, end in zip(starts, ends) if end >= start],
    }


def _sample_ocr(source: Path, ffmpeg: str) -> Dict[str, Any]:
    tesseract = shutil.which("tesseract")
    if not tesseract:
        return {"status": "unavailable", "reason": "未安装 tesseract，已跳过字幕 OCR"}
    with tempfile.TemporaryDirectory(prefix="douyin-style-ocr-") as temp_dir:
        pattern = str(Path(temp_dir) / "frame_%02d.jpg")
        result = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(source),
                "-vf",
                "fps=1/5,scale=720:-1",
                "-frames:v",
                "12",
                pattern,
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if result.returncode != 0:
            return {"status": "failed", "error": (result.stderr or "抽帧失败")[:240]}
        texts: List[str] = []
        frames = sorted(Path(temp_dir).glob("frame_*.jpg"))
        if not frames:
            return {"status": "failed", "error": "FFmpeg 未生成可供 OCR 的抽样帧"}
        failed_frames = 0
        errors: List[str] = []
        for frame in frames:
            ocr = subprocess.run(
                [tesseract, str(frame), "stdout", "-l", "chi_sim+eng"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if ocr.returncode != 0:
                failed_frames += 1
                if ocr.stderr:
                    errors.append(" ".join(ocr.stderr.split())[:160])
                continue
            text = " ".join((ocr.stdout or "").split()).strip()
            if text:
                texts.append(text[:240])
        frame_count = len(frames)
        if failed_frames == frame_count:
            return {
                "status": "failed",
                "sampled_frames": frame_count,
                "error": errors[0] if errors else "Tesseract 未能处理任何抽样帧",
            }
        return {
            "status": "partial" if failed_frames else "success",
            "sampled_frames": frame_count,
            "failed_frames": failed_frames,
            "frames_with_text": len(texts),
            "text_frame_ratio": round(len(texts) / frame_count, 3) if frame_count else 0.0,
            "samples": texts[:8],
        }


def _fraction(value: Any) -> float:
    text = str(value or "0")
    if "/" not in text:
        try:
            return float(text)
        except ValueError:
            return 0.0
    numerator, denominator = text.split("/", 1)
    try:
        return float(numerator) / float(denominator) if float(denominator) else 0.0
    except ValueError:
        return 0.0
