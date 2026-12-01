# coding: utf-8
"""文件转录的语音活动检测。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SpeechRegion:
    """原始任务音频中的半开语音区间，单位为采样点。"""

    start: int
    end: int


class FileVad:
    """使用 Sherpa-ONNX Silero VAD 检测文件音频中的语音区间。"""

    def __init__(
        self,
        model_path: Path,
        provider: str,
        threshold: float,
        min_silence_duration: float,
        min_speech_duration: float,
        max_speech_duration: float,
        padding: float,
        merge_gap: float,
        sample_rate: int = 16000,
    ):
        import sherpa_onnx

        self.sample_rate = sample_rate
        self.provider = provider
        self.padding_samples = round(padding * sample_rate)
        self.merge_gap_samples = round(merge_gap * sample_rate)

        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(model_path)
        config.silero_vad.threshold = threshold
        config.silero_vad.min_silence_duration = min_silence_duration
        config.silero_vad.min_speech_duration = min_speech_duration
        config.silero_vad.max_speech_duration = max_speech_duration
        config.sample_rate = sample_rate
        config.provider = provider

        self.window_size = config.silero_vad.window_size
        self.detector = sherpa_onnx.VoiceActivityDetector(
            config,
            buffer_size_in_seconds=max(120, max_speech_duration * 2),
        )

    def detect(self, samples: np.ndarray) -> list[SpeechRegion]:
        """检测、扩展并合并语音区间，输出仍引用原始音频时间轴。"""
        self.detector.reset()
        regions: list[SpeechRegion] = []
        sample_count = len(samples)

        for start in range(0, sample_count, self.window_size):
            frame = samples[start:start + self.window_size]
            if len(frame) < self.window_size:
                padded_frame = np.zeros(self.window_size, dtype=np.float32)
                padded_frame[:len(frame)] = frame
                frame = padded_frame
            self.detector.accept_waveform(frame)
            self._collect_regions(regions, sample_count)

        self.detector.flush()
        self._collect_regions(regions, sample_count)

        if not regions:
            return []

        padded = [
            SpeechRegion(
                start=max(0, region.start - self.padding_samples),
                end=min(sample_count, region.end + self.padding_samples),
            )
            for region in regions
        ]
        return self._merge_regions(padded)

    def _collect_regions(self, regions: list[SpeechRegion], sample_count: int) -> None:
        while not self.detector.empty():
            segment = self.detector.front
            start = max(0, int(segment.start))
            end = min(sample_count, start + len(segment.samples))
            if end > start:
                regions.append(SpeechRegion(start, end))
            self.detector.pop()

    def _merge_regions(self, regions: list[SpeechRegion]) -> list[SpeechRegion]:
        merged: list[SpeechRegion] = []
        for region in regions:
            if merged and region.start - merged[-1].end <= self.merge_gap_samples:
                previous = merged[-1]
                merged[-1] = SpeechRegion(previous.start, max(previous.end, region.end))
            else:
                merged.append(region)
        return merged

