import sys
import types
import unittest
import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np

vad_path = Path(__file__).parents[1] / "core" / "server" / "worker" / "vad.py"
vad_spec = importlib.util.spec_from_file_location("file_vad", vad_path)
file_vad = importlib.util.module_from_spec(vad_spec)
sys.modules[vad_spec.name] = file_vad
vad_spec.loader.exec_module(file_vad)
FileVad = file_vad.FileVad
SpeechRegion = file_vad.SpeechRegion


class FakeSegment:
    def __init__(self, start, samples):
        self.start = start
        self.samples = samples


class FakeDetector:
    def __init__(self, *args, **kwargs):
        self.segments = []

    def reset(self):
        self.segments.clear()

    def accept_waveform(self, samples):
        pass

    def flush(self):
        self.segments.append(FakeSegment(1024, np.ones(1000, dtype=np.float32)))

    def empty(self):
        return not self.segments

    @property
    def front(self):
        return self.segments[0]

    def pop(self):
        self.segments.pop(0)


class FakeVadConfig:
    def __init__(self):
        self.silero_vad = types.SimpleNamespace(window_size=512)


class FileVadTests(unittest.TestCase):
    def test_detect_adds_context_and_clamps_to_original_audio(self):
        fake_sherpa = types.SimpleNamespace(
            VadModelConfig=FakeVadConfig,
            VoiceActivityDetector=FakeDetector,
        )
        with patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}):
            vad = FileVad(
                model_path="silero_vad.onnx",
                provider="cpu",
                threshold=0.25,
                min_silence_duration=0.45,
                min_speech_duration=0.1,
                max_speech_duration=60,
                padding=0.1,
                merge_gap=0.6,
            )

        regions = vad.detect(np.ones(5000, dtype=np.float32))

        self.assertEqual(regions, [SpeechRegion(start=0, end=3624)])

    def test_merge_regions_keeps_long_pauses_separate(self):
        vad = FileVad.__new__(FileVad)
        vad.merge_gap_samples = 100

        regions = vad._merge_regions([
            SpeechRegion(0, 200),
            SpeechRegion(250, 400),
            SpeechRegion(600, 800),
        ])

        self.assertEqual(regions, [SpeechRegion(0, 400), SpeechRegion(600, 800)])


if __name__ == "__main__":
    unittest.main()
