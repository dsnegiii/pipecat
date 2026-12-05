#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Azure synthesis rates and playback without the optional Speech SDK."""

import asyncio
import enum
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pipecat.audio.utils import create_stream_resampler
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import TTSAudioRawFrame, TTSSpeakFrame
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.tests.utils import run_test
from pipecat.utils.asyncio.task_manager import TaskManager


@pytest.fixture
def azure_tts(monkeypatch):
    """Load an isolated service module with a scoped Speech SDK stub."""
    sdk = types.ModuleType("azure.cognitiveservices.speech")
    formats = {
        "Raw8Khz16BitMonoPcm": 8000,
        "Raw16Khz16BitMonoPcm": 16000,
        "Raw22050Hz16BitMonoPcm": 22050,
        "Raw24Khz16BitMonoPcm": 24000,
        "Raw44100Hz16BitMonoPcm": 44100,
        "Raw48Khz16BitMonoPcm": 48000,
    }
    sdk.SpeechSynthesisOutputFormat = enum.Enum("SpeechSynthesisOutputFormat", formats)
    sdk.ResultReason = types.SimpleNamespace(SynthesizingAudioCompleted=1, Canceled=2)
    sdk.CancellationReason = types.SimpleNamespace(Error=1, CancelledByUser=2)
    sdk.ServicePropertyChannel = types.SimpleNamespace(UriQueryParameter=1)
    sdk.SpeechConfig = MagicMock
    sdk.SpeechSynthesizer = MagicMock
    for name in ("azure", "azure.cognitiveservices"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, sdk.__name__, sdk)
    name = "_azure_tts_sample_rate_test"
    path = Path(__file__).resolve().parents[1] / "src/pipecat/services/azure/tts.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _wire_synthesis(service, module):
    """Return one second of PCM at the format selected during setup."""

    def audio():
        output_format = service._speech_config.set_speech_synthesis_output_format.call_args.args[0]
        return b"\x01\x00" * output_format.value

    def speak(ssml):
        return types.SimpleNamespace(
            reason=module.ResultReason.SynthesizingAudioCompleted,
            audio_data=b"\x00" * 44 + audio(),
        )

    def stream(ssml):
        service._audio_queue.put_nowait(audio())
        service._audio_queue.put_nowait(None)
        service._current_sentence_duration = 1.0
        service._current_sentence_max_word_offset = 0.75

    # Each instance needs its own synthesizer and configuration mock.
    module.SpeechConfig = lambda **kwargs: MagicMock()
    module.SpeechSynthesizer = lambda **kwargs: MagicMock(speak_ssml=speak, speak_ssml_async=stream)


@pytest.mark.asyncio
@pytest.mark.parametrize("service_name", ["AzureTTSService", "AzureHttpTTSService"])
@pytest.mark.parametrize("rate", [16000, 32000, 12000, 8000, 22050, 24000, 44100, 48000, 11025])
async def test_frames_carry_synthesis_rate(azure_tts, service_name, rate):
    service = getattr(azure_tts, service_name)(api_key="test", region="eastus")
    _wire_synthesis(service, azure_tts)
    await service.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=TaskManager(),
            pipeline_worker=MagicMock(),
            audio_out_sample_rate=rate,
        )
    )
    try:
        frames = [frame async for frame in service.run_tts("Hello.", "ctx")]
        audio_frames = [frame for frame in frames if isinstance(frame, TTSAudioRawFrame)]
        expected_rate = rate if rate in (8000, 16000, 22050, 24000, 44100, 48000) else 24000
        output_format = service._speech_config.set_speech_synthesis_output_format.call_args.args[0]
        assert output_format.value == expected_rate
        assert azure_tts.sample_rate_to_output_format(rate) == output_format
        assert len(audio_frames) == 1
        frame = audio_frames[0]
        assert frame.sample_rate == expected_rate
        assert frame.audio == b"\x01\x00" * expected_rate
        assert frame.context_id == "ctx"
        assert frame.num_channels == 1
        if service_name == "AzureTTSService":
            assert service._cumulative_audio_offset == (0.75 if rate == 8000 else 1.0)
    finally:
        await service.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("service_name", ["AzureTTSService", "AzureHttpTTSService"])
@pytest.mark.parametrize("rate", [16000, 32000, 12000])
async def test_playback_preserves_duration(azure_tts, service_name, rate):
    service = getattr(azure_tts, service_name)(api_key="test", region="eastus")
    _wire_synthesis(service, azure_tts)
    down, _ = await asyncio.wait_for(
        run_test(
            service,
            frames_to_send=[TTSSpeakFrame("Hello.")],
            pipeline_params=PipelineParams(audio_out_sample_rate=rate),
        ),
        timeout=10,
    )
    frames = [frame for frame in down if isinstance(frame, TTSAudioRawFrame)]
    assert frames
    assert all(frame.sample_rate == rate for frame in frames)
    synthesis_rate = 16000 if rate == 16000 else 24000
    resampler = create_stream_resampler()
    expected = await resampler.resample(b"\x01\x00" * synthesis_rate, synthesis_rate, rate)
    expected += await resampler.flush()
    assert b"".join(frame.audio for frame in frames) == expected
    # The filter's flushed tail adds a few milliseconds to the one-second clip.
    assert sum(len(frame.audio) for frame in frames) == pytest.approx(rate * 2, rel=0.01)
