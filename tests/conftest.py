"""Shared fixtures: fake stages that satisfy the contracts without models.

These fakes exist so the wiring in :mod:`thozhan.pipeline` can be tested on a
machine with no GPU and no weights. They are deliberately dumb — a fake that
starts doing clever things stops being a test of the pipeline and starts being
a test of itself.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pytest

from thozhan.config import (
    AudioConfig,
    Config,
    LLMConfig,
    ServerConfig,
    STTConfig,
    TTSConfig,
)
from thozhan.llm import Conversation, LanguageModel
from thozhan.pipeline import Pipeline, Stages
from thozhan.stt import AudioSource, SpeechToText, Transcript, Utterance
from thozhan.tts import AudioClip, TextToSpeech
from thozhan.visemes import VISEMES, VisemeBroadcaster, VisemeExtractor, VisemeFrame

SAMPLE_RATE = 16_000
TTS_SAMPLE_RATE = 24_000


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """A Config pointing at temp paths. Nothing on disk is required to exist."""
    return Config(
        stt=STTConfig(model_path=tmp_path / "whisper.bin"),
        llm=LLMConfig(model_path=tmp_path / "llama.gguf", system_prompt_path=None),
        tts=TTSConfig(
            model_dir=tmp_path / "xtts",
            speaker_wav=tmp_path / "speaker.wav",
            sample_rate=TTS_SAMPLE_RATE,
        ),
        audio=AudioConfig(sample_rate=SAMPLE_RATE),
        server=ServerConfig(port=0),
        device="cpu",
        latency_log_path=tmp_path / "latency.jsonl",
    )


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


def make_utterance(seconds: float = 1.5, sample_rate: int = SAMPLE_RATE) -> Utterance:
    """Build an :class:`Utterance` of silence, for tests that need any input."""
    now = time.perf_counter()
    samples = np.zeros(int(seconds * sample_rate), dtype=np.float32)
    return Utterance(
        samples=samples, sample_rate=sample_rate, started_at=now, ended_at=now
    )


class FakeSTT(SpeechToText):
    """Returns a fixed transcript, ignoring the audio entirely."""

    def __init__(self, text: str = "enna panra machan") -> None:
        self.text = text
        self.loaded = False
        self.calls = 0

    def load(self) -> None:
        self.loaded = True

    def _transcribe_sync(self, utterance: Utterance) -> Transcript:
        self.calls += 1
        return Transcript(
            text=self.text,
            raw_text=self.text,
            script="latin",
            confidence=0.9,
            duration_s=utterance.duration_s,
        )


class FakeLLM(LanguageModel):
    """Streams a fixed reply, one word at a time."""

    def __init__(self, reply: str = "Nalla iruken da. Neenga epdi iruken?") -> None:
        self.reply = reply
        self.loaded = False
        self.seen: list[Conversation] = []

    def load(self) -> None:
        self.loaded = True

    async def stream(self, conversation: Conversation) -> AsyncIterator[str]:
        self.seen.append(conversation)
        for word in self.reply.split(" "):
            await asyncio.sleep(0)
            yield word + " "


class FakeTTS(TextToSpeech):
    """Emits two chunks of silence per sentence, at the configured rate."""

    def __init__(self, sample_rate: int = TTS_SAMPLE_RATE, chunks: int = 2) -> None:
        self.sample_rate = sample_rate
        self.chunks = chunks
        self.loaded = False
        self.spoken: list[str] = []

    def load(self) -> None:
        self.loaded = True

    async def stream(self, text: str) -> AsyncIterator[AudioClip]:
        self.spoken.append(text)
        for i in range(self.chunks):
            await asyncio.sleep(0)
            yield AudioClip(
                samples=np.zeros(self.sample_rate // 4, dtype=np.float32),
                sample_rate=self.sample_rate,
                text=text,
                index=i,
                is_final=i == self.chunks - 1,
            )


class FakeVisemeExtractor(VisemeExtractor):
    """Emits alternating open/closed frames at the requested frame rate."""

    def extract(self, clip: AudioClip, fps: int = 60) -> list[VisemeFrame]:
        count = max(1, int(clip.duration_s * fps))
        return [
            VisemeFrame.single(i / fps, "aa" if i % 2 else "sil")
            for i in range(count)
        ]


class FakeBroadcaster(VisemeBroadcaster):
    """Records messages instead of sending them over a websocket."""

    def __init__(self, config: ServerConfig) -> None:
        super().__init__(config=config)
        self.messages: list[dict[str, object]] = []
        self.started = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False

    async def broadcast(self, message: dict[str, object]) -> None:
        self.messages.append(message)

    async def send_audio(self, clip: AudioClip) -> None:
        self.messages.append(
            {"type": "audio", "index": clip.index, "sample_rate": clip.sample_rate}
        )

    def of_type(self, kind: str) -> list[dict[str, object]]:
        """All recorded messages with ``type == kind``."""
        return [m for m in self.messages if m.get("type") == kind]


class FakeSource(AudioSource):
    """Yields a fixed list of utterances and then stops."""

    def __init__(self, count: int = 1) -> None:
        self.count = count
        self.closed = False

    async def utterances(self) -> AsyncIterator[Utterance]:
        for _ in range(self.count):
            yield make_utterance()
            await asyncio.sleep(0)

    async def aclose(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# Assembled fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def stages(config: Config) -> Stages:
    """A Stages bundle wired entirely from fakes."""
    return Stages(
        stt=FakeSTT(),
        llm=FakeLLM(),
        tts=FakeTTS(sample_rate=config.tts.sample_rate),
        visemes=FakeVisemeExtractor(),
        broadcaster=FakeBroadcaster(config.server),
    )


@pytest.fixture
def pipeline(config: Config, stages: Stages) -> Pipeline:
    """A Pipeline over fake stages, ready to run without any model files."""
    return Pipeline(config=config, stages=stages, source=FakeSource())


@pytest.fixture
def utterance() -> Utterance:
    """1.5 s of silence."""
    return make_utterance()


@pytest.fixture
def zero_weights() -> tuple[float, ...]:
    """A weight vector of the correct length, all zeros."""
    return tuple(0.0 for _ in VISEMES)
