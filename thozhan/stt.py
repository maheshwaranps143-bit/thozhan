"""Speech-to-text: microphone frames in, Tanglish transcript out.

Two responsibilities live here:

* :class:`MicrophoneSource` — capture 16 kHz mono frames and cut them into
  utterances using a voice activity detector.
* :class:`WhisperCppSTT` — hand a finished utterance to whisper.cpp and get
  text back.

Transcription is CPU/GPU-blocking work inside a native library, so the async
surface (:meth:`SpeechToText.transcribe`) is a thin ``asyncio.to_thread``
wrapper over a synchronous implementation. Keep the blocking work in
``_transcribe_sync`` so it stays testable without an event loop.

Tanglish note: Whisper is not trained on code-mixed Tamil-English, and its
output for such audio is unstable — sometimes Tamil script, sometimes
romanised, sometimes a translation. Normalising that is the job of
:func:`normalise_tanglish`, and it is the single largest open question in the
project.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    Float32Array = NDArray[np.float32]
else:  # numpy stays a runtime dependency, but the annotation is cheap this way
    Float32Array = "NDArray[np.float32]"

from thozhan.config import AudioConfig, STTConfig

Script = Literal["tamil", "latin", "mixed", "unknown"]
"""Which writing system a transcript came back in."""


@dataclass(slots=True)
class Utterance:
    """One VAD-delimited stretch of speech, ready for transcription.

    Attributes:
        samples: Mono float32 PCM in [-1.0, 1.0], at ``sample_rate``.
        sample_rate: Samples per second. Whisper requires 16000.
        started_at: ``time.perf_counter()`` when the first speech frame landed.
            The end-to-end latency measurement is anchored on this, not on the
            moment transcription started.
        ended_at: ``time.perf_counter()`` when the VAD declared the utterance
            finished.
    """

    samples: "Float32Array"
    sample_rate: int
    started_at: float
    ended_at: float

    @property
    def duration_s(self) -> float:
        """Length of the captured audio in seconds."""
        return len(self.samples) / self.sample_rate


@dataclass(slots=True)
class Transcript:
    """What the STT stage hands to the LLM stage.

    Attributes:
        text: The recognised utterance, after :func:`normalise_tanglish`.
        raw_text: Whisper's output before normalisation. Kept so that
            normalisation can be evaluated offline against real recordings.
        script: Which script ``raw_text`` came back in.
        language: Language code Whisper reported, or the configured hint when
            the decoder does not report one.
        confidence: Mean token log-probability mapped to [0, 1], or None when
            the backend does not expose it. Used to decide whether to ask the
            user to repeat rather than to guess.
        duration_s: Duration of the source audio, for real-time-factor stats.
    """

    text: str
    raw_text: str = ""
    script: Script = "unknown"
    language: str = "ta"
    confidence: float | None = None
    duration_s: float = 0.0

    def is_empty(self) -> bool:
        """True when there is nothing worth sending to the LLM."""
        return not self.text.strip()


class AudioSource(ABC):
    """Anything that can produce utterances: a mic, a file, a test fixture."""

    @abstractmethod
    def utterances(self) -> AsyncIterator[Utterance]:
        """Yield utterances as they are captured.

        Yields:
            One :class:`Utterance` per detected stretch of speech.
        """
        raise NotImplementedError

    async def aclose(self) -> None:
        """Release the underlying device. Safe to call more than once."""
        return None


class MicrophoneSource(AudioSource):
    """Captures from the default input device and segments with a VAD.

    The capture callback runs on a PortAudio thread, so frames are pushed onto
    an :class:`asyncio.Queue` via ``call_soon_threadsafe`` and consumed on the
    event loop. Do not do work in the callback — a slow callback drops frames.
    """

    def __init__(self, config: AudioConfig) -> None:
        """Prepare the source. The device is not opened until iteration starts.

        Args:
            config: Capture and VAD settings.
        """
        self.config = config
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=100)
        self._stream: object | None = None
        self._vad: object | None = None

    async def utterances(self) -> AsyncIterator[Utterance]:
        """Open the mic and yield utterances until cancelled.

        Yields:
            One :class:`Utterance` per VAD segment.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: open a sounddevice.RawInputStream at config.sample_rate with
        # blocksize=config.frame_samples and dtype='int16'; push each block onto
        # self._queue from the callback.
        # TODO: run webrtcvad.Vad(config.vad_aggressiveness) over the frames,
        # opening a segment on the first speech frame and closing it after
        # config.silence_ms of continuous non-speech (or config.max_utterance_ms,
        # whichever comes first).
        # TODO: prepend ~300ms of pre-roll from a ring buffer — the VAD reliably
        # clips the first consonant otherwise, which matters a lot for Tamil
        # retroflex onsets.
        raise NotImplementedError("Microphone capture is not implemented yet")
        yield  # pragma: no cover - marks this as an async generator

    async def aclose(self) -> None:
        """Stop and close the PortAudio stream."""
        # TODO: stop/close self._stream and drain the queue.
        return None


class SpeechToText(ABC):
    """Contract every STT backend must satisfy."""

    @abstractmethod
    def load(self) -> None:
        """Load model weights into memory. Blocking; call once at startup."""
        raise NotImplementedError

    @abstractmethod
    def _transcribe_sync(self, utterance: Utterance) -> Transcript:
        """Blocking transcription. Implemented by each backend."""
        raise NotImplementedError

    async def transcribe(self, utterance: Utterance) -> Transcript:
        """Transcribe one utterance without blocking the event loop.

        Args:
            utterance: Mono 16 kHz audio, as produced by an :class:`AudioSource`.

        Returns:
            A :class:`Transcript`. An empty ``text`` is a valid result and means
            the audio held no speech — callers must handle it rather than treat
            it as an error.
        """
        return await asyncio.to_thread(self._transcribe_sync, utterance)

    def unload(self) -> None:
        """Free model memory. Default is a no-op."""
        return None


class WhisperCppSTT(SpeechToText):
    """Whisper.cpp backend, via the ``pywhispercpp`` bindings.

    We deliberately do not use faster-whisper/CTranslate2 here: whisper.cpp
    keeps the "one static binary, no Python runtime required" option open for
    the low-cost-hardware stretch goal.
    """

    def __init__(self, config: STTConfig, device: str = "cpu") -> None:
        """Configure the backend. Weights are loaded by :meth:`load`.

        Args:
            config: Whisper settings, including the model path.
            device: ``"cuda"`` or ``"cpu"``. Only affects whisper.cpp builds
                compiled with CUDA support.
        """
        self.config = config
        self.device = device
        self._model: object | None = None

    def load(self) -> None:
        """Load the GGML weights.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: self._model = pywhispercpp.model.Model(
        #     str(self.config.model_path),
        #     n_threads=self.config.n_threads,
        #     language=self.config.language_hint,
        #     translate=self.config.translate,
        # )
        raise NotImplementedError("Whisper.cpp model loading is not implemented yet")

    def _transcribe_sync(self, utterance: Utterance) -> Transcript:
        """Run whisper.cpp over one utterance.

        Args:
            utterance: Mono float32 PCM at 16 kHz.

        Returns:
            A populated :class:`Transcript`.

        Raises:
            NotImplementedError: Always, for now.
            ValueError: (once implemented) if the sample rate is not 16 kHz.
        """
        # TODO: segments = self._model.transcribe(utterance.samples, ...)
        # TODO: join segment texts, then feed through normalise_tanglish().
        # TODO: derive confidence from segment avg_logprob; exp() is a rough but
        # workable mapping to [0, 1].
        raise NotImplementedError("Whisper.cpp transcription is not implemented yet")


def detect_script(text: str) -> Script:
    """Classify the writing system of a transcript.

    Args:
        text: Raw decoder output.

    Returns:
        ``"tamil"`` for predominantly Tamil script (U+0B80-U+0BFF), ``"latin"``
        for romanised text, ``"mixed"`` when both are well represented, and
        ``"unknown"`` for text with too few letters to judge.
    """
    tamil = sum(1 for ch in text if "஀" <= ch <= "௿")
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    total = tamil + latin
    if total < 3:
        return "unknown"
    tamil_ratio = tamil / total
    if tamil_ratio > 0.85:
        return "tamil"
    if tamil_ratio < 0.15:
        return "latin"
    return "mixed"


def normalise_tanglish(raw_text: str, target_script: Script = "latin") -> str:
    """Normalise a code-mixed transcript into one consistent representation.

    Whisper returns Tanglish inconsistently: the same speaker saying the same
    sentence twice can come back once as Tamil script and once romanised. The
    LLM prompt is far easier to control if one representation is picked and
    enforced, so this function transliterates towards ``target_script`` while
    leaving genuinely English words alone.

    Args:
        raw_text: Whisper's output, in whatever script it chose.
        target_script: ``"latin"`` to romanise Tamil script, ``"tamil"`` to go
            the other way.

    Returns:
        The normalised text.

    Raises:
        NotImplementedError: Always, for now.
    """
    # TODO: transliterate Tamil script <-> Latin. `aksharamukha` and
    # `indic-transliteration` both handle ta-Taml <-> ISO 15919; ISO output is
    # diacritic-heavy and probably needs folding to plain ASCII afterwards.
    # TODO: the hard part is not transliteration but deciding which romanised
    # tokens are English words ("meeting", "call") and must be left as-is, versus
    # romanised Tamil ("vanakkam") that should be treated as Tamil. A word list
    # plus a frequency check is the cheap first attempt.
    # TODO: build an evaluation set of real Tanglish recordings before tuning
    # any of this; there is no point optimising against intuition.
    raise NotImplementedError("Tanglish normalisation is not implemented yet")


@dataclass(slots=True)
class TranscriptionStats:
    """Aggregate STT quality numbers, accumulated over a session.

    Attributes:
        utterances: How many utterances were transcribed.
        total_audio_s: Total audio duration seen.
        total_decode_s: Total wall-clock time spent decoding.
        empty_results: Utterances that produced no text.
        script_counts: How often each script was returned, which is the quickest
            signal that the language hint is wrong.
    """

    utterances: int = 0
    total_audio_s: float = 0.0
    total_decode_s: float = 0.0
    empty_results: int = 0
    script_counts: dict[str, int] = field(default_factory=dict)

    @property
    def real_time_factor(self) -> float:
        """Decode seconds per audio second. Below 1.0 is faster than real time."""
        if self.total_audio_s == 0:
            return 0.0
        return self.total_decode_s / self.total_audio_s
