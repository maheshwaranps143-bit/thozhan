"""Text-to-speech: Tanglish text in, audio out.

XTTS-v2 (Coqui) is the current choice because it clones a voice from a short
reference clip and handles Tamil, which most open TTS models do not.

The catch: XTTS-v2 has no Tanglish mode. It takes a single ``language`` code and
applies one phonemiser to the whole string. Feeding it romanised Tamil under
``language="en"`` produces an English speaker attempting Tamil, which sounds
wrong; feeding Tamil script under ``language="ta"`` mispronounces the embedded
English words. :func:`prepare_text` is where that trade-off gets resolved, and
it is not solved yet — see the TODOs.

Synthesis is streamed. :meth:`TextToSpeech.stream` yields :class:`AudioClip`
chunks so the viseme stage and the speaker can start on the first chunk instead
of waiting for a whole sentence.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    Float32Array = NDArray[np.float32]
else:
    Float32Array = "NDArray[np.float32]"

from thozhan.config import TTSConfig


@dataclass(slots=True)
class AudioClip:
    """A block of synthesised speech.

    Attributes:
        samples: Mono float32 PCM in [-1.0, 1.0].
        sample_rate: Samples per second. XTTS-v2 emits 24000.
        text: The text this clip renders. Carried along because the viseme
            stage needs it for forced alignment.
        index: Position of this chunk within one reply, starting at 0.
        is_final: True on the last chunk of a reply.
    """

    samples: "Float32Array"
    sample_rate: int
    text: str = ""
    index: int = 0
    is_final: bool = False

    @property
    def duration_s(self) -> float:
        """Playback duration in seconds."""
        return len(self.samples) / self.sample_rate


class TextToSpeech(ABC):
    """Contract every TTS backend must satisfy."""

    @abstractmethod
    def load(self) -> None:
        """Load weights and compute the speaker latents. Blocking."""
        raise NotImplementedError

    @abstractmethod
    def stream(self, text: str) -> AsyncIterator[AudioClip]:
        """Synthesise ``text``, yielding audio chunks as they are produced.

        Args:
            text: One speakable chunk, typically a sentence from
                :func:`thozhan.llm.sentence_chunks`.

        Yields:
            :class:`AudioClip` chunks in playback order. The last has
            ``is_final=True``.
        """
        raise NotImplementedError

    async def synthesize(self, text: str) -> AudioClip:
        """Synthesise ``text`` and return it as one concatenated clip.

        Convenience wrapper for non-streaming callers, such as the tests and
        offline batch rendering. Interactive use should prefer :meth:`stream`.

        Args:
            text: Text to speak.

        Returns:
            A single :class:`AudioClip` with ``is_final=True``.

        Raises:
            ValueError: If ``text`` produced no audio.
        """
        import numpy as np

        chunks = [chunk async for chunk in self.stream(text)]
        if not chunks:
            raise ValueError(f"synthesis produced no audio for {text!r}")
        return AudioClip(
            samples=np.concatenate([c.samples for c in chunks]),
            sample_rate=chunks[0].sample_rate,
            text=text,
            index=0,
            is_final=True,
        )

    def unload(self) -> None:
        """Free model memory. Default is a no-op."""
        return None


class XttsV2TTS(TextToSpeech):
    """XTTS-v2 backend via the ``coqui-tts`` package.

    Speaker latents are computed once at load time from the reference wav.
    Recomputing them per utterance costs roughly 200 ms and there is no reason
    to pay it repeatedly for a fixed voice.
    """

    def __init__(self, config: TTSConfig, device: str = "cuda") -> None:
        """Configure the backend. Weights are loaded by :meth:`load`.

        Args:
            config: Model directory, speaker reference, and streaming settings.
            device: ``"cuda"`` or ``"cpu"``. XTTS-v2 on CPU runs well below
                real time and is not usable interactively.
        """
        self.config = config
        self.device = device
        self._model: object | None = None
        self._gpt_cond_latent: object | None = None
        self._speaker_embedding: object | None = None

    def load(self) -> None:
        """Load the checkpoint and precompute speaker latents.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: load config.json + model.pth from self.config.model_dir with
        # TTS.tts.configs.xtts_config.XttsConfig / TTS.tts.models.xtts.Xtts,
        # then .to(self.device).
        # TODO: self._gpt_cond_latent, self._speaker_embedding =
        #     self._model.get_conditioning_latents(audio_path=[speaker_wav])
        # TODO: note the licence. XTTS-v2 ships under the Coqui Public Model
        # License, which is not a standard OSS licence. Confirm it permits the
        # intended use before this project is distributed.
        raise NotImplementedError("XTTS-v2 model loading is not implemented yet")

    async def stream(self, text: str) -> AsyncIterator[AudioClip]:
        """Stream synthesis for one chunk of text.

        Args:
            text: Text to speak.

        Yields:
            :class:`AudioClip` chunks.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: prepared = prepare_text(text, self.config.language)
        # TODO: iterate self._model.inference_stream(prepared, language, latents,
        #     stream_chunk_size=self.config.stream_chunk_size), converting each
        #     torch tensor to a float32 numpy array on the CPU.
        # TODO: run the blocking generator on a worker thread and hand chunks
        #     back through an asyncio.Queue, same shape as LlamaCppLLM.stream.
        raise NotImplementedError("XTTS-v2 synthesis is not implemented yet")
        yield  # pragma: no cover - marks this as an async generator


def prepare_text(text: str, language: str) -> str:
    """Prepare Tanglish text for a single-language phonemiser.

    XTTS-v2 accepts one language code per call. Tanglish needs two, so the text
    has to be massaged into whichever script the chosen phonemiser handles best.

    Args:
        text: The reply text from the LLM, in Latin script by default.
        language: XTTS language code the caller will pass to inference.

    Returns:
        Text ready to hand to XTTS-v2.

    Raises:
        NotImplementedError: Always, for now.
    """
    # TODO: decide the strategy and measure it, rather than guessing. Three
    # candidates, in increasing order of effort:
    #   1. Transliterate everything into Tamil script and synthesise with
    #      language="ta". English words get a Tamil accent — which is arguably
    #      correct for how a Tanglish speaker actually pronounces them.
    #   2. Segment the sentence by language and synthesise each run separately,
    #      then crossfade. Preserves pronunciation, but prosody breaks at every
    #      seam and latency roughly doubles.
    #   3. Fine-tune XTTS-v2 on Tanglish speech. Best result, largest effort,
    #      and needs a dataset that does not currently exist.
    # Start with (1) — it is one function call and gives a baseline to beat.
    # TODO: strip emoji and markdown before this point; XTTS reads asterisks
    # aloud.
    raise NotImplementedError("Tanglish text preparation is not implemented yet")


def write_wav(clip: AudioClip, path: str) -> None:
    """Write a clip to a 16-bit PCM wav file, for debugging and eval sets.

    Args:
        clip: Audio to write.
        path: Destination path. Overwritten if it exists.
    """
    import wave

    import numpy as np

    pcm16 = (np.clip(clip.samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(clip.sample_rate)
        handle.writeframes(pcm16.tobytes())


async def play(clip: AudioClip) -> None:
    """Play a clip on the default output device.

    Args:
        clip: Audio to play.

    Raises:
        NotImplementedError: Always, for now.
    """
    # TODO: push onto a persistent sounddevice.OutputStream rather than calling
    # sd.play() per chunk — reopening the stream between chunks inserts an
    # audible gap. The same stream should be interruptible for barge-in.
    raise NotImplementedError("Audio playback is not implemented yet")
    await asyncio.sleep(0)  # pragma: no cover
