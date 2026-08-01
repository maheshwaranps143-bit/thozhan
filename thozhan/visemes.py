"""Viseme extraction: audio in, mouth-shape weights out.

The browser avatar is a GLB with ARKit/Oculus-style morph targets. This module
turns synthesised speech into a stream of :class:`VisemeFrame` objects — one per
video frame — that the page applies as morph-target weights.

Viseme set
----------
We use the 15-viseme Oculus/OVR set (``sil``, ``PP``, ``FF``, ``TH``, ``DD``,
``kk``, ``CH``, ``SS``, ``nn``, ``RR``, ``aa``, ``E``, ``ih``, ``oh``, ``ou``)
because it is what Ready Player Me and most off-the-shelf GLB heads ship as
``viseme_*`` morph targets. If you swap in an avatar with a different rig,
change :data:`MORPH_TARGET_NAMES` rather than the viseme set — the rest of the
pipeline should not care what the mesh calls things.

Approach
--------
Two extractors are planned:

* :class:`AlignedVisemeExtractor` — forced-align the known text against the
  synthesised audio, map phonemes to visemes. Accurate, and the right answer,
  but needs an aligner with Tamil phoneme support.
* :class:`EnergyVisemeExtractor` — drive an open/closed mouth from band energy.
  Crude, language-independent, and good enough to get the avatar moving while
  the aligner is being sorted out.

Neither is implemented yet.
"""

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from typing import Literal

from thozhan.config import ServerConfig
from thozhan.tts import AudioClip

Viseme = Literal[
    "sil", "PP", "FF", "TH", "DD", "kk", "CH", "SS", "nn", "RR",
    "aa", "E", "ih", "oh", "ou",
]

VISEMES: tuple[Viseme, ...] = (
    "sil", "PP", "FF", "TH", "DD", "kk", "CH", "SS", "nn", "RR",
    "aa", "E", "ih", "oh", "ou",
)
"""Canonical viseme order. Weight vectors follow this order."""

MORPH_TARGET_NAMES: dict[Viseme, str] = {v: f"viseme_{v}" for v in VISEMES}
"""Viseme -> GLB morph target name. Override for a differently-rigged avatar."""

DEFAULT_FPS = 60
"""Frames per second for the viseme stream. Matches a 60 Hz browser render."""

ARPABET_TO_VISEME: dict[str, Viseme] = {
    # Silence
    "sil": "sil", "sp": "sil", "spn": "sil", "": "sil",
    # Bilabial
    "P": "PP", "B": "PP", "M": "PP",
    # Labiodental
    "F": "FF", "V": "FF",
    # Dental
    "TH": "TH", "DH": "TH",
    # Alveolar stops
    "T": "DD", "D": "DD",
    # Velar
    "K": "kk", "G": "kk", "NG": "nn", "HH": "kk",
    # Postalveolar
    "CH": "CH", "JH": "CH", "SH": "CH", "ZH": "CH",
    # Sibilant
    "S": "SS", "Z": "SS",
    # Nasal / lateral
    "N": "nn", "L": "nn",
    # Rhotic
    "R": "RR", "ER": "RR",
    # Vowels
    "AA": "aa", "AE": "aa", "AH": "aa", "AY": "aa", "AW": "aa",
    "EH": "E", "EY": "E",
    "IH": "ih", "IY": "ih", "Y": "ih",
    "AO": "oh", "OW": "oh", "OY": "oh",
    "UH": "ou", "UW": "ou", "W": "ou",
}
"""ARPABET phoneme -> viseme. Stress digits are stripped before lookup.

Tamil retroflex consonants (ṭ, ḍ, ṇ, ḷ, ẓ) have no ARPABET equivalent. They are
visually close to their alveolar counterparts, so mapping them onto ``DD``/``nn``
is a reasonable approximation — but this table needs extending with a real Tamil
phoneme inventory once the aligner choice is settled.
"""


@dataclass(slots=True)
class VisemeFrame:
    """Mouth shape at one instant.

    Weights are kept as a full vector rather than a single active viseme so the
    browser can blend without knowing anything about coarticulation.

    Attributes:
        t: Seconds from the start of the reply.
        weights: Morph-target weight per viseme, in :data:`VISEMES` order, each
            in [0.0, 1.0]. They need not sum to 1.
        phoneme: Source phoneme, when known. Debugging aid only.
    """

    t: float
    weights: tuple[float, ...]
    phoneme: str | None = None

    def __post_init__(self) -> None:
        if len(self.weights) != len(VISEMES):
            raise ValueError(
                f"expected {len(VISEMES)} weights, got {len(self.weights)}"
            )

    @classmethod
    def silent(cls, t: float) -> "VisemeFrame":
        """A closed, resting mouth at time ``t``."""
        weights = [0.0] * len(VISEMES)
        weights[VISEMES.index("sil")] = 1.0
        return cls(t=t, weights=tuple(weights))

    @classmethod
    def single(cls, t: float, viseme: Viseme, weight: float = 1.0) -> "VisemeFrame":
        """A frame with exactly one viseme active.

        Args:
            t: Timestamp in seconds.
            viseme: Which viseme to activate.
            weight: Its weight, clamped to [0, 1].
        """
        weights = [0.0] * len(VISEMES)
        weights[VISEMES.index(viseme)] = max(0.0, min(1.0, weight))
        return cls(t=t, weights=tuple(weights), phoneme=viseme)

    def to_wire(self) -> dict[str, object]:
        """Serialise for the websocket, using morph-target names as keys.

        Returns:
            A dict the browser can apply directly to
            ``mesh.morphTargetDictionary``. Zero weights are omitted to keep
            frames small — at 60 fps most of the vector is zeros.
        """
        return {
            "t": round(self.t, 4),
            "w": {
                MORPH_TARGET_NAMES[v]: round(w, 3)
                for v, w in zip(VISEMES, self.weights)
                if w > 0.001
            },
        }


@dataclass(slots=True)
class PhonemeSpan:
    """One aligned phoneme with its time bounds.

    Attributes:
        phoneme: Phoneme label, ARPABET or IPA depending on the aligner.
        start: Start time in seconds, relative to the clip.
        end: End time in seconds.
    """

    phoneme: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        """Span length in seconds."""
        return self.end - self.start


class VisemeExtractor(ABC):
    """Contract every viseme backend must satisfy."""

    @abstractmethod
    def extract(self, clip: AudioClip, fps: int = DEFAULT_FPS) -> list[VisemeFrame]:
        """Produce viseme frames covering the whole clip.

        Args:
            clip: Synthesised audio, with ``clip.text`` set when the extractor
                needs it.
            fps: Output frame rate.

        Returns:
            Frames ordered by ``t``, starting at 0.0 and covering
            ``clip.duration_s``. Implementations must return at least one frame
            for a non-empty clip.
        """
        raise NotImplementedError


class AlignedVisemeExtractor(VisemeExtractor):
    """Forced-alignment extractor: text + audio -> phoneme spans -> visemes.

    This is the version worth shipping. Because TTS synthesised the audio, the
    transcript is exactly known, which makes alignment far easier than the
    general case.
    """

    def __init__(self, language: str = "ta", coarticulation_ms: float = 40.0) -> None:
        """Configure the extractor.

        Args:
            language: Language of the audio, passed to the aligner.
            coarticulation_ms: Blend window between adjacent visemes. Hard cuts
                look robotic; real mouths start moving towards the next shape
                before finishing the current one.
        """
        self.language = language
        self.coarticulation_ms = coarticulation_ms

    def extract(self, clip: AudioClip, fps: int = DEFAULT_FPS) -> list[VisemeFrame]:
        """Align ``clip.text`` to ``clip.samples`` and convert to frames.

        Args:
            clip: Audio plus the text it renders.
            fps: Output frame rate.

        Returns:
            Frames covering the clip.

        Raises:
            NotImplementedError: Always, for now.
            ValueError: (once implemented) if ``clip.text`` is empty.
        """
        # TODO: pick an aligner. Montreal Forced Aligner has a Tamil acoustic
        # model but is a heavy dependency and runs offline in batch, not
        # streaming. whisperx alignment is lighter but its phoneme models are
        # English-centric. A third option: have XTTS return its own internal
        # durations, which would be exact and free — check whether
        # inference_stream can expose them.
        # TODO: spans = align(clip.text, clip.samples, self.language)
        # TODO: frames = phonemes_to_frames(spans, clip.duration_s, fps)
        # TODO: apply coarticulation smoothing over self.coarticulation_ms.
        raise NotImplementedError("Forced-alignment viseme extraction is not implemented yet")


class EnergyVisemeExtractor(VisemeExtractor):
    """Amplitude-driven fallback: loud means open, quiet means closed.

    Not accurate lip sync — it cannot distinguish "ma" from "aa" — but it is
    language-independent, needs no aligner, and is enough to verify the whole
    websocket-to-morph-target path end to end.
    """

    def __init__(self, open_viseme: Viseme = "aa", floor: float = 0.02) -> None:
        """Configure the extractor.

        Args:
            open_viseme: Which viseme represents an open mouth.
            floor: RMS below which the mouth is treated as closed.
        """
        self.open_viseme = open_viseme
        self.floor = floor

    def extract(self, clip: AudioClip, fps: int = DEFAULT_FPS) -> list[VisemeFrame]:
        """Map short-time RMS energy onto a single open-mouth viseme.

        Args:
            clip: Audio to analyse. ``clip.text`` is not used.
            fps: Output frame rate.

        Returns:
            Frames covering the clip.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: window the samples at 1/fps, take RMS per window, normalise
        # against the clip's 95th percentile, apply self.floor, and emit
        # VisemeFrame.single(t, self.open_viseme, level).
        # TODO: smooth with a short attack / longer release; raw RMS jitters and
        # makes the jaw chatter.
        raise NotImplementedError("Energy-based viseme extraction is not implemented yet")


def phonemes_to_frames(
    spans: Iterable[PhonemeSpan], duration_s: float, fps: int = DEFAULT_FPS
) -> list[VisemeFrame]:
    """Resample phoneme spans onto a fixed frame grid.

    Args:
        spans: Time-ordered, non-overlapping phoneme spans.
        duration_s: Total clip duration. Frames are emitted for the whole
            duration, including trailing silence.
        fps: Output frame rate.

    Returns:
        ``ceil(duration_s * fps)`` frames, ordered by ``t``.

    Raises:
        NotImplementedError: Always, for now.
    """
    # TODO: for each frame time, find the covering span, look the phoneme up in
    # ARPABET_TO_VISEME (stripping trailing stress digits), and emit a
    # single-viseme frame. Then blend adjacent frames for coarticulation.
    raise NotImplementedError("Phoneme-to-frame resampling is not implemented yet")


def map_phoneme(phoneme: str) -> Viseme:
    """Map one phoneme label to a viseme.

    Args:
        phoneme: ARPABET label, optionally carrying a stress digit ("AA1").

    Returns:
        The matching viseme, or ``"sil"`` for anything unrecognised. Unknown
        phonemes resolve to silence rather than raising: a mis-shaped mouth for
        one frame is a better failure than a crashed pipeline.
    """
    key = phoneme.strip().rstrip("0123456789").upper()
    return ARPABET_TO_VISEME.get(key, ARPABET_TO_VISEME.get(key.lower(), "sil"))


@dataclass(slots=True)
class VisemeBroadcaster:
    """Websocket server that pushes viseme frames to the browser avatar.

    Wire protocol, newline-free JSON objects, one per message::

        {"type": "reply_start", "text": "..."}
        {"type": "frames", "index": 0, "frames": [{"t": 0.0, "w": {...}}, ...]}
        {"type": "audio", "index": 0, "sample_rate": 24000, "pcm": "<base64 int16>"}
        {"type": "reply_end"}

    Frames are sent in batches per audio chunk rather than one message per
    frame: 60 messages a second per client is needless overhead, and the client
    is scheduling playback against its own clock anyway.

    Attributes:
        config: Host, port, and whether audio is sent alongside visemes.
    """

    config: ServerConfig
    _clients: set[object] = field(default_factory=set, repr=False)
    _server: object | None = field(default=None, repr=False)

    async def start(self) -> None:
        """Bind the websocket server and begin accepting clients.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: self._server = await websockets.serve(
        #     self._handle_client, self.config.host, self.config.port)
        # TODO: also serve web/ over plain HTTP on port+1 so the page can be
        # opened without a separate static server. file:// will not work — the
        # GLB loader needs a real origin.
        raise NotImplementedError("Websocket server startup is not implemented yet")

    async def stop(self) -> None:
        """Close all client connections and shut the server down."""
        # TODO: close self._server and await wait_closed().
        return None

    async def broadcast(self, message: dict[str, object]) -> None:
        """Send one message to every connected client.

        Disconnected clients are dropped silently — the avatar going away must
        never stall the audio pipeline.

        Args:
            message: JSON-serialisable payload.
        """
        if not self._clients:
            return
        payload = json.dumps(message, separators=(",", ":"))
        # TODO: await asyncio.gather(*(c.send(payload) for c in self._clients),
        #     return_exceptions=True) and prune the failures.
        raise NotImplementedError("Websocket broadcast is not implemented yet")

    async def send_frames(self, frames: list[VisemeFrame], index: int = 0) -> None:
        """Broadcast a batch of viseme frames.

        Args:
            frames: Frames for one audio chunk.
            index: Chunk index within the reply, so the client can order them.
        """
        await self.broadcast(
            {"type": "frames", "index": index, "frames": [f.to_wire() for f in frames]}
        )

    async def send_audio(self, clip: AudioClip) -> None:
        """Broadcast a synthesised audio chunk, when ``send_audio`` is enabled.

        Args:
            clip: Audio to send.

        Raises:
            NotImplementedError: Always, for now.
        """
        if not self.config.send_audio:
            return
        # TODO: convert to int16, base64-encode, and send as {"type": "audio"}.
        # Binary websocket frames with a small header would be cheaper than
        # base64's 33% overhead — worth doing if bandwidth ever matters.
        raise NotImplementedError("Audio streaming to the browser is not implemented yet")

    async def _handle_client(self, connection: object) -> None:
        """Register a client and keep the connection open until it drops."""
        self._clients.add(connection)
        try:
            # TODO: send a hello message with VISEMES + MORPH_TARGET_NAMES so
            # the page can validate the GLB has the morph targets it needs.
            await asyncio.Future()
        finally:
            self._clients.discard(connection)


async def stream_visemes(
    clips: AsyncIterator[AudioClip],
    extractor: VisemeExtractor,
    fps: int = DEFAULT_FPS,
) -> AsyncIterator[tuple[AudioClip, list[VisemeFrame]]]:
    """Pair each audio chunk with its viseme frames.

    Args:
        clips: Audio chunks from :meth:`thozhan.tts.TextToSpeech.stream`.
        extractor: Extractor to run over each chunk.
        fps: Output frame rate.

    Yields:
        ``(clip, frames)`` tuples in playback order. Frame timestamps are
        relative to the start of the reply, not the chunk.
    """
    elapsed = 0.0
    async for clip in clips:
        frames = await asyncio.to_thread(extractor.extract, clip, fps)
        yield clip, [
            VisemeFrame(t=f.t + elapsed, weights=f.weights, phoneme=f.phoneme)
            for f in frames
        ]
        elapsed += clip.duration_s
