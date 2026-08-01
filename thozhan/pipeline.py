"""Pipeline orchestration and latency accounting.

This module owns the wiring — mic to STT to LLM to TTS to visemes to browser —
and the measurement of how long each hop takes. The wiring here is real code;
what it calls into is stubbed. Running :meth:`Pipeline.run` today will raise
``NotImplementedError`` from whichever stage it reaches first.

Why latency is the headline metric
----------------------------------
A voice assistant that answers correctly in four seconds feels broken. The
number that matters is not total turn time but **time to first audio**: the gap
between the user finishing their sentence and the avatar starting to speak.
Everything after that overlaps with playback and is effectively free, which is
why the LLM streams into sentence chunks and TTS streams into audio chunks.

The budget being aimed at on the RTX 4070, per turn:

    VAD tail (fixed)          ~700 ms   config.audio.silence_ms
    Whisper large-v3           ~300 ms   for a 3 s utterance
    Llama 3.1 8B Q4 TTFT       ~150 ms
    First sentence generated   ~400 ms
    XTTS-v2 first chunk        ~400 ms
    Visemes for first chunk     ~50 ms
    ------------------------------------
    time to first audio       ~2000 ms

Nothing above has been measured. They are targets, and :class:`TurnLatency`
exists to find out how wrong they are.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator

from thozhan.config import Config
from thozhan.llm import (
    Conversation,
    LanguageModel,
    build_conversation,
    load_system_prompt,
    sentence_chunks,
)
from thozhan.stt import AudioSource, SpeechToText, Transcript, Utterance
from thozhan.tts import AudioClip, TextToSpeech
from thozhan.visemes import (
    DEFAULT_FPS,
    VisemeBroadcaster,
    VisemeExtractor,
    VisemeFrame,
)

log = logging.getLogger("thozhan.pipeline")


# --------------------------------------------------------------------------
# Latency accounting
# --------------------------------------------------------------------------


@dataclass(slots=True)
class TurnLatency:
    """Per-stage timings for one conversational turn. All values in seconds.

    Attributes:
        turn_id: Monotonic counter, starting at 1.
        audio_duration_s: Length of the captured utterance.
        stt_s: Whisper decode time.
        llm_ttft_s: Time from prompt submission to the first token.
        llm_total_s: Time until the token stream ended.
        tts_first_chunk_s: Time from the first sentence being ready to the first
            audio chunk existing.
        tts_total_s: Total time spent inside synthesis across all chunks.
        viseme_total_s: Total time spent extracting visemes.
        time_to_first_audio_s: Utterance end to first audio chunk. **The metric.**
        turn_total_s: Utterance end to the last chunk being sent.
        chunks: How many audio chunks the reply produced.
        stage_errors: Stage name -> exception repr, for turns that failed
            partway. A turn with entries here has meaningless downstream timings.
    """

    turn_id: int
    audio_duration_s: float = 0.0
    stt_s: float = 0.0
    llm_ttft_s: float = 0.0
    llm_total_s: float = 0.0
    tts_first_chunk_s: float = 0.0
    tts_total_s: float = 0.0
    viseme_total_s: float = 0.0
    time_to_first_audio_s: float = 0.0
    turn_total_s: float = 0.0
    chunks: int = 0
    stage_errors: dict[str, str] = field(default_factory=dict)

    def real_time_factor(self) -> float:
        """Turn time divided by audio duration. Below 1.0 beats the speaker."""
        if self.audio_duration_s == 0:
            return 0.0
        return self.turn_total_s / self.audio_duration_s

    def summary(self) -> str:
        """One-line, log-friendly rendering."""
        return (
            f"turn={self.turn_id} "
            f"audio={self.audio_duration_s * 1000:.0f}ms "
            f"stt={self.stt_s * 1000:.0f}ms "
            f"ttft={self.llm_ttft_s * 1000:.0f}ms "
            f"llm={self.llm_total_s * 1000:.0f}ms "
            f"tts1={self.tts_first_chunk_s * 1000:.0f}ms "
            f"viseme={self.viseme_total_s * 1000:.0f}ms "
            f"→ first_audio={self.time_to_first_audio_s * 1000:.0f}ms "
            f"total={self.turn_total_s * 1000:.0f}ms"
        )


class LatencyRecorder:
    """Collects :class:`TurnLatency` records and optionally writes them as JSONL.

    Keeping every turn in memory is fine — a long session is a few thousand
    small records — and makes :meth:`percentiles` cheap.
    """

    def __init__(self, path: Path | None = None) -> None:
        """Create a recorder.

        Args:
            path: JSONL file to append to, or None to keep records in memory
                only. The parent directory is created if needed.
        """
        self.path = path
        self.turns: list[TurnLatency] = []
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, turn: TurnLatency) -> None:
        """Store a turn and append it to the JSONL file if one is configured.

        Args:
            turn: Completed turn timings.
        """
        self.turns.append(turn)
        log.info("%s", turn.summary())
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(asdict(turn), separators=(",", ":")) + "\n")

    def percentiles(self, attr: str = "time_to_first_audio_s") -> dict[str, float]:
        """Compute p50/p90/p99 for one timing field.

        Args:
            attr: Field name on :class:`TurnLatency`.

        Returns:
            A dict with ``p50``, ``p90``, ``p99`` and ``n``. Empty-ish zeros when
            no turns have been recorded yet.
        """
        values = sorted(getattr(t, attr) for t in self.turns if not t.stage_errors)
        if not values:
            return {"p50": 0.0, "p90": 0.0, "p99": 0.0, "n": 0}

        def pick(q: float) -> float:
            idx = min(len(values) - 1, int(q * len(values)))
            return values[idx]

        return {
            "p50": pick(0.50),
            "p90": pick(0.90),
            "p99": pick(0.99),
            "n": float(len(values)),
        }


@contextmanager
def stage_timer(sink: dict[str, float], name: str) -> Iterator[None]:
    """Time a block and write the elapsed seconds into ``sink[name]``.

    The timing is recorded even when the block raises, so a failed turn still
    reports how long it spent before failing.

    Args:
        sink: Dict to write into.
        name: Key to write.
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        sink[name] = time.perf_counter() - start


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Stages:
    """The four swappable model stages, plus the browser sink.

    Bundled into one object so tests can substitute fakes for all of them
    without :class:`Pipeline` growing a five-argument constructor.
    """

    stt: SpeechToText
    llm: LanguageModel
    tts: TextToSpeech
    visemes: VisemeExtractor
    broadcaster: VisemeBroadcaster


class Pipeline:
    """Runs the conversation loop: listen, think, speak, animate.

    The loop is strictly sequential per turn — no two turns overlap. Barge-in
    (user interrupts mid-reply) is a roadmap item, not a current behaviour, and
    will need this loop restructured around a cancellable reply task.
    """

    def __init__(
        self,
        config: Config,
        stages: Stages,
        source: AudioSource,
        recorder: LatencyRecorder | None = None,
    ) -> None:
        """Wire the pipeline together.

        Args:
            config: Process configuration.
            stages: Model backends and the websocket sink.
            source: Where utterances come from.
            recorder: Latency sink. One is created from
                ``config.latency_log_path`` if not supplied.
        """
        self.config = config
        self.stages = stages
        self.source = source
        self.recorder = recorder or LatencyRecorder(config.latency_log_path)
        self.conversation = Conversation(system_prompt=load_system_prompt(config.llm))
        self._turn_id = 0

    # -- lifecycle ---------------------------------------------------------

    async def load(self) -> None:
        """Load every model, in parallel where possible.

        Loading is blocking native work, so each backend goes onto its own
        thread. On a cold start this is the slowest thing the process does —
        expect tens of seconds, dominated by XTTS-v2.

        Raises:
            FileNotFoundError: If any configured model file is missing.
        """
        self.config.validate_paths()
        log.info("loading models (device=%s)", self.config.device)
        start = time.perf_counter()
        await asyncio.gather(
            asyncio.to_thread(self.stages.stt.load),
            asyncio.to_thread(self.stages.llm.load),
            asyncio.to_thread(self.stages.tts.load),
        )
        log.info("models loaded in %.1fs", time.perf_counter() - start)

    async def aclose(self) -> None:
        """Release devices and free model memory. Safe to call twice."""
        await self.source.aclose()
        await self.stages.broadcaster.stop()
        for stage in (self.stages.stt, self.stages.llm, self.stages.tts):
            stage.unload()

    @asynccontextmanager
    async def session(self) -> AsyncIterator["Pipeline"]:
        """Context manager that loads models on entry and cleans up on exit."""
        await self.load()
        await self.stages.broadcaster.start()
        try:
            yield self
        finally:
            await self.aclose()

    # -- main loop ---------------------------------------------------------

    async def run(self) -> None:
        """Listen and respond until cancelled.

        A failure inside one turn is logged and recorded, and the loop continues
        to the next utterance. A single bad transcription should not end the
        conversation.
        """
        async with self.session():
            async for utterance in self.source.utterances():
                try:
                    await self.handle_turn(utterance)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    log.exception("turn %d failed", self._turn_id)

    async def handle_turn(self, utterance: Utterance) -> TurnLatency:
        """Run one full turn and return its timings.

        Stages run in order, but TTS for sentence *n* overlaps with LLM
        generation of sentence *n+1* because :func:`sentence_chunks` consumes
        the token stream lazily.

        Args:
            utterance: The captured user speech.

        Returns:
            The turn's :class:`TurnLatency`, already handed to the recorder.
        """
        self._turn_id += 1
        latency = TurnLatency(
            turn_id=self._turn_id, audio_duration_s=utterance.duration_s
        )
        timings: dict[str, float] = {}
        # Everything is measured from the moment the user stopped talking; time
        # spent waiting for the VAD tail is a fixed cost, not a pipeline cost.
        turn_start = utterance.ended_at

        try:
            with stage_timer(timings, "stt"):
                transcript = await self.stages.stt.transcribe(utterance)
            latency.stt_s = timings["stt"]

            if transcript.is_empty():
                log.debug("turn %d: empty transcript, skipping", self._turn_id)
                latency.turn_total_s = time.perf_counter() - turn_start
                self.recorder.record(latency)
                return latency

            log.info("turn %d user: %s", self._turn_id, transcript.text)
            await self._speak_reply(transcript, latency, turn_start)

        except NotImplementedError as exc:
            # Expected while the project is a scaffold. Recorded rather than
            # swallowed so `pytest -k latency` still exercises the accounting.
            latency.stage_errors["pipeline"] = repr(exc)
            raise
        finally:
            latency.turn_total_s = time.perf_counter() - turn_start
            self.recorder.record(latency)

        return latency

    async def _speak_reply(
        self, transcript: Transcript, latency: TurnLatency, turn_start: float
    ) -> None:
        """Generate, synthesise, animate and broadcast a reply.

        Args:
            transcript: The user's utterance.
            latency: Record to fill in as stages complete.
            turn_start: ``perf_counter`` reference for end-to-end timings.
        """
        build_conversation(transcript, history=self.conversation)
        await self.stages.broadcaster.broadcast(
            {"type": "reply_start", "text": transcript.text}
        )

        llm_start = time.perf_counter()
        reply_parts: list[str] = []
        elapsed_audio = 0.0

        tokens = self._timed_tokens(latency, llm_start)
        async for sentence in sentence_chunks(tokens):
            reply_parts.append(sentence)
            log.debug("turn %d chunk: %s", latency.turn_id, sentence)
            elapsed_audio = await self._speak_sentence(
                sentence, latency, turn_start, elapsed_audio
            )

        latency.llm_total_s = time.perf_counter() - llm_start
        reply = " ".join(reply_parts).strip()
        if reply:
            self.conversation.add_assistant(reply)
            log.info("turn %d thozhan: %s", latency.turn_id, reply)

        await self.stages.broadcaster.broadcast({"type": "reply_end"})

    async def _timed_tokens(
        self, latency: TurnLatency, llm_start: float
    ) -> AsyncIterator[str]:
        """Pass a token stream through, recording time-to-first-token.

        Args:
            latency: Record to write ``llm_ttft_s`` into.
            llm_start: ``perf_counter`` value from just before generation began.

        Yields:
            Tokens, unchanged.
        """
        first = True
        async for token in self.stages.llm.stream(self.conversation):
            if first:
                latency.llm_ttft_s = time.perf_counter() - llm_start
                first = False
            yield token

    async def _speak_sentence(
        self,
        sentence: str,
        latency: TurnLatency,
        turn_start: float,
        elapsed_audio: float,
    ) -> float:
        """Synthesise one sentence and stream its audio and visemes out.

        Args:
            sentence: Text to speak.
            latency: Record to accumulate TTS and viseme timings into.
            turn_start: ``perf_counter`` reference for end-to-end timings.
            elapsed_audio: Seconds of reply audio already emitted, used to
                offset viseme timestamps so the browser sees one continuous
                timeline across chunks.

        Returns:
            The updated ``elapsed_audio``.
        """
        tts_start = time.perf_counter()
        first_chunk = True

        async for clip in self.stages.tts.stream(sentence):
            if first_chunk:
                latency.tts_first_chunk_s = time.perf_counter() - tts_start
                if latency.time_to_first_audio_s == 0.0:
                    latency.time_to_first_audio_s = time.perf_counter() - turn_start
                first_chunk = False

            viseme_start = time.perf_counter()
            frames = await asyncio.to_thread(
                self.stages.visemes.extract, clip, DEFAULT_FPS
            )
            latency.viseme_total_s += time.perf_counter() - viseme_start

            await self._emit(clip, frames, elapsed_audio, latency.chunks)
            elapsed_audio += clip.duration_s
            latency.chunks += 1

        latency.tts_total_s += time.perf_counter() - tts_start
        return elapsed_audio

    async def _emit(
        self,
        clip: AudioClip,
        frames: list[VisemeFrame],
        offset_s: float,
        index: int,
    ) -> None:
        """Send one audio chunk and its visemes to the browser.

        Args:
            clip: Audio chunk.
            frames: Viseme frames for that chunk, timestamped from 0.
            offset_s: Seconds of reply audio already emitted.
            index: Chunk index within the reply.
        """
        shifted = [
            VisemeFrame(t=f.t + offset_s, weights=f.weights, phoneme=f.phoneme)
            for f in frames
        ]
        await self.stages.broadcaster.send_frames(shifted, index=index)
        await self.stages.broadcaster.send_audio(clip)


def build_default_pipeline(config: Config) -> Pipeline:
    """Construct a pipeline from the concrete backends.

    Args:
        config: Process configuration.

    Returns:
        An unloaded :class:`Pipeline`. Call :meth:`Pipeline.run` to start.
    """
    from thozhan.llm import LlamaCppLLM
    from thozhan.stt import MicrophoneSource, WhisperCppSTT
    from thozhan.tts import XttsV2TTS
    from thozhan.visemes import AlignedVisemeExtractor

    device = config.device if config.device != "auto" else config.resolved_device()
    return Pipeline(
        config=config,
        stages=Stages(
            stt=WhisperCppSTT(config.stt, device=device),
            llm=LlamaCppLLM(config.llm, device=device),
            tts=XttsV2TTS(config.tts, device=device),
            visemes=AlignedVisemeExtractor(language=config.tts.language),
            broadcaster=VisemeBroadcaster(config.server),
        ),
        source=MicrophoneSource(config.audio),
    )


def main() -> None:
    """Entry point: ``python -m thozhan.pipeline``."""
    config = Config.from_env()
    logging.basicConfig(
        level=config.log_level,
        format="%(asctime)s %(levelname)-5s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    pipeline = build_default_pipeline(config)
    try:
        asyncio.run(pipeline.run())
    except KeyboardInterrupt:
        log.info("shutting down")
    finally:
        stats = pipeline.recorder.percentiles()
        if stats["n"]:
            log.info(
                "time to first audio: p50=%.0fms p90=%.0fms over %d turns",
                stats["p50"] * 1000,
                stats["p90"] * 1000,
                int(stats["n"]),
            )


if __name__ == "__main__":
    main()
