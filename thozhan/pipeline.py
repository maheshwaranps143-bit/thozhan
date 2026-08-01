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
Everything after that overlaps with playback, which is why the LLM streams into
chunks and TTS streams into audio.

The original budget, with a fixed 700 ms VAD tail:

    VAD tail (fixed)          ~700 ms
    Whisper large-v3          ~300 ms
    Llama TTFT                ~150 ms
    First sentence            ~400 ms
    XTTS first chunk          ~400 ms
    Visemes                    ~50 ms
    ------------------------------------
    time to first audio      ~2000 ms

Three changes attack that, and all three are wired up here:

* **Semantic endpointing** (:mod:`thozhan.turn_detect`) replaces the fixed tail
  with a decision based on what was said. A finished clause can close in 150 ms
  instead of 700.
* **Streaming STT** (:mod:`thozhan.streaming`) decodes while the user is still
  talking, so the STT stage is nearly finished by the time the turn ends.
* **Clause chunking** (:func:`thozhan.llm.clause_chunks`) starts synthesis at the
  first clause instead of the first sentence.

Target after all three: roughly 700 ms. Still unmeasured — that is what
:class:`TurnLatency` and :mod:`bench.harness` exist to find out.

Barge-in
--------
:meth:`Pipeline.handle_turn` runs the reply as a cancellable task, so an
interruption can stop generation, synthesis and playback mid-flight. This is
off by default: without echo cancellation the assistant hears its own output and
interrupts itself. See :mod:`thozhan.aec`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator

from thozhan.aec import ConversationController, ConversationState
from thozhan.codemix import CodeMixProfile, LogitBiasController
from thozhan.config import Config
from thozhan.llm import (
    Conversation,
    LanguageModel,
    build_conversation,
    chunker,
    load_system_prompt,
)
from thozhan.memory import MemoryStore
from thozhan.stt import AudioSource, SpeechToText, Transcript, Utterance
from thozhan.tools import ToolRegistry
from thozhan.tts import AudioClip, TextToSpeech
from thozhan.turn_detect import (
    HeuristicTurnDetector,
    SilenceTurnDetector,
    SmartTurnDetector,
    TurnDetector,
)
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
        endpoint_saved_s: Time saved versus the fixed-silence baseline. Positive
            means semantic endpointing closed the turn early.
        stt_s: Decode time. With streaming enabled this covers only the final
            decode, because everything before it overlapped with speech.
        stt_streamed_s: Decode time that happened during speech and therefore
            cost the user nothing. Reported separately so the streaming win is
            visible rather than hidden inside a smaller ``stt_s``.
        llm_ttft_s: Prompt submission to first token.
        llm_total_s: Until the token stream ended.
        prefill_s: Speculative prefill time, when used.
        prefill_wasted: Whether the speculative prefill was discarded because
            the transcript revised.
        tts_first_chunk_s: First chunk ready, from first chunk of text ready.
        tts_total_s: Total time inside synthesis.
        viseme_total_s: Total time extracting visemes.
        time_to_first_audio_s: Utterance end to first audio chunk. **The metric.**
        turn_total_s: Utterance end to the last chunk sent.
        chunks: Audio chunks the reply produced.
        interrupted: Whether the user barged in.
        reply_cmi: Code-mix index of the reply, when measured. Tracks the model
            drifting towards English over a session.
        stage_errors: Stage name to exception repr, for turns that failed
            partway. A turn with entries here has meaningless downstream timings.
    """

    turn_id: int
    audio_duration_s: float = 0.0
    endpoint_saved_s: float = 0.0
    stt_s: float = 0.0
    stt_streamed_s: float = 0.0
    llm_ttft_s: float = 0.0
    llm_total_s: float = 0.0
    prefill_s: float = 0.0
    prefill_wasted: bool = False
    tts_first_chunk_s: float = 0.0
    tts_total_s: float = 0.0
    viseme_total_s: float = 0.0
    time_to_first_audio_s: float = 0.0
    turn_total_s: float = 0.0
    chunks: int = 0
    interrupted: bool = False
    reply_cmi: float | None = None
    stage_errors: dict[str, str] = field(default_factory=dict)

    def real_time_factor(self) -> float:
        """Turn time divided by audio duration. Below 1.0 beats the speaker."""
        if self.audio_duration_s == 0:
            return 0.0
        return self.turn_total_s / self.audio_duration_s

    def summary(self) -> str:
        """One-line, log-friendly rendering."""
        parts = [
            f"turn={self.turn_id}",
            f"audio={self.audio_duration_s * 1000:.0f}ms",
        ]
        if self.endpoint_saved_s:
            parts.append(f"saved={self.endpoint_saved_s * 1000:.0f}ms")
        parts.extend(
            [
                f"stt={self.stt_s * 1000:.0f}ms",
                f"ttft={self.llm_ttft_s * 1000:.0f}ms",
                f"llm={self.llm_total_s * 1000:.0f}ms",
                f"tts1={self.tts_first_chunk_s * 1000:.0f}ms",
                f"viseme={self.viseme_total_s * 1000:.0f}ms",
                f"→ first_audio={self.time_to_first_audio_s * 1000:.0f}ms",
                f"total={self.turn_total_s * 1000:.0f}ms",
            ]
        )
        if self.interrupted:
            parts.append("[interrupted]")
        if self.reply_cmi is not None:
            parts.append(f"cmi={self.reply_cmi:.0f}")
        return " ".join(parts)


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
    """The swappable components, bundled so tests can replace all of them.

    Attributes:
        stt: Transcription backend.
        llm: Generation backend.
        tts: Synthesis backend.
        visemes: Viseme extractor.
        broadcaster: Websocket sink for the avatar.
        turn_detector: Endpointing. None falls back to the source's own VAD.
        memory: Persistent memory. None disables recall and storage.
        tools: Tool registry. None disables tool calling.
        codemix: Code-mix controller. None disables steering.
    """

    stt: SpeechToText
    llm: LanguageModel
    tts: TextToSpeech
    visemes: VisemeExtractor
    broadcaster: VisemeBroadcaster
    turn_detector: TurnDetector | None = None
    memory: MemoryStore | None = None
    tools: ToolRegistry | None = None
    codemix: LogitBiasController | None = None


class Pipeline:
    """Runs the conversation loop: listen, think, speak, animate.

    Each turn's reply runs as a cancellable :class:`asyncio.Task`, so barge-in
    can stop it mid-sentence. Without barge-in enabled the loop is effectively
    sequential, which is the safe default.
    """

    def __init__(
        self,
        config: Config,
        stages: Stages,
        source: AudioSource,
        recorder: LatencyRecorder | None = None,
        controller: ConversationController | None = None,
    ) -> None:
        """Wire the pipeline together.

        Args:
            config: Process configuration.
            stages: Model backends and sinks.
            source: Where utterances come from.
            recorder: Latency sink. One is created from
                ``config.latency_log_path`` if not supplied.
            controller: Conversation state and barge-in. One is built from
                ``config.barge_in`` if not supplied.
        """
        self.config = config
        self.stages = stages
        self.source = source
        self.recorder = recorder or LatencyRecorder(config.latency_log_path)
        self.controller = controller or ConversationController(
            allow_barge_in=config.barge_in.enabled
        )
        self.conversation = Conversation(system_prompt=load_system_prompt(config.llm))
        self.session_id = uuid.uuid4().hex[:12]
        self._chunk = chunker("clause" if config.streaming.enabled else "sentence")
        self._turn_id = 0
        self._reply_task: asyncio.Task[None] | None = None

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
        if self.stages.memory is not None:
            self.stages.memory.open()
        log.info("models loaded in %.1fs", time.perf_counter() - start)

    async def aclose(self) -> None:
        """Release devices and free model memory. Safe to call twice."""
        await self.cancel_reply()
        await self.source.aclose()
        await self.stages.broadcaster.stop()
        if self.stages.memory is not None:
            self.stages.memory.close()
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

    async def cancel_reply(self) -> bool:
        """Stop the in-flight reply, if there is one.

        Args:
            None.

        Returns:
            True when a reply was actually cancelled.
        """
        task = self._reply_task
        if task is None or task.done():
            return False

        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

        await self.stages.broadcaster.broadcast({"type": "reply_cancelled"})
        self.controller.transition(ConversationState.LISTENING)
        log.info("reply cancelled")
        return True

    async def handle_turn(self, utterance: Utterance) -> TurnLatency:
        """Run one full turn and return its timings.

        Stages run in order, but TTS for chunk *n* overlaps with LLM generation
        of chunk *n+1* because the chunker consumes the token stream lazily.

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
        # Everything is measured from the moment the user stopped talking. Time
        # spent waiting for the endpointer is a separate line item, because
        # shrinking it is a distinct piece of work from speeding up the stages.
        turn_start = utterance.ended_at

        self.controller.transition(ConversationState.THINKING)

        try:
            with stage_timer(timings, "stt"):
                transcript = await self.stages.stt.transcribe(utterance)
            latency.stt_s = timings["stt"]

            if transcript.is_empty():
                log.debug("turn %d: empty transcript, skipping", self._turn_id)
                latency.turn_total_s = time.perf_counter() - turn_start
                self.recorder.record(latency)
                self.controller.transition(ConversationState.IDLE)
                return latency

            log.info("turn %d user: %s", self._turn_id, transcript.text)
            self._remember("user", transcript.text)

            self._reply_task = asyncio.create_task(
                self._speak_reply(transcript, latency, turn_start)
            )
            try:
                await self._reply_task
            except asyncio.CancelledError:
                latency.interrupted = True
                log.info("turn %d interrupted", self._turn_id)

        except NotImplementedError as exc:
            # Expected while the project is a scaffold. Recorded rather than
            # swallowed so the accounting stays exercised.
            latency.stage_errors["pipeline"] = repr(exc)
            raise
        finally:
            latency.turn_total_s = time.perf_counter() - turn_start
            self.recorder.record(latency)
            self._reply_task = None
            self.controller.transition(ConversationState.IDLE)

        return latency

    # -- reply -------------------------------------------------------------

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
        self._inject_memory(transcript)

        await self.stages.broadcaster.broadcast(
            {"type": "reply_start", "text": transcript.text}
        )

        if self.stages.codemix is not None:
            self.stages.codemix.reset()

        llm_start = time.perf_counter()
        reply_parts: list[str] = []
        elapsed_audio = 0.0

        tokens = self._timed_tokens(latency, llm_start)
        async for chunk in self._chunk(tokens):
            reply_parts.append(chunk)
            log.debug("turn %d chunk: %s", latency.turn_id, chunk)
            self.controller.transition(ConversationState.SPEAKING)
            elapsed_audio = await self._speak_chunk(
                chunk, latency, turn_start, elapsed_audio
            )

        latency.llm_total_s = time.perf_counter() - llm_start
        reply = " ".join(reply_parts).strip()

        if reply:
            self.conversation.add_assistant(reply)
            self._remember("assistant", reply)
            if self.config.codemix.log_profile:
                latency.reply_cmi = CodeMixProfile.measure(reply).cmi
            log.info("turn %d thozhan: %s", latency.turn_id, reply)

        await self.stages.broadcaster.broadcast({"type": "reply_end"})

    async def _timed_tokens(
        self, latency: TurnLatency, llm_start: float
    ) -> AsyncIterator[str]:
        """Pass a token stream through, recording TTFT and steering code-mix.

        Args:
            latency: Record to write ``llm_ttft_s`` into.
            llm_start: ``perf_counter`` value from just before generation began.

        Yields:
            Tokens, unchanged.
        """
        first = True
        accumulated = ""

        async for token in self.stages.llm.stream(self.conversation):
            if first:
                latency.llm_ttft_s = time.perf_counter() - llm_start
                first = False

            accumulated += token
            if self.stages.codemix is not None:
                # The controller only computes a bias; applying it is the
                # backend's job, inside its sampling loop.
                self.stages.codemix.update(accumulated)

            yield token

    async def _speak_chunk(
        self,
        text: str,
        latency: TurnLatency,
        turn_start: float,
        elapsed_audio: float,
    ) -> float:
        """Synthesise one chunk and stream its audio and visemes out.

        Args:
            text: Text to speak.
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

        async for clip in self.stages.tts.stream(text):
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

    # -- memory ------------------------------------------------------------

    def _remember(self, role: str, text: str) -> None:
        """Store a turn in memory, if memory is enabled.

        Failures are logged and swallowed — a broken memory database must not
        take the conversation down with it.

        Args:
            role: Who spoke.
            text: What was said.
        """
        if self.stages.memory is None:
            return
        try:
            self.stages.memory.remember(self.session_id, role, text)  # type: ignore[arg-type]
        except Exception:  # noqa: BLE001 - memory is best-effort
            log.warning("failed to store memory", exc_info=True)

    def _inject_memory(self, transcript: Transcript) -> None:
        """Prepend relevant memories to the system prompt for this turn.

        Args:
            transcript: The user's utterance, used as the retrieval query.
        """
        if self.stages.memory is None:
            return
        try:
            context = self.stages.memory.context_for(
                transcript.text, max_chars=self.config.memory.context_chars
            )
        except Exception:  # noqa: BLE001 - memory is best-effort
            log.warning("memory recall failed", exc_info=True)
            return

        if context:
            base = load_system_prompt(self.config.llm)
            self.conversation.system_prompt = f"{base}\n\n{context}"


# --------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------


def build_turn_detector(config: Config) -> TurnDetector:
    """Construct the configured endpointer.

    Args:
        config: Process configuration.

    Returns:
        The detector. ``model`` mode returns a :class:`SmartTurnDetector`, which
        falls back to the heuristic until its ONNX model is loaded — so an
        unavailable model degrades rather than crashes.
    """
    mode = config.turn_detect.mode
    if mode == "silence":
        return SilenceTurnDetector(
            silence_ms=config.audio.silence_ms, threshold=config.turn_detect.threshold
        )

    heuristic = HeuristicTurnDetector(
        min_silence_ms=config.turn_detect.min_silence_ms,
        max_silence_ms=config.turn_detect.max_silence_ms,
        threshold=config.turn_detect.threshold,
    )
    if mode == "heuristic":
        return heuristic
    return SmartTurnDetector(
        model_path=config.turn_detect.model_path,
        fallback=heuristic,
        threshold=config.turn_detect.threshold,
    )


def build_default_pipeline(config: Config) -> Pipeline:
    """Construct a pipeline from the concrete backends.

    Args:
        config: Process configuration.

    Returns:
        An unloaded :class:`Pipeline`. Call :meth:`Pipeline.run` to start.
    """
    from thozhan.aec import NullEchoCanceller, SpeexEchoCanceller
    from thozhan.llm import LlamaCppLLM
    from thozhan.stt import MicrophoneSource, WhisperCppSTT
    from thozhan.tools import registry as tool_registry
    from thozhan.tts import XttsV2TTS
    from thozhan.visemes import AlignedVisemeExtractor

    device = config.device if config.device != "auto" else config.resolved_device()

    codemix = (
        LogitBiasController(
            target_tamil_ratio=config.codemix.target_tamil_ratio,
            gain=config.codemix.gain,
            max_bias=config.codemix.max_bias,
        )
        if config.codemix.control_enabled
        else None
    )

    memory = MemoryStore(config.memory.path) if config.memory.enabled else None

    tools = None
    if config.tools.enabled:
        from thozhan.tools import Risk, load_allowlist

        tool_registry.max_risk = Risk(config.tools.max_risk)
        if config.tools.allowlist_path is not None:
            tool_registry.allowlist = load_allowlist(config.tools.allowlist_path)
        tools = tool_registry

    controller = ConversationController(
        allow_barge_in=config.barge_in.enabled,
        canceller=(
            SpeexEchoCanceller(frame_samples=config.audio.frame_samples,
                               sample_rate=config.audio.sample_rate)
            if config.barge_in.echo_cancellation == "speex"
            else NullEchoCanceller()
        ),
    )
    controller.detector.min_speech_ms = config.barge_in.min_speech_ms
    controller.detector.energy_ratio = config.barge_in.energy_ratio

    return Pipeline(
        config=config,
        stages=Stages(
            stt=WhisperCppSTT(config.stt, device=device),
            llm=LlamaCppLLM(
                config.llm,
                device=device,
                draft_model_path=config.speculative.draft_model_path,
                draft_tokens=config.speculative.draft_tokens,
                codemix=codemix,
            ),
            tts=XttsV2TTS(config.tts, device=device),
            visemes=AlignedVisemeExtractor(language=config.tts.language),
            broadcaster=VisemeBroadcaster(config.server),
            turn_detector=build_turn_detector(config),
            memory=memory,
            tools=tools,
            codemix=codemix,
        ),
        source=MicrophoneSource(config.audio),
        controller=controller,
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
