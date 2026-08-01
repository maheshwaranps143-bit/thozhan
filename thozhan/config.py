"""Process-wide configuration, read from the environment / a .env file.

Nothing in this module touches a model. It only resolves paths and validates
that the numbers make sense, so that a misconfigured run fails at startup
rather than three stages deep.

Load order (later wins):

    1. defaults defined here
    2. values in ``.env`` (see ``.env.example``)
    3. real environment variables

Usage::

    from thozhan.config import Config

    cfg = Config.from_env()
    cfg.validate_paths()   # raises FileNotFoundError if a model is missing
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, Mapping

try:  # python-dotenv is optional; the assistant still runs on plain env vars.
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - exercised only without the extra
    load_dotenv = None  # type: ignore[assignment]


Device = Literal["cuda", "cpu", "auto"]
"""Where the heavy models should run. ``auto`` resolves at load time."""

PROJECT_ROOT = Path(__file__).resolve().parent.parent
"""Repository root, used to resolve relative model paths from ``.env``."""


class ConfigError(ValueError):
    """Raised when the environment describes a configuration we cannot honour."""


def _env_str(env: Mapping[str, str], key: str, default: str) -> str:
    value = env.get(key)
    return default if value is None or value.strip() == "" else value.strip()


def _env_int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = _env_str(env, key, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be an integer, got {raw!r}") from exc


def _env_float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = _env_str(env, key, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be a float, got {raw!r}") from exc


def _env_bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = _env_str(env, key, "true" if default else "false").lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{key} must be a boolean-ish string, got {raw!r}")


def _env_path(env: Mapping[str, str], key: str, default: str) -> Path:
    """Resolve a path from the environment, relative to the repository root."""
    raw = Path(_env_str(env, key, default)).expanduser()
    return raw if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()


def _env_choice(
    env: Mapping[str, str], key: str, default: str, allowed: tuple[str, ...]
) -> Any:
    """Read one of a fixed set of string values.

    Args:
        env: Environment mapping.
        key: Variable name.
        default: Value when unset.
        allowed: Permitted values.

    Returns:
        The chosen value.

    Raises:
        ConfigError: When the value is not in ``allowed``.
    """
    value = _env_str(env, key, default)
    if value not in allowed:
        raise ConfigError(f"{key} must be one of {list(allowed)}, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class STTConfig:
    """Whisper.cpp settings.

    Attributes:
        model_path: GGML/GGUF Whisper weights. ``large-v3`` is the quality
            target on the 4070; ``small`` is the fallback for cheap hardware.
        language_hint: BCP-47-ish hint passed to Whisper. Tanglish utterances
            are majority-Tamil with English content words, so ``ta`` usually
            beats ``en``, and ``auto`` flip-flops mid-conversation. Measure
            before changing this.
        beam_size: Whisper beam search width. 1 is greedy and noticeably faster.
        translate: Whisper's built-in translate-to-English mode. Must stay
            False — translating destroys the code-mixing we want to preserve.
        n_threads: CPU threads for whisper.cpp. Ignored on CUDA builds.
    """

    model_path: Path
    language_hint: str = "ta"
    beam_size: int = 1
    translate: bool = False
    n_threads: int = 8


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """llama.cpp settings for the Llama 3.1 8B chat model.

    Attributes:
        model_path: Path to the GGUF file.
        n_ctx: Context window in tokens. 8192 fits comfortably in 12 GB VRAM
            alongside Whisper and XTTS.
        n_gpu_layers: Layers offloaded to the GPU. ``-1`` means "all".
        max_tokens: Hard cap on a single reply. Spoken replies should be short;
            long ones wreck the end-to-end latency budget.
        temperature: Sampling temperature.
        top_p: Nucleus sampling cutoff.
        system_prompt_path: Text file holding the Tanglish persona prompt.
    """

    model_path: Path
    n_ctx: int = 8192
    n_gpu_layers: int = -1
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    system_prompt_path: Path | None = None


@dataclass(frozen=True, slots=True)
class TTSConfig:
    """XTTS-v2 settings.

    Attributes:
        model_dir: Directory holding the XTTS-v2 checkpoint and config.
        speaker_wav: Reference clip for voice cloning, 6-10s of clean speech.
        language: XTTS language code. XTTS-v2 has no Tanglish setting; see
            ``thozhan.tts`` for how mixed-script text is handled.
        sample_rate: Output sample rate in Hz. XTTS-v2 natively emits 24000.
        stream_chunk_size: Tokens per streamed audio chunk. Smaller means
            lower time-to-first-audio and more per-chunk overhead.
    """

    model_dir: Path
    speaker_wav: Path
    language: str = "ta"
    sample_rate: int = 24_000
    stream_chunk_size: int = 20


@dataclass(frozen=True, slots=True)
class AudioConfig:
    """Microphone capture settings.

    Attributes:
        sample_rate: Capture rate in Hz. Whisper expects 16 kHz mono; anything
            else has to be resampled before the STT stage.
        frame_ms: Frame size handed to the VAD. webrtcvad accepts 10/20/30 ms.
        channels: Capture channels. Whisper wants mono.
        input_device: Index or substring of the input device, or None for the
            system default.
        vad_aggressiveness: webrtcvad mode, 0 (permissive) to 3 (aggressive).
        silence_ms: Trailing silence that ends an utterance.
        max_utterance_ms: Hard cap so a noisy room cannot hang the pipeline.
    """

    sample_rate: int = 16_000
    frame_ms: int = 30
    channels: int = 1
    input_device: str | None = None
    vad_aggressiveness: int = 2
    silence_ms: int = 700
    max_utterance_ms: int = 20_000

    @property
    def frame_samples(self) -> int:
        """Samples per VAD frame."""
        return int(self.sample_rate * self.frame_ms / 1000)


@dataclass(frozen=True, slots=True)
class ServerConfig:
    """Websocket server that feeds visemes to the browser avatar.

    Attributes:
        host: Bind address. Keep it on loopback unless you mean to expose it.
        port: Websocket port. ``web/main.js`` defaults to the same value.
        send_audio: Whether to push synthesised audio to the browser as well.
            When False, audio plays on the host and only visemes cross the wire.
    """

    host: str = "127.0.0.1"
    port: int = 8765
    send_audio: bool = True


@dataclass(frozen=True, slots=True)
class StreamingConfig:
    """Streaming transcription settings.

    Attributes:
        enabled: Whether to decode continuously during speech instead of once
            at the end. Costs redundant GPU work; buys most of the STT latency.
        agreement_n: How many consecutive hypotheses must agree before a word is
            committed. See :class:`thozhan.streaming.LocalAgreementPolicy`.
        min_decode_s: Minimum audio to accumulate between decoder runs.
        keep_context_s: Audio retained behind the commit point when trimming.
        timing_tolerance_s: Start-time slack when comparing hypotheses.
    """

    enabled: bool = True
    agreement_n: int = 2
    min_decode_s: float = 0.8
    keep_context_s: float = 1.5
    timing_tolerance_s: float = 0.25


@dataclass(frozen=True, slots=True)
class TurnDetectConfig:
    """Endpointing settings.

    Attributes:
        mode: ``silence`` for the fixed-timer baseline, ``heuristic`` for the
            Tanglish-aware scorer, ``model`` for a trained classifier.
        threshold: Completion probability at which the turn ends.
        min_silence_ms: Floor below which no turn ends, whatever the words say.
        max_silence_ms: Ceiling above which every turn ends.
        model_path: ONNX classifier, for ``mode="model"``.
    """

    mode: Literal["silence", "heuristic", "model"] = "heuristic"
    threshold: float = 0.5
    min_silence_ms: float = 120.0
    max_silence_ms: float = 900.0
    model_path: Path | None = None


@dataclass(frozen=True, slots=True)
class CodeMixConfig:
    """Code-mix measurement and control.

    Attributes:
        control_enabled: Whether to apply logit biasing during generation.
        target_tamil_ratio: Desired Tamil share of language-tagged tokens.
        gain: Proportional gain of the controller.
        max_bias: Clamp on the logit bias.
        log_profile: Whether to record the CMI of every reply. Cheap, and the
            only way to notice the model drifting to English over a session.
    """

    control_enabled: bool = False
    target_tamil_ratio: float = 0.65
    gain: float = 4.0
    max_bias: float = 2.5
    log_profile: bool = True


@dataclass(frozen=True, slots=True)
class SpeculativeConfig:
    """Speculative execution settings.

    Attributes:
        prefill_enabled: Start prefilling the LLM prompt on a partial transcript
            before the user finishes, discarding if the transcript revises.
            Trades idle GPU time for latency.
        prefill_min_words: Committed words required before speculating. Too few
            and every turn wastes a prefill on a revision.
        draft_model_path: Small model for speculative decoding, e.g. Llama 3.2
            1B against the 8B target.
        draft_tokens: Tokens the draft model proposes per verification step.
    """

    prefill_enabled: bool = False
    prefill_min_words: int = 4
    draft_model_path: Path | None = None
    draft_tokens: int = 5


@dataclass(frozen=True, slots=True)
class MemoryConfig:
    """Persistent memory settings.

    Attributes:
        enabled: Whether to remember anything across sessions.
        path: SQLite database file.
        context_chars: Budget for the memory block injected into the prompt.
        prune_after_days: Age at which episodes are deleted. Facts are kept.
    """

    enabled: bool = False
    path: Path = PROJECT_ROOT / "data" / "memory.db"
    context_chars: int = 800
    prune_after_days: float = 365.0


@dataclass(frozen=True, slots=True)
class ToolsConfig:
    """Tool calling settings.

    Attributes:
        enabled: Whether the model may call tools at all.
        max_risk: Highest risk level permitted — 0 read-only, 1 guarded,
            2 dangerous. See :class:`thozhan.tools.Risk`.
        allowlist_path: File of permitted tool names, one per line.
    """

    enabled: bool = False
    max_risk: int = 0
    allowlist_path: Path | None = None


@dataclass(frozen=True, slots=True)
class BargeInConfig:
    """Interruption handling.

    Attributes:
        enabled: Whether the user may interrupt a reply. Requires either
            headphones or working echo cancellation — on open speakers without
            AEC the assistant interrupts itself.
        echo_cancellation: ``none`` or ``speex``.
        min_speech_ms: Sustained speech required to count as an interruption.
        energy_ratio: How much louder than playback the microphone must be.
    """

    enabled: bool = False
    echo_cancellation: Literal["none", "speex"] = "none"
    min_speech_ms: float = 320.0
    energy_ratio: float = 2.0


@dataclass(frozen=True, slots=True)
class Config:
    """Top-level configuration object passed to every stage."""

    stt: STTConfig
    llm: LLMConfig
    tts: TTSConfig
    audio: AudioConfig = field(default_factory=AudioConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    turn_detect: TurnDetectConfig = field(default_factory=TurnDetectConfig)
    codemix: CodeMixConfig = field(default_factory=CodeMixConfig)
    speculative: SpeculativeConfig = field(default_factory=SpeculativeConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    barge_in: BargeInConfig = field(default_factory=BargeInConfig)
    device: Device = "auto"
    log_level: str = "INFO"
    latency_log_path: Path | None = None

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        dotenv_path: str | Path | None = None,
    ) -> "Config":
        """Build a Config from environment variables.

        Args:
            env: Mapping to read from. Defaults to ``os.environ``. Passing an
                explicit dict is how the tests avoid touching the real process
                environment.
            dotenv_path: ``.env`` file to load first. Defaults to ``.env`` at
                the repository root. Ignored when ``env`` is supplied, and
                skipped silently when python-dotenv is not installed.

        Returns:
            A fully populated Config. No filesystem checks are performed here —
            call :meth:`validate_paths` for that.

        Raises:
            ConfigError: If a variable is present but cannot be parsed.
        """
        if env is None:
            if load_dotenv is not None:
                load_dotenv(dotenv_path or PROJECT_ROOT / ".env", override=False)
            env = os.environ

        device = _env_str(env, "THOZHAN_DEVICE", "auto")
        if device not in ("cuda", "cpu", "auto"):
            raise ConfigError(f"THOZHAN_DEVICE must be cuda|cpu|auto, got {device!r}")

        latency_log = _env_str(env, "THOZHAN_LATENCY_LOG", "")

        return cls(
            stt=STTConfig(
                model_path=_env_path(
                    env, "WHISPER_MODEL_PATH", "models/whisper/ggml-large-v3.bin"
                ),
                language_hint=_env_str(env, "THOZHAN_LANGUAGE_HINT", "ta"),
                beam_size=_env_int(env, "WHISPER_BEAM_SIZE", 1),
                translate=_env_bool(env, "WHISPER_TRANSLATE", False),
                n_threads=_env_int(env, "WHISPER_N_THREADS", 8),
            ),
            llm=LLMConfig(
                model_path=_env_path(
                    env,
                    "LLAMA_MODEL_PATH",
                    "models/llm/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
                ),
                n_ctx=_env_int(env, "LLAMA_N_CTX", 8192),
                n_gpu_layers=_env_int(env, "LLAMA_N_GPU_LAYERS", -1),
                max_tokens=_env_int(env, "LLAMA_MAX_TOKENS", 256),
                temperature=_env_float(env, "LLAMA_TEMPERATURE", 0.7),
                top_p=_env_float(env, "LLAMA_TOP_P", 0.9),
                system_prompt_path=_env_path(
                    env, "THOZHAN_SYSTEM_PROMPT", "prompts/system_tanglish.txt"
                ),
            ),
            tts=TTSConfig(
                model_dir=_env_path(env, "XTTS_MODEL_DIR", "models/xtts_v2"),
                speaker_wav=_env_path(
                    env, "XTTS_SPEAKER_WAV", "models/xtts_v2/speaker.wav"
                ),
                language=_env_str(env, "XTTS_LANGUAGE", "ta"),
                sample_rate=_env_int(env, "XTTS_SAMPLE_RATE", 24_000),
                stream_chunk_size=_env_int(env, "XTTS_STREAM_CHUNK_SIZE", 20),
            ),
            audio=AudioConfig(
                sample_rate=_env_int(env, "AUDIO_SAMPLE_RATE", 16_000),
                frame_ms=_env_int(env, "AUDIO_FRAME_MS", 30),
                channels=_env_int(env, "AUDIO_CHANNELS", 1),
                input_device=_env_str(env, "AUDIO_INPUT_DEVICE", "") or None,
                vad_aggressiveness=_env_int(env, "AUDIO_VAD_AGGRESSIVENESS", 2),
                silence_ms=_env_int(env, "AUDIO_SILENCE_MS", 700),
                max_utterance_ms=_env_int(env, "AUDIO_MAX_UTTERANCE_MS", 20_000),
            ),
            server=ServerConfig(
                host=_env_str(env, "WS_HOST", "127.0.0.1"),
                port=_env_int(env, "WS_PORT", 8765),
                send_audio=_env_bool(env, "WS_SEND_AUDIO", True),
            ),
            streaming=StreamingConfig(
                enabled=_env_bool(env, "STREAMING_ENABLED", True),
                agreement_n=_env_int(env, "STREAMING_AGREEMENT_N", 2),
                min_decode_s=_env_float(env, "STREAMING_MIN_DECODE_S", 0.8),
                keep_context_s=_env_float(env, "STREAMING_KEEP_CONTEXT_S", 1.5),
                timing_tolerance_s=_env_float(env, "STREAMING_TIMING_TOLERANCE_S", 0.25),
            ),
            turn_detect=TurnDetectConfig(
                mode=_env_choice(
                    env, "TURN_DETECT_MODE", "heuristic", ("silence", "heuristic", "model")
                ),
                threshold=_env_float(env, "TURN_DETECT_THRESHOLD", 0.5),
                min_silence_ms=_env_float(env, "TURN_DETECT_MIN_SILENCE_MS", 120.0),
                max_silence_ms=_env_float(env, "TURN_DETECT_MAX_SILENCE_MS", 900.0),
                model_path=(
                    _env_path(env, "TURN_DETECT_MODEL", "models/turn/smart_turn_v2.onnx")
                    if _env_str(env, "TURN_DETECT_MODE", "heuristic") == "model"
                    else None
                ),
            ),
            codemix=CodeMixConfig(
                control_enabled=_env_bool(env, "CODEMIX_CONTROL", False),
                target_tamil_ratio=_env_float(env, "CODEMIX_TARGET_TAMIL_RATIO", 0.65),
                gain=_env_float(env, "CODEMIX_GAIN", 4.0),
                max_bias=_env_float(env, "CODEMIX_MAX_BIAS", 2.5),
                log_profile=_env_bool(env, "CODEMIX_LOG_PROFILE", True),
            ),
            speculative=SpeculativeConfig(
                prefill_enabled=_env_bool(env, "SPECULATIVE_PREFILL", False),
                prefill_min_words=_env_int(env, "SPECULATIVE_PREFILL_MIN_WORDS", 4),
                draft_model_path=(
                    _env_path(env, "LLAMA_DRAFT_MODEL_PATH", "")
                    if _env_str(env, "LLAMA_DRAFT_MODEL_PATH", "")
                    else None
                ),
                draft_tokens=_env_int(env, "LLAMA_DRAFT_TOKENS", 5),
            ),
            memory=MemoryConfig(
                enabled=_env_bool(env, "MEMORY_ENABLED", False),
                path=_env_path(env, "MEMORY_PATH", "data/memory.db"),
                context_chars=_env_int(env, "MEMORY_CONTEXT_CHARS", 800),
                prune_after_days=_env_float(env, "MEMORY_PRUNE_AFTER_DAYS", 365.0),
            ),
            tools=ToolsConfig(
                enabled=_env_bool(env, "TOOLS_ENABLED", False),
                max_risk=_env_int(env, "TOOLS_MAX_RISK", 0),
                allowlist_path=(
                    _env_path(env, "TOOLS_ALLOWLIST", "")
                    if _env_str(env, "TOOLS_ALLOWLIST", "")
                    else None
                ),
            ),
            barge_in=BargeInConfig(
                enabled=_env_bool(env, "BARGE_IN_ENABLED", False),
                echo_cancellation=_env_choice(
                    env, "ECHO_CANCELLATION", "none", ("none", "speex")
                ),
                min_speech_ms=_env_float(env, "BARGE_IN_MIN_SPEECH_MS", 320.0),
                energy_ratio=_env_float(env, "BARGE_IN_ENERGY_RATIO", 2.0),
            ),
            device=device,  # type: ignore[arg-type]
            log_level=_env_str(env, "THOZHAN_LOG_LEVEL", "INFO").upper(),
            latency_log_path=Path(latency_log) if latency_log else None,
        )

    def __post_init__(self) -> None:
        if self.audio.frame_ms not in (10, 20, 30):
            raise ConfigError(
                f"AUDIO_FRAME_MS must be 10, 20 or 30 (webrtcvad limitation), "
                f"got {self.audio.frame_ms}"
            )
        if not 0 <= self.audio.vad_aggressiveness <= 3:
            raise ConfigError(
                f"AUDIO_VAD_AGGRESSIVENESS must be 0-3, "
                f"got {self.audio.vad_aggressiveness}"
            )
        if self.audio.channels != 1:
            raise ConfigError(
                "Whisper expects mono input; AUDIO_CHANNELS must be 1 until a "
                "downmix step exists in thozhan.stt"
            )
        if self.stt.translate:
            raise ConfigError(
                "WHISPER_TRANSLATE=true collapses Tanglish into English and "
                "defeats the purpose of this project"
            )
        if self.streaming.agreement_n < 2:
            raise ConfigError(
                f"STREAMING_AGREEMENT_N must be at least 2; {self.streaming.agreement_n} "
                "commits every hypothesis immediately, which is batch decoding"
            )
        if not 0.0 <= self.codemix.target_tamil_ratio <= 1.0:
            raise ConfigError(
                f"CODEMIX_TARGET_TAMIL_RATIO must be in [0, 1], "
                f"got {self.codemix.target_tamil_ratio}"
            )
        if not 0.0 < self.turn_detect.threshold < 1.0:
            raise ConfigError(
                f"TURN_DETECT_THRESHOLD must be strictly between 0 and 1, "
                f"got {self.turn_detect.threshold}"
            )
        if self.turn_detect.min_silence_ms >= self.turn_detect.max_silence_ms:
            raise ConfigError(
                "TURN_DETECT_MIN_SILENCE_MS must be below TURN_DETECT_MAX_SILENCE_MS"
            )
        if not 0 <= self.tools.max_risk <= 2:
            raise ConfigError(f"TOOLS_MAX_RISK must be 0-2, got {self.tools.max_risk}")
        if self.barge_in.enabled and self.barge_in.echo_cancellation == "none":
            # Not fatal — headphones make this correct — but silently shipping a
            # feedback loop is worse than a warning nobody reads.
            import warnings

            warnings.warn(
                "BARGE_IN_ENABLED=true with ECHO_CANCELLATION=none. This is only "
                "safe on headphones; on open speakers the assistant will hear "
                "itself and interrupt its own reply.",
                stacklevel=2,
            )

    def validate_paths(self) -> None:
        """Check that every configured model artefact actually exists.

        Call this once at startup, before any model is loaded, so a missing
        download surfaces as one clear error instead of a stack trace from
        inside a native library.

        Raises:
            FileNotFoundError: Listing every missing path at once.
        """
        missing: list[str] = []
        if not self.stt.model_path.is_file():
            missing.append(f"whisper model: {self.stt.model_path}")
        if not self.llm.model_path.is_file():
            missing.append(f"llama gguf: {self.llm.model_path}")
        if not self.tts.model_dir.is_dir():
            missing.append(f"xtts model dir: {self.tts.model_dir}")
        if not self.tts.speaker_wav.is_file():
            missing.append(f"xtts speaker reference: {self.tts.speaker_wav}")

        if missing:
            raise FileNotFoundError(
                "Missing model files:\n  "
                + "\n  ".join(missing)
                + "\n\nRun scripts/download_models.sh, or point the matching "
                "variables in .env at existing copies."
            )

    def resolved_device(self) -> Literal["cuda", "cpu"]:
        """Resolve ``device='auto'`` to a concrete backend.

        Returns:
            ``"cuda"`` when a usable GPU is present, otherwise ``"cpu"``.

        Raises:
            NotImplementedError: Always, for now.
        """
        if self.device != "auto":
            return self.device  # type: ignore[return-value]
        # TODO: probe for CUDA without importing torch at config time — torch
        # import costs ~2s and config is loaded by the tests. Reading
        # nvidia-smi or ctypes-loading libcuda is probably enough.
        raise NotImplementedError("CUDA auto-detection is not implemented yet")

    def as_dict(self) -> dict[str, Any]:
        """Flatten to a JSON-friendly dict, for logging a run's provenance."""

        def _flatten(obj: Any) -> Any:
            if hasattr(obj, "__dataclass_fields__"):
                return {f.name: _flatten(getattr(obj, f.name)) for f in fields(obj)}
            if isinstance(obj, Path):
                return str(obj)
            return obj

        return _flatten(self)  # type: ignore[return-value]
