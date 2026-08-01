"""Config parsing and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from thozhan.config import PROJECT_ROOT, Config, ConfigError


def test_defaults_when_env_is_empty() -> None:
    cfg = Config.from_env(env={})
    assert cfg.audio.sample_rate == 16_000
    assert cfg.tts.sample_rate == 24_000
    assert cfg.stt.language_hint == "ta"
    assert cfg.device == "auto"


def test_relative_model_paths_resolve_against_project_root() -> None:
    cfg = Config.from_env(env={"WHISPER_MODEL_PATH": "models/whisper/tiny.bin"})
    assert cfg.stt.model_path == (PROJECT_ROOT / "models/whisper/tiny.bin").resolve()


def test_absolute_model_paths_are_left_alone(tmp_path: Path) -> None:
    target = tmp_path / "ggml-large-v3.bin"
    cfg = Config.from_env(env={"WHISPER_MODEL_PATH": str(target)})
    assert cfg.stt.model_path == target


def test_frame_ms_must_be_vad_compatible() -> None:
    with pytest.raises(ConfigError, match="AUDIO_FRAME_MS"):
        Config.from_env(env={"AUDIO_FRAME_MS": "25"})


def test_translate_mode_is_rejected() -> None:
    # Whisper's translate mode would flatten Tanglish into English.
    with pytest.raises(ConfigError, match="WHISPER_TRANSLATE"):
        Config.from_env(env={"WHISPER_TRANSLATE": "true"})


def test_non_mono_capture_is_rejected() -> None:
    with pytest.raises(ConfigError, match="AUDIO_CHANNELS"):
        Config.from_env(env={"AUDIO_CHANNELS": "2"})


def test_bad_integer_is_reported_with_its_key() -> None:
    with pytest.raises(ConfigError, match="LLAMA_N_CTX"):
        Config.from_env(env={"LLAMA_N_CTX": "many"})


def test_unknown_device_is_rejected() -> None:
    with pytest.raises(ConfigError, match="THOZHAN_DEVICE"):
        Config.from_env(env={"THOZHAN_DEVICE": "tpu"})


def test_validate_paths_lists_every_missing_file(config: Config) -> None:
    with pytest.raises(FileNotFoundError) as excinfo:
        config.validate_paths()
    message = str(excinfo.value)
    assert "whisper model" in message
    assert "llama gguf" in message
    assert "xtts model dir" in message


def test_frame_samples_follows_sample_rate() -> None:
    cfg = Config.from_env(env={"AUDIO_SAMPLE_RATE": "16000", "AUDIO_FRAME_MS": "30"})
    assert cfg.audio.frame_samples == 480


def test_as_dict_is_json_friendly(config: Config) -> None:
    import json

    json.dumps(config.as_dict())  # must not raise


def test_resolved_device_passes_through_explicit_values(config: Config) -> None:
    assert config.resolved_device() == "cpu"


@pytest.mark.xfail(reason="CUDA auto-detection not implemented", raises=NotImplementedError)
def test_resolved_device_autodetects() -> None:
    Config.from_env(env={"THOZHAN_DEVICE": "auto"}).resolved_device()
