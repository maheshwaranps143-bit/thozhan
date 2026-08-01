"""Thozhan — a self-hosted, offline Tanglish voice assistant.

The package is organised as a linear pipeline. Each stage is a small module
with a narrow, testable contract:

    stt.py       audio frames  -> Transcript
    llm.py       Transcript    -> streamed reply text
    tts.py       reply text    -> AudioClip
    visemes.py   AudioClip     -> [VisemeFrame]
    pipeline.py  wires the above together and records per-stage latency
    config.py    process-wide settings, read from the environment

Status: scaffold. Every model call raises NotImplementedError.
"""

__version__ = "0.0.1"

__all__ = ["__version__"]
