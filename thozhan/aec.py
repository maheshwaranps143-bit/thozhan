"""Barge-in: letting the user interrupt, and not hearing ourselves do it.

A turn-based assistant makes you wait. You ask a question, it starts a
forty-word answer, and if the answer is wrong at word three you have to sit
through the other thirty-seven. Every real conversation allows interruption, and
an assistant that does not allow it never feels like one.

Two problems have to be solved together.

**Echo.** The moment the microphone stays open while the speaker is playing, the
assistant hears itself. Without cancellation it transcribes its own output,
feeds that back as user input, and talks itself into a loop. This is the reason
most local assistants mute the mic during playback, and muting the mic is
exactly what makes barge-in impossible.

**Intent.** Not every sound during playback is an interruption. A cough is not.
"mm" is backchannel — it means "go on", not "stop". Treating every detected
voice as a barge-in makes the assistant twitchy and worse than one that cannot
be interrupted at all.

:class:`BargeInDetector` handles the second problem and is fully implemented.
:class:`EchoCanceller` handles the first and is an interface over speexdsp or
WebRTC AEC3, neither of which is wired up.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    Float32Array = NDArray[np.float32]
else:
    Float32Array = "NDArray[np.float32]"

log = logging.getLogger("thozhan.aec")


class ConversationState(str, Enum):
    """What the assistant is doing right now."""

    IDLE = "idle"
    """Waiting. The microphone is open and nothing is playing."""

    LISTENING = "listening"
    """The user is speaking. Capture is active."""

    THINKING = "thinking"
    """Generating. Nothing is playing yet, so echo is not a concern."""

    SPEAKING = "speaking"
    """Audio is playing. The microphone is open and echo cancellation matters."""

    INTERRUPTED = "interrupted"
    """The user barged in. Playback is stopping and the reply is cancelled."""


# ---------------------------------------------------------------------------
# Echo cancellation
# ---------------------------------------------------------------------------


class EchoCanceller(ABC):
    """Removes played audio from the microphone signal."""

    @abstractmethod
    def process(
        self, microphone: "Float32Array", reference: "Float32Array"
    ) -> "Float32Array":
        """Cancel the reference signal out of the microphone signal.

        Args:
            microphone: Captured frame, containing speech plus echo.
            reference: The frame that was played, aligned in time. Alignment is
                the hard part — the reference must be delayed by the true
                round-trip through the output device, and getting it wrong makes
                cancellation worse than useless.

        Returns:
            The cleaned frame, same length as ``microphone``.
        """
        raise NotImplementedError


class NullEchoCanceller(EchoCanceller):
    """Passes audio through unchanged.

    Correct behaviour when the user is on headphones — there is no acoustic path
    from speaker to microphone, so there is nothing to cancel and running a
    canceller only degrades the signal. Also the honest default for the current
    state of the project.
    """

    def process(
        self, microphone: "Float32Array", reference: "Float32Array"
    ) -> "Float32Array":
        """Return the microphone frame unchanged."""
        return microphone


@dataclass(slots=True)
class SpeexEchoCanceller(EchoCanceller):
    """Adaptive echo cancellation via speexdsp.

    Attributes:
        frame_samples: Frame size. Must match the capture block size exactly.
        filter_samples: Adaptive filter length, which must cover the acoustic
            tail of the room. 100-300 ms is typical; longer converges more
            slowly and costs more per frame.
        sample_rate: Rate of both signals.
    """

    frame_samples: int = 480
    filter_samples: int = 4800
    sample_rate: int = 16_000
    _state: object | None = field(default=None, repr=False)

    def load(self) -> None:
        """Initialise the canceller.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: speexdsp-ns / speexdsp bindings expose EchoCanceller(frame_size,
        # filter_length). WebRTC's AEC3 is better but has no maintained Python
        # binding — going that route means a C extension.
        # TODO: whichever is used, the reference signal has to be delay-aligned
        # against the true output latency. Measure it once at startup by playing
        # a chirp and correlating against what comes back, then hold that delay.
        raise NotImplementedError("Speex echo cancellation is not implemented yet")

    def process(
        self, microphone: "Float32Array", reference: "Float32Array"
    ) -> "Float32Array":
        """Cancel echo from one frame.

        Raises:
            NotImplementedError: Always, for now.
        """
        raise NotImplementedError("Speex echo cancellation is not implemented yet")


# ---------------------------------------------------------------------------
# Barge-in detection
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BargeInDetector:
    """Decides whether speech during playback is a real interruption.

    Requires sustained speech above a threshold before firing, which filters out
    the two common false positives:

    * **Residual echo.** Even good cancellation leaves something. That residue
      is intermittent, so requiring continuity rejects it.
    * **Backchannel.** "mm", "aan", "yeah" mean *keep going*. They are short, so
      requiring duration rejects them while still catching a real interruption.

    The energy threshold is relative to playback level: someone interrupting a
    loud reply speaks louder than someone interrupting a quiet one.

    Attributes:
        min_speech_ms: Sustained speech required to fire. Below ~250 ms this
            triggers on backchannel; above ~500 ms interruption feels sluggish.
        energy_ratio: How much louder than the reference the microphone must be.
        cooldown_ms: Dead time after firing, so one interruption does not
            register repeatedly while playback winds down.
    """

    min_speech_ms: float = 320.0
    energy_ratio: float = 2.0
    cooldown_ms: float = 800.0

    _speech_ms: float = field(default=0.0, init=False)
    _cooldown_remaining_ms: float = field(default=0.0, init=False)
    _fired: bool = field(default=False, init=False)

    @property
    def armed(self) -> bool:
        """Whether the detector is currently able to fire."""
        return self._cooldown_remaining_ms <= 0.0

    @property
    def accumulated_ms(self) -> float:
        """Sustained speech observed so far in the current run."""
        return self._speech_ms

    def reset(self) -> None:
        """Clear accumulated speech, keeping any cooldown."""
        self._speech_ms = 0.0
        self._fired = False

    def update(
        self,
        frame_ms: float,
        is_speech: bool,
        microphone_energy: float = 1.0,
        reference_energy: float = 0.0,
    ) -> bool:
        """Feed one frame and report whether a barge-in has been detected.

        Args:
            frame_ms: Frame duration.
            is_speech: Whether the VAD flagged this frame as speech, after echo
                cancellation.
            microphone_energy: RMS of the cleaned microphone frame.
            reference_energy: RMS of the frame being played. Zero when nothing
                is playing, which disables the ratio test.

        Returns:
            True on the frame where sustained speech first clears the threshold.
            Subsequent frames return False until :meth:`reset`.
        """
        if self._cooldown_remaining_ms > 0:
            self._cooldown_remaining_ms -= frame_ms
            return False

        loud_enough = (
            reference_energy <= 0
            or microphone_energy >= reference_energy * self.energy_ratio
        )

        if is_speech and loud_enough:
            self._speech_ms += frame_ms
        else:
            # A gap resets the run. Interruptions are continuous; echo is not.
            self._speech_ms = 0.0

        if not self._fired and self._speech_ms >= self.min_speech_ms:
            self._fired = True
            self._cooldown_remaining_ms = self.cooldown_ms
            log.info("barge-in detected after %.0fms of speech", self._speech_ms)
            return True

        return False


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ConversationController:
    """Tracks conversation state and decides when to cancel a reply.

    Owns the answer to "may the user interrupt right now": yes while speaking,
    no while listening or thinking. Interrupting during ``THINKING`` is
    deliberately not allowed — nothing is playing, so anything the microphone
    hears is genuinely new user speech, and treating it as an interruption of a
    reply that has not started is confusing.

    Attributes:
        state: Current state.
        detector: Barge-in detector, consulted only while speaking.
        canceller: Echo canceller applied to capture during playback.
        allow_barge_in: Master switch. With no echo cancellation and speakers
            rather than headphones, this must stay off or the assistant will
            interrupt itself.
    """

    state: ConversationState = ConversationState.IDLE
    detector: BargeInDetector = field(default_factory=BargeInDetector)
    canceller: EchoCanceller = field(default_factory=NullEchoCanceller)
    allow_barge_in: bool = False

    _interrupt_count: int = field(default=0, init=False)

    @property
    def interrupt_count(self) -> int:
        """How many times the user has interrupted this session."""
        return self._interrupt_count

    @property
    def is_speaking(self) -> bool:
        """Whether audio is currently playing."""
        return self.state is ConversationState.SPEAKING

    def transition(self, state: ConversationState) -> None:
        """Move to a new state, resetting per-utterance detector state.

        Args:
            state: The state to enter.
        """
        if state is self.state:
            return
        log.debug("state: %s -> %s", self.state.value, state.value)
        self.state = state
        if state in (ConversationState.SPEAKING, ConversationState.LISTENING):
            self.detector.reset()

    def process_capture(
        self, microphone: "Float32Array", reference: "Float32Array | None" = None
    ) -> "Float32Array":
        """Clean a captured frame before it reaches the VAD.

        Args:
            microphone: Raw captured frame.
            reference: The frame being played, when speaking.

        Returns:
            The cleaned frame. Passed through unchanged when nothing is playing,
            since there is no echo to remove.
        """
        if reference is None or not self.is_speaking:
            return microphone
        return self.canceller.process(microphone, reference)

    def observe(
        self,
        frame_ms: float,
        is_speech: bool,
        microphone_energy: float = 1.0,
        reference_energy: float = 0.0,
    ) -> bool:
        """Feed one frame and report whether the reply should be cancelled.

        Args:
            frame_ms: Frame duration.
            is_speech: VAD verdict on the cleaned frame.
            microphone_energy: RMS of the cleaned frame.
            reference_energy: RMS of the frame being played.

        Returns:
            True when the caller should cancel the in-flight reply and start
            listening. Always False unless speaking with barge-in enabled.
        """
        if not self.allow_barge_in or not self.is_speaking:
            return False

        if self.detector.update(frame_ms, is_speech, microphone_energy, reference_energy):
            self._interrupt_count += 1
            self.transition(ConversationState.INTERRUPTED)
            return True
        return False


def rms(samples: "Float32Array") -> float:
    """Root-mean-square level of a frame.

    Args:
        samples: Float32 PCM.

    Returns:
        RMS, 0.0 for an empty frame.
    """
    import numpy as np

    if len(samples) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
