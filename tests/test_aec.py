"""Barge-in detection and the conversation state machine.

The detector's job is to distinguish three things that all look like "voice
during playback": a real interruption, residual echo, and backchannel. These
tests pin each case.
"""

from __future__ import annotations

import numpy as np
import pytest

from thozhan.aec import (
    BargeInDetector,
    ConversationController,
    ConversationState,
    NullEchoCanceller,
    SpeexEchoCanceller,
    rms,
)


class TestNullEchoCanceller:
    def test_passes_audio_through(self) -> None:
        # Correct on headphones: there is no acoustic path, so cancelling only
        # degrades the signal.
        microphone = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        result = NullEchoCanceller().process(microphone, np.zeros(3, dtype=np.float32))
        assert np.array_equal(result, microphone)


class TestBargeInDetector:
    def test_starts_armed(self) -> None:
        assert BargeInDetector().armed

    def test_sustained_speech_fires(self) -> None:
        detector = BargeInDetector(min_speech_ms=100.0)
        assert not detector.update(30.0, True)
        assert not detector.update(30.0, True)
        assert not detector.update(30.0, True)
        assert detector.update(30.0, True)

    def test_short_speech_does_not_fire(self) -> None:
        # Backchannel — "mm", "aan" — means keep going, not stop.
        detector = BargeInDetector(min_speech_ms=320.0)
        for _ in range(5):  # 150 ms
            assert not detector.update(30.0, True)

    def test_intermittent_speech_resets(self) -> None:
        # Residual echo is intermittent; requiring continuity rejects it.
        detector = BargeInDetector(min_speech_ms=100.0)
        detector.update(30.0, True)
        detector.update(30.0, True)
        detector.update(30.0, False)
        assert detector.accumulated_ms == 0.0

    def test_quiet_speech_under_loud_playback_is_ignored(self) -> None:
        # Leaked playback is quieter than the reference; a real interruption is
        # louder.
        detector = BargeInDetector(min_speech_ms=60.0, energy_ratio=2.0)
        for _ in range(10):
            assert not detector.update(30.0, True, microphone_energy=0.5, reference_energy=1.0)

    def test_loud_speech_over_playback_fires(self) -> None:
        detector = BargeInDetector(min_speech_ms=60.0, energy_ratio=2.0)
        fired = any(
            detector.update(30.0, True, microphone_energy=3.0, reference_energy=1.0)
            for _ in range(10)
        )
        assert fired

    def test_energy_test_is_skipped_when_nothing_is_playing(self) -> None:
        detector = BargeInDetector(min_speech_ms=60.0)
        fired = any(
            detector.update(30.0, True, microphone_energy=0.1, reference_energy=0.0)
            for _ in range(10)
        )
        assert fired

    def test_fires_only_once_per_run(self) -> None:
        detector = BargeInDetector(min_speech_ms=60.0)
        results = [detector.update(30.0, True) for _ in range(10)]
        assert sum(results) == 1

    def test_cooldown_blocks_refiring(self) -> None:
        # One interruption must not register repeatedly while playback winds
        # down. The block lasts cooldown_ms and then releases.
        detector = BargeInDetector(min_speech_ms=60.0, cooldown_ms=300.0)
        while not detector.update(30.0, True):
            pass
        detector.reset()
        assert not detector.armed

        for _ in range(9):  # 270 ms, still inside the cooldown
            assert not detector.update(30.0, True)
        assert not detector.armed

    def test_cooldown_expires(self) -> None:
        detector = BargeInDetector(min_speech_ms=60.0, cooldown_ms=300.0)
        while not detector.update(30.0, True):
            pass
        detector.reset()
        for _ in range(12):  # past the cooldown
            detector.update(30.0, False)
        assert detector.armed

    def test_reset_clears_accumulated_speech(self) -> None:
        detector = BargeInDetector(min_speech_ms=1000.0)
        detector.update(30.0, True)
        detector.reset()
        assert detector.accumulated_ms == 0.0


class TestConversationController:
    def test_starts_idle(self) -> None:
        assert ConversationController().state is ConversationState.IDLE

    def test_transitions(self) -> None:
        controller = ConversationController()
        controller.transition(ConversationState.SPEAKING)
        assert controller.is_speaking

    def test_repeated_transition_is_a_noop(self) -> None:
        controller = ConversationController()
        controller.transition(ConversationState.SPEAKING)
        controller.transition(ConversationState.SPEAKING)
        assert controller.state is ConversationState.SPEAKING

    def test_barge_in_off_never_interrupts(self) -> None:
        # The safe default: without echo cancellation this would loop.
        controller = ConversationController(allow_barge_in=False)
        controller.transition(ConversationState.SPEAKING)
        assert not any(controller.observe(30.0, True) for _ in range(50))

    def test_no_interruption_while_thinking(self) -> None:
        # Nothing is playing, so anything heard is new user speech, not an
        # interruption of a reply that has not started.
        controller = ConversationController(allow_barge_in=True)
        controller.transition(ConversationState.THINKING)
        assert not any(controller.observe(30.0, True) for _ in range(50))

    def test_sustained_speech_while_speaking_interrupts(self) -> None:
        controller = ConversationController(allow_barge_in=True)
        controller.detector.min_speech_ms = 100.0
        controller.transition(ConversationState.SPEAKING)
        assert any(controller.observe(30.0, True) for _ in range(20))
        assert controller.state is ConversationState.INTERRUPTED
        assert controller.interrupt_count == 1

    def test_capture_is_untouched_when_not_speaking(self) -> None:
        controller = ConversationController()
        microphone = np.array([0.5, 0.5], dtype=np.float32)
        result = controller.process_capture(microphone, np.zeros(2, dtype=np.float32))
        assert np.array_equal(result, microphone)

    def test_capture_is_untouched_without_a_reference(self) -> None:
        controller = ConversationController()
        controller.transition(ConversationState.SPEAKING)
        microphone = np.array([0.5, 0.5], dtype=np.float32)
        assert np.array_equal(controller.process_capture(microphone, None), microphone)


class TestRms:
    def test_silence(self) -> None:
        assert rms(np.zeros(100, dtype=np.float32)) == 0.0

    def test_constant_signal(self) -> None:
        assert rms(np.full(100, 0.5, dtype=np.float32)) == pytest.approx(0.5)

    def test_empty_frame(self) -> None:
        assert rms(np.zeros(0, dtype=np.float32)) == 0.0


class TestStubs:
    def test_speex_loading_raises(self) -> None:
        with pytest.raises(NotImplementedError):
            SpeexEchoCanceller().load()

    def test_speex_processing_raises(self) -> None:
        with pytest.raises(NotImplementedError):
            SpeexEchoCanceller().process(
                np.zeros(480, dtype=np.float32), np.zeros(480, dtype=np.float32)
            )
