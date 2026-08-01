"""Semantic endpointing.

These tests encode the behaviour that makes the heuristic worth having: it must
end a finished clause early and refuse to end an unfinished one, and it must
never do either outside its safety bounds.
"""

from __future__ import annotations

import pytest

from thozhan.turn_detect import (
    HeuristicTurnDetector,
    SilenceTurnDetector,
    SmartTurnDetector,
    TurnSignals,
)


class TestTurnSignals:
    def test_word_count_is_derived(self) -> None:
        signals = TurnSignals.from_transcript(300.0, "naan meeting ku poren")
        assert signals.word_count == 4

    def test_energy_slope_needs_enough_frames(self) -> None:
        assert TurnSignals(silence_ms=0, frame_energies=(1.0, 0.9)).energy_slope() == 0.0

    def test_falling_energy_is_negative(self) -> None:
        signals = TurnSignals(silence_ms=0, frame_energies=(1.0, 0.8, 0.6, 0.4, 0.2))
        assert signals.energy_slope() < 0

    def test_rising_energy_is_positive(self) -> None:
        signals = TurnSignals(silence_ms=0, frame_energies=(0.2, 0.4, 0.6, 0.8, 1.0))
        assert signals.energy_slope() > 0

    def test_flat_energy_is_near_zero(self) -> None:
        signals = TurnSignals(silence_ms=0, frame_energies=(0.5,) * 6)
        assert signals.energy_slope() == pytest.approx(0.0, abs=1e-6)


class TestSilenceBaseline:
    def test_fires_at_the_threshold(self) -> None:
        detector = SilenceTurnDetector(silence_ms=700)
        assert not detector.should_end(TurnSignals(silence_ms=699))
        assert detector.should_end(TurnSignals(silence_ms=700))

    def test_ignores_the_transcript(self) -> None:
        # The whole point of the baseline: it cannot tell these apart.
        detector = SilenceTurnDetector(silence_ms=700)
        finished = TurnSignals.from_transcript(700, "naan meeting ku poren")
        unfinished = TurnSignals.from_transcript(700, "naan meeting ku poren aana")
        assert detector.should_end(finished) == detector.should_end(unfinished)


class TestHeuristic:
    @pytest.fixture
    def detector(self) -> HeuristicTurnDetector:
        return HeuristicTurnDetector()

    def test_never_fires_below_the_floor(self, detector: HeuristicTurnDetector) -> None:
        # A mid-word pause must never end the turn, whatever the words say.
        signals = TurnSignals.from_transcript(50.0, "naan poren.")
        assert detector.probability_complete(signals) == 0.0

    def test_always_fires_above_the_ceiling(self, detector: HeuristicTurnDetector) -> None:
        # A lexical misfire must never hang the assistant.
        signals = TurnSignals.from_transcript(1000.0, "naan meeting ku poren aana")
        assert detector.probability_complete(signals) == 1.0

    def test_tamil_continuation_suppresses(self, detector: HeuristicTurnDetector) -> None:
        finished = TurnSignals.from_transcript(400.0, "naan meeting ku poren")
        unfinished = TurnSignals.from_transcript(400.0, "naan meeting ku poren aana")
        assert detector.probability_complete(unfinished) < detector.probability_complete(finished)

    def test_english_continuation_suppresses(self, detector: HeuristicTurnDetector) -> None:
        signals = TurnSignals.from_transcript(400.0, "naan office ku poren and")
        assert detector.probability_complete(signals) < 0.3

    def test_determiner_suppresses_hard(self, detector: HeuristicTurnDetector) -> None:
        # "oru" cannot end an utterance — it needs a noun after it.
        signals = TurnSignals.from_transcript(400.0, "enakku oru")
        assert detector.probability_complete(signals) < 0.2

    def test_filler_suppresses(self, detector: HeuristicTurnDetector) -> None:
        signals = TurnSignals.from_transcript(400.0, "naan office ku um")
        assert detector.probability_complete(signals) < 0.35

    def test_finite_verb_ending_raises(self, detector: HeuristicTurnDetector) -> None:
        neutral = TurnSignals.from_transcript(400.0, "naan office xyz")
        finite = TurnSignals.from_transcript(400.0, "naan office ku poren")
        assert detector.probability_complete(finite) > detector.probability_complete(neutral)

    def test_terminal_punctuation_raises(self, detector: HeuristicTurnDetector) -> None:
        without = TurnSignals.from_transcript(400.0, "naan office ku poren")
        with_stop = TurnSignals.from_transcript(400.0, "naan office ku poren.")
        assert detector.probability_complete(with_stop) > detector.probability_complete(without)

    def test_short_complete_utterances_are_not_penalised(
        self, detector: HeuristicTurnDetector
    ) -> None:
        # "aama" (yes) is two words or fewer but complete; without the
        # allowlist the assistant would sit waiting for more.
        yes = TurnSignals.from_transcript(400.0, "aama")
        fragment = TurnSignals.from_transcript(400.0, "enakku")
        assert detector.probability_complete(yes) > detector.probability_complete(fragment)

    def test_finished_clause_ends_before_the_baseline(
        self, detector: HeuristicTurnDetector
    ) -> None:
        # The entire point: a finished clause should close well before 700 ms.
        signals = TurnSignals.from_transcript(450.0, "naan meeting ku poren.")
        assert detector.should_end(signals)
        assert not SilenceTurnDetector(silence_ms=700).should_end(signals)

    def test_no_transcript_falls_back_to_silence(
        self, detector: HeuristicTurnDetector
    ) -> None:
        early = detector.probability_complete(TurnSignals(silence_ms=200.0))
        late = detector.probability_complete(TurnSignals(silence_ms=800.0))
        assert 0.0 < early < late < 1.0

    def test_low_confidence_suppresses(self, detector: HeuristicTurnDetector) -> None:
        confident = TurnSignals.from_transcript(400.0, "naan poren", decoder_confident=True)
        unsure = TurnSignals.from_transcript(400.0, "naan poren", decoder_confident=False)
        assert detector.probability_complete(unsure) < detector.probability_complete(confident)

    def test_probability_stays_in_range(self, detector: HeuristicTurnDetector) -> None:
        for silence in range(0, 1200, 50):
            for text in ("", "naan", "naan poren.", "naan poren aana", "oru"):
                p = detector.probability_complete(TurnSignals.from_transcript(float(silence), text))
                assert 0.0 <= p <= 1.0


class TestSmartTurnDetector:
    def test_falls_back_when_no_model_is_loaded(self) -> None:
        # An unavailable model must degrade, not crash.
        detector = SmartTurnDetector()
        signals = TurnSignals.from_transcript(450.0, "naan meeting ku poren.")
        assert detector.probability_complete(signals) > 0.0

    def test_loading_raises(self) -> None:
        with pytest.raises(NotImplementedError):
            SmartTurnDetector().load()

    def test_feature_vector_matches_its_names(self) -> None:
        detector = SmartTurnDetector()
        features = detector.extract_features(
            TurnSignals.from_transcript(400.0, "naan meeting ku poren aana")
        )
        assert len(features) == len(SmartTurnDetector.FEATURE_NAMES)
        assert all(isinstance(f, float) for f in features)

    def test_features_capture_the_continuation(self) -> None:
        detector = SmartTurnDetector()
        names = list(SmartTurnDetector.FEATURE_NAMES)
        features = detector.extract_features(
            TurnSignals.from_transcript(400.0, "naan poren aana")
        )
        assert features[names.index("ends_tamil_continuation")] == 1.0
