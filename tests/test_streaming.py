"""Streaming transcription: the LocalAgreement policy and buffer management."""

from __future__ import annotations

import numpy as np
import pytest

from thozhan.streaming import (
    LocalAgreementPolicy,
    StreamingTranscriber,
    TimedWord,
    WhisperStreamingDecoder,
    normalise_word,
)


def words(*specs: tuple[str, float, float]) -> list[TimedWord]:
    """Build a hypothesis from (text, start, end) tuples."""
    return [TimedWord(text=t, start=s, end=e) for t, s, e in specs]


class TestNormaliseWord:
    def test_folds_case_and_edge_punctuation(self) -> None:
        assert normalise_word("Poren.") == normalise_word("poren") == "poren"

    def test_keeps_internal_characters(self) -> None:
        # In romanised Tamil an internal apostrophe can be the whole difference.
        assert normalise_word("n'na") == "n'na"


class TestTimedWordMatching:
    def test_same_word_same_time_matches(self) -> None:
        a = TimedWord("naan", 0.0, 0.3)
        b = TimedWord("Naan,", 0.1, 0.4)
        assert a.matches(b)

    def test_same_word_different_time_does_not_match(self) -> None:
        # Whisper re-emits common words at different positions between runs;
        # treating that as agreement commits nonsense.
        a = TimedWord("naan", 0.0, 0.3)
        b = TimedWord("naan", 2.0, 2.3)
        assert not a.matches(b)

    def test_different_word_does_not_match(self) -> None:
        assert not TimedWord("naan", 0.0, 0.3).matches(TimedWord("nee", 0.0, 0.3))


class TestLocalAgreementPolicy:
    def test_n_below_two_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="n >= 2"):
            LocalAgreementPolicy(n=1)

    def test_first_hypothesis_commits_nothing(self) -> None:
        policy = LocalAgreementPolicy(n=2)
        assert policy.insert(words(("naan", 0.0, 0.3))) == []

    def test_agreement_commits_the_prefix(self) -> None:
        policy = LocalAgreementPolicy(n=2)
        policy.insert(words(("naan", 0.0, 0.3), ("meeting", 0.3, 0.8)))
        committed = policy.insert(
            words(("naan", 0.0, 0.3), ("meeting", 0.3, 0.8), ("ku", 0.8, 1.0))
        )
        # The third word appeared only once, so it stays uncommitted.
        assert [w.text for w in committed] == ["naan", "meeting"]

    def test_unstable_tail_is_never_committed(self) -> None:
        policy = LocalAgreementPolicy(n=2)
        policy.insert(words(("naan", 0.0, 0.3), ("meet", 0.3, 0.6)))
        policy.insert(words(("naan", 0.0, 0.3), ("meeting", 0.3, 0.8)))
        assert [w.text for w in policy.committed] == ["naan"]

    def test_commits_are_not_repeated(self) -> None:
        policy = LocalAgreementPolicy(n=2)
        hypothesis = words(("naan", 0.0, 0.3), ("poren", 0.3, 0.8))
        policy.insert(hypothesis)
        policy.insert(hypothesis)
        assert policy.insert(hypothesis) == []
        assert len(policy.committed) == 2

    def test_n_three_needs_three_agreements(self) -> None:
        policy = LocalAgreementPolicy(n=3)
        hypothesis = words(("naan", 0.0, 0.3))
        assert policy.insert(hypothesis) == []
        assert policy.insert(hypothesis) == []
        assert len(policy.insert(hypothesis)) == 1

    def test_flush_commits_the_tail(self) -> None:
        policy = LocalAgreementPolicy(n=2)
        policy.insert(words(("naan", 0.0, 0.3)))
        policy.insert(words(("naan", 0.0, 0.3), ("poren", 0.3, 0.8)))
        # "poren" is held back by the policy but the utterance has ended, so
        # there is no more audio to change the decoder's mind.
        assert [w.text for w in policy.flush()] == ["poren"]

    def test_flush_on_empty_policy(self) -> None:
        assert LocalAgreementPolicy(n=2).flush() == []

    def test_committed_text_joins_in_order(self) -> None:
        policy = LocalAgreementPolicy(n=2)
        hypothesis = words(("naan", 0.0, 0.3), ("poren", 0.3, 0.8))
        policy.insert(hypothesis)
        policy.insert(hypothesis)
        assert policy.committed_text == "naan poren"

    def test_committed_until_tracks_the_last_word(self) -> None:
        policy = LocalAgreementPolicy(n=2)
        hypothesis = words(("naan", 0.0, 0.3), ("poren", 0.3, 0.85))
        policy.insert(hypothesis)
        policy.insert(hypothesis)
        assert policy.committed_until == pytest.approx(0.85)

    def test_reset_clears_everything(self) -> None:
        policy = LocalAgreementPolicy(n=2)
        hypothesis = words(("naan", 0.0, 0.3))
        policy.insert(hypothesis)
        policy.insert(hypothesis)
        policy.reset()
        assert policy.committed == []
        assert policy.committed_until == 0.0


class FakeDecoder:
    """Returns a scripted hypothesis per call, ignoring the audio."""

    def __init__(self, hypotheses: list[list[TimedWord]]) -> None:
        self.hypotheses = hypotheses
        self.calls = 0

    def decode_words(self, samples, sample_rate, offset_s):  # noqa: ANN001
        index = min(self.calls, len(self.hypotheses) - 1)
        self.calls += 1
        return self.hypotheses[index]


class TestStreamingTranscriber:
    def make(self, hypotheses: list[list[TimedWord]]) -> StreamingTranscriber:
        return StreamingTranscriber(
            decoder=FakeDecoder(hypotheses), sample_rate=16_000, min_decode_s=0.5
        )

    def chunk(self, seconds: float = 0.6) -> np.ndarray:
        return np.zeros(int(16_000 * seconds), dtype=np.float32)

    def test_short_audio_does_not_trigger_a_decode(self) -> None:
        transcriber = self.make([words(("naan", 0.0, 0.3))])
        transcriber.feed(np.zeros(1000, dtype=np.float32))
        assert transcriber.decoder.calls == 0  # type: ignore[attr-defined]

    def test_enough_audio_triggers_a_decode(self) -> None:
        transcriber = self.make([words(("naan", 0.0, 0.3))])
        transcriber.feed(self.chunk())
        assert transcriber.decoder.calls == 1  # type: ignore[attr-defined]

    def test_repeated_agreement_commits(self) -> None:
        hypothesis = words(("naan", 0.0, 0.3), ("poren", 0.3, 0.8))
        transcriber = self.make([hypothesis, hypothesis])
        transcriber.feed(self.chunk())
        committed = transcriber.feed(self.chunk())
        assert [w.text for w in committed] == ["naan", "poren"]
        assert transcriber.text == "naan poren"

    def test_finish_flushes(self) -> None:
        transcriber = self.make(
            [words(("naan", 0.0, 0.3)), words(("naan", 0.0, 0.3), ("poren", 0.3, 0.8))]
        )
        transcriber.feed(self.chunk())
        transcriber.feed(self.chunk())
        transcriber.finish()
        assert "poren" in transcriber.text

    def test_buffer_is_trimmed_behind_the_commit_point(self) -> None:
        # Committed audio is dropped so decode cost stays bounded however long
        # someone talks.
        hypothesis = words(("naan", 0.0, 4.0))
        transcriber = StreamingTranscriber(
            decoder=FakeDecoder([hypothesis, hypothesis]),
            sample_rate=16_000,
            min_decode_s=0.5,
            keep_context_s=0.5,
        )
        transcriber.feed(np.zeros(16_000 * 5, dtype=np.float32))
        before = transcriber.buffer_seconds
        transcriber.feed(np.zeros(16_000, dtype=np.float32))
        assert transcriber.buffer_seconds < before

    def test_reset_clears_audio_and_policy(self) -> None:
        transcriber = self.make([words(("naan", 0.0, 0.3))])
        transcriber.feed(self.chunk())
        transcriber.reset()
        assert transcriber.buffer_seconds == 0.0
        assert transcriber.text == ""


class TestStubs:
    def test_whisper_streaming_decoder_raises(self) -> None:
        decoder = WhisperStreamingDecoder(model=object())
        with pytest.raises(NotImplementedError):
            decoder.decode_words(np.zeros(16_000, dtype=np.float32), 16_000, 0.0)
