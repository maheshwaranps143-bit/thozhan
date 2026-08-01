"""Evaluation metrics.

The phoneme-error-rate tests are the load-bearing ones: they encode the claim
that script choice is not an error, which is what makes the metric usable for
Tanglish at all.
"""

from __future__ import annotations

import pytest

from thozhan.metrics import (
    BenchmarkReport,
    EndpointingScore,
    ErrorRate,
    LatencySummary,
    TranscriptionScore,
    align,
    character_error_rate,
    corpus_score,
    normalise_for_scoring,
    phoneme_error_rate,
    viseme_offset_ms,
    viseme_timing_accuracy,
    word_error_rate,
)


class TestAlignment:
    def test_identical_sequences_are_all_hits(self) -> None:
        steps = align(["a", "b", "c"], ["a", "b", "c"])
        assert all(s.operation == "hit" for s in steps)

    def test_substitution(self) -> None:
        steps = align(["a", "b"], ["a", "x"])
        assert steps[1].operation == "substitution"

    def test_deletion(self) -> None:
        steps = align(["a", "b"], ["a"])
        assert steps[1].operation == "deletion"

    def test_insertion(self) -> None:
        steps = align(["a"], ["a", "b"])
        assert steps[1].operation == "insertion"

    def test_empty_reference(self) -> None:
        steps = align([], ["a", "b"])
        assert all(s.operation == "insertion" for s in steps)

    def test_both_empty(self) -> None:
        assert align([], []) == []


class TestErrorRate:
    def test_perfect_transcription(self) -> None:
        rate = word_error_rate("naan meeting ku poren", "naan meeting ku poren")
        assert rate.rate == 0.0
        assert rate.accuracy == 1.0

    def test_one_substitution_in_four(self) -> None:
        rate = word_error_rate("naan meeting ku poren", "naan office ku poren")
        assert rate.rate == pytest.approx(0.25)
        assert rate.substitutions == 1

    def test_hallucination_exceeds_one(self) -> None:
        # Whisper inventing text on silence must not be hidden by a metric that
        # caps at 1.0 — that is the failure mode we most need to see.
        rate = word_error_rate("naan", "naan thank you for watching please subscribe")
        assert rate.rate > 1.0

    def test_empty_reference_with_output(self) -> None:
        assert word_error_rate("", "something") .rate == float("inf")

    def test_empty_reference_and_output(self) -> None:
        assert word_error_rate("", "").rate == 0.0

    def test_punctuation_is_normalised_away(self) -> None:
        assert word_error_rate("naan poren.", "Naan poren").rate == 0.0

    def test_summary_string(self) -> None:
        rate = ErrorRate(hits=3, substitutions=1, deletions=0, insertions=0, reference_length=4)
        assert "25.0%" in str(rate)


class TestCharacterErrorRate:
    def test_identical(self) -> None:
        assert character_error_rate("vanakkam", "vanakkam").rate == 0.0

    def test_single_character_error(self) -> None:
        rate = character_error_rate("vanakkam", "vanakam")
        assert 0 < rate.rate < 0.2

    def test_more_forgiving_than_wer_for_agglutination(self) -> None:
        # Tamil packs into one word what English spreads over four, so one wrong
        # morpheme costs a whole word in WER.
        reference = "pannikitirunthen"
        hypothesis = "pannikitirunthan"
        assert character_error_rate(reference, hypothesis).rate < word_error_rate(
            reference, hypothesis
        ).rate


class TestPhonemeErrorRate:
    def test_identical_text(self) -> None:
        assert phoneme_error_rate("naan poren", "naan poren").rate == 0.0

    def test_script_choice_is_not_an_error(self) -> None:
        # The reason this metric exists. WER scores these as near-total failure.
        per = phoneme_error_rate("வணக்கம்", "vanakkam")
        wer = word_error_rate("வணக்கம்", "vanakkam")
        assert per.rate < wer.rate

    def test_genuine_errors_still_count(self) -> None:
        assert phoneme_error_rate("naan poren", "naan varen").rate > 0

    def test_empty_inputs(self) -> None:
        assert phoneme_error_rate("", "").rate == 0.0


class TestTranscriptionScore:
    def test_computes_every_metric(self) -> None:
        score = TranscriptionScore.compute("naan meeting ku poren", "naan office ku poren")
        assert score.wer.rate > 0
        assert score.cer.rate > 0
        assert score.per.rate >= 0

    def test_cmi_error_detects_language_collapse(self) -> None:
        # A recogniser that translates Tanglish into English keeps a plausible
        # WER but destroys the mixing, which only ΔCMI reveals.
        score = TranscriptionScore.compute(
            "naan meeting ku poren", "i am going to the meeting"
        )
        assert score.cmi_error > 10

    def test_summary_names_every_metric(self) -> None:
        summary = TranscriptionScore.compute("naan poren", "naan poren").summary()
        assert "WER" in summary and "PER" in summary and "CMI" in summary


class TestCorpusScore:
    def test_sums_errors_before_dividing(self) -> None:
        # Per-utterance averaging would let a wrong two-word utterance count as
        # much as a wrong twenty-word one.
        pairs = [
            ("naan meeting ku poren apram office ku varen", "naan meeting ku poren apram office ku varen"),
            ("aama", "illa"),
        ]
        score = corpus_score(pairs)
        assert score.wer.rate < 0.5

    def test_empty_corpus(self) -> None:
        score = corpus_score([])
        assert score.wer.reference_length == 0


class TestLatencySummary:
    def test_percentiles(self) -> None:
        summary = LatencySummary.of("stt", [0.1 * i for i in range(1, 101)])
        assert summary.n == 100
        assert summary.p50 == pytest.approx(5.0, abs=0.2)
        assert summary.p90 == pytest.approx(9.0, abs=0.2)
        assert summary.worst == pytest.approx(10.0)

    def test_empty_series(self) -> None:
        summary = LatencySummary.of("stt", [])
        assert summary.n == 0
        assert summary.p50 == 0.0

    def test_single_sample(self) -> None:
        summary = LatencySummary.of("stt", [0.42])
        assert summary.p50 == summary.p90 == summary.p99 == 0.42

    def test_meets_budget(self) -> None:
        summary = LatencySummary.of("stt", [0.1, 0.2, 0.3])
        assert summary.meets(0.5)
        assert not summary.meets(0.1)

    def test_summary_is_in_milliseconds(self) -> None:
        assert "ms" in LatencySummary.of("stt", [0.25]).summary()


class TestEndpointingScore:
    def test_rates(self) -> None:
        score = EndpointingScore(total=100, correct=90, cut_ins=5, late=5)
        assert score.accuracy == 0.9
        assert score.cut_in_rate == 0.05

    def test_empty(self) -> None:
        assert EndpointingScore().accuracy == 0.0
        assert EndpointingScore().cut_in_rate == 0.0

    def test_summary_reports_cut_ins(self) -> None:
        # A detector that saves time by interrupting people is worse than none.
        summary = EndpointingScore(total=10, correct=8, cut_ins=2).summary()
        assert "cut-in" in summary


class TestVisemeTiming:
    def test_perfect_match(self) -> None:
        predicted = [(0.05, "aa"), (0.15, "PP")]
        reference = [(0.0, 0.1, "aa"), (0.1, 0.2, "PP")]
        assert viseme_timing_accuracy(predicted, reference) == 1.0

    def test_wrong_viseme_scores_zero(self) -> None:
        predicted = [(0.05, "oh")]
        reference = [(0.0, 0.1, "aa")]
        assert viseme_timing_accuracy(predicted, reference) == 0.0

    def test_tolerance_absorbs_quantisation(self) -> None:
        predicted = [(0.11, "aa")]
        reference = [(0.0, 0.1, "aa")]
        assert viseme_timing_accuracy(predicted, reference, tolerance_ms=50) == 1.0

    def test_empty_inputs(self) -> None:
        assert viseme_timing_accuracy([], [(0.0, 0.1, "aa")]) == 0.0
        assert viseme_timing_accuracy([(0.0, "aa")], []) == 0.0

    def test_constant_lag_is_measurable(self) -> None:
        # A constant offset is trivially fixable; genuine misalignment is not.
        predicted = [(0.15, "aa"), (0.25, "PP")]
        reference = [(0.0, 0.1, "aa"), (0.1, 0.2, "PP")]
        assert viseme_offset_ms(predicted, reference) == pytest.approx(100.0, abs=5)

    def test_no_matchable_visemes(self) -> None:
        assert viseme_offset_ms([(0.0, "oh")], [(0.0, 0.1, "aa")]) == 0.0


class TestNormalisation:
    def test_lowercases_and_strips(self) -> None:
        assert normalise_for_scoring("Naan, POREN!") == "naan poren"

    def test_collapses_whitespace(self) -> None:
        assert normalise_for_scoring("naan   poren") == "naan poren"


class TestBenchmarkReport:
    def test_serialises_to_json(self) -> None:
        import json

        report = BenchmarkReport(
            name="test",
            latencies=[LatencySummary.of("stt", [0.1, 0.2])],
            endpointing=EndpointingScore(total=5, correct=5),
        )
        parsed = json.loads(report.to_json())
        assert parsed["name"] == "test"
        assert parsed["latencies"][0]["name"] == "stt"

    def test_writes_to_disk(self, tmp_path) -> None:
        report = BenchmarkReport(name="test")
        path = tmp_path / "nested" / "report.json"
        report.write(path)
        assert path.is_file()

    def test_summary_includes_every_section(self) -> None:
        report = BenchmarkReport(
            name="run",
            transcription=TranscriptionScore.compute("naan poren", "naan poren"),
            latencies=[LatencySummary.of("stt", [0.1])],
            lipsync_accuracy=0.85,
        )
        summary = report.summary()
        assert "run" in summary and "asr" in summary and "lipsync" in summary
