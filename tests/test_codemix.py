"""Code-mix measurement and control."""

from __future__ import annotations

import pytest

from thozhan.codemix import (
    CodeMixProfile,
    LanguageTokenSets,
    LogitBiasController,
    balance,
    code_mix_index,
    describe_target,
    dominant_language,
    is_tamil_script,
    language_counts,
    switch_point_fraction,
    tag_token,
    tag_tokens,
    tokenize,
)


class TestTokenization:
    def test_splits_on_punctuation(self) -> None:
        assert tokenize("naan poren, apram varen!") == ["naan", "poren", "apram", "varen"]

    def test_keeps_tamil_script_intact(self) -> None:
        assert tokenize("நான் meeting ku போறேன்") == ["நான்", "meeting", "ku", "போறேன்"]

    def test_empty_text(self) -> None:
        assert tokenize("") == []


class TestScriptDetection:
    def test_tamil_script(self) -> None:
        assert is_tamil_script("போறேன்")

    def test_latin_is_not_tamil_script(self) -> None:
        assert not is_tamil_script("poren")


class TestTagging:
    @pytest.mark.parametrize(
        "token", ["naan", "enna", "epdi", "iruken", "romba", "konjam", "aana", "vanakkam"]
    )
    def test_tamil_function_words(self, token: str) -> None:
        assert tag_token(token).lang == "tamil"

    @pytest.mark.parametrize(
        "token", ["the", "meeting", "office", "project", "computer", "tomorrow"]
    )
    def test_english_words(self, token: str) -> None:
        assert tag_token(token).lang == "english"

    def test_tamil_script_is_decisive(self) -> None:
        tagged = tag_token("போறேன்")
        assert tagged.lang == "tamil"
        assert tagged.score == 1.0

    def test_zh_digraph_signals_tamil(self) -> None:
        # "zh" transcribes ழ and is nearly unique to romanised Tamil.
        assert tag_token("pazham").lang == "tamil"

    def test_english_suffixes_signal_english(self) -> None:
        assert tag_token("configuration").lang == "english"
        assert tag_token("management").lang == "english"

    def test_numerals_are_neutral(self) -> None:
        assert tag_token("2024").lang == "neutral"
        assert tag_token("!!!").lang == "neutral"

    def test_tamil_verb_morphology(self) -> None:
        assert tag_token("panniten").lang == "tamil"
        assert tag_token("poitaanga").lang == "tamil"

    def test_tag_tokens_preserves_order(self) -> None:
        tagged = tag_tokens("naan meeting ku poren")
        assert [t.text for t in tagged] == ["naan", "meeting", "ku", "poren"]


class TestCodeMixIndex:
    def test_monolingual_tamil_is_zero(self) -> None:
        assert code_mix_index("naan enna panren epdi iruken") == pytest.approx(0.0)

    def test_monolingual_english_is_zero(self) -> None:
        assert code_mix_index("the meeting is tomorrow morning") == pytest.approx(0.0)

    def test_balanced_mix_approaches_fifty(self) -> None:
        # Two Tamil, two English — the maximum for a two-language utterance.
        assert code_mix_index("naan poren office meeting") == pytest.approx(50.0, abs=1.0)

    def test_tamil_framed_mix_is_moderate(self) -> None:
        # Three Tamil, one English: the typical Tanglish shape.
        assert code_mix_index("naan meeting ku poren") == pytest.approx(25.0, abs=1.0)

    def test_light_mix_is_low(self) -> None:
        cmi = code_mix_index("naan enna panren epdi iruken meeting")
        assert 0 < cmi < 25

    def test_empty_text_is_zero(self) -> None:
        assert code_mix_index("") == 0.0

    def test_neutral_tokens_are_excluded(self) -> None:
        # Numerals say nothing about mixing and must not move the index.
        assert code_mix_index("naan meeting ku poren") == pytest.approx(
            code_mix_index("naan meeting 2024 ku poren"), abs=1.0
        )

    def test_balance_normalises_to_unit_range(self) -> None:
        assert balance("naan poren office meeting") == pytest.approx(1.0, abs=0.05)
        assert balance("naan enna panren") == pytest.approx(0.0)


class TestSwitchPointFraction:
    def test_monolingual_has_no_switches(self) -> None:
        assert switch_point_fraction("naan enna panren epdi") == 0.0

    def test_alternating_is_maximal(self) -> None:
        assert switch_point_fraction("naan meeting ku office") == pytest.approx(1.0)

    def test_grouped_is_lower_than_alternating(self) -> None:
        # Same CMI, very different rhythm — this is the axis CMI cannot see.
        grouped = switch_point_fraction("naan enna meeting office")
        alternating = switch_point_fraction("naan meeting enna office")
        assert grouped < alternating

    def test_single_token_is_zero(self) -> None:
        assert switch_point_fraction("naan") == 0.0


class TestLanguageCounts:
    def test_counts_every_category(self) -> None:
        counts = language_counts("naan meeting ku poren 2024")
        assert counts["tamil"] >= 2
        assert counts["english"] >= 1
        assert counts["neutral"] >= 1

    def test_dominant_language(self) -> None:
        assert dominant_language("naan enna panren epdi meeting") == "tamil"
        assert dominant_language("the meeting is tomorrow naan") == "english"

    def test_dominant_of_empty_is_neutral(self) -> None:
        assert dominant_language("2024 !!!") == "neutral"


class TestProfile:
    def test_measure_populates_every_field(self) -> None:
        profile = CodeMixProfile.measure("naan meeting ku poren")
        assert profile.tokens == 4
        assert 0 <= profile.cmi <= 50
        assert 0 <= profile.spf <= 1
        assert 0 <= profile.tamil_ratio <= 1

    def test_aggregate_is_token_weighted(self) -> None:
        # A one-word utterance must not count as much as a long one.
        texts = ["naan", "naan meeting ku poren apram office ku varen"]
        profile = CodeMixProfile.aggregate(texts)
        assert profile.tokens == sum(len(t.split()) for t in texts)
        assert profile.cmi > 0

    def test_aggregate_of_nothing(self) -> None:
        profile = CodeMixProfile.aggregate([])
        assert profile.tokens == 0
        assert profile.cmi == 0.0


class TestLogitBiasController:
    def test_starts_unbiased(self) -> None:
        controller = LogitBiasController()
        assert controller.bias_tamil == 0.0
        assert controller.bias_english == 0.0

    def test_too_little_evidence_does_not_bias(self) -> None:
        controller = LogitBiasController()
        assert controller.update("naan") == (0.0, 0.0)

    def test_too_much_english_biases_towards_tamil(self) -> None:
        controller = LogitBiasController(target_tamil_ratio=0.65)
        tamil, english = controller.update("the meeting is tomorrow morning office")
        assert tamil > 0
        assert english < 0

    def test_too_much_tamil_biases_towards_english(self) -> None:
        controller = LogitBiasController(target_tamil_ratio=0.35)
        tamil, english = controller.update("naan enna panren epdi iruken romba")
        assert tamil < 0
        assert english > 0

    def test_bias_is_clamped(self) -> None:
        controller = LogitBiasController(target_tamil_ratio=1.0, gain=1000.0, max_bias=2.5)
        tamil, _ = controller.update("the meeting is tomorrow morning office")
        assert abs(tamil) <= 2.5

    def test_deadband_decays_the_bias(self) -> None:
        controller = LogitBiasController(target_tamil_ratio=0.5, deadband=0.2)
        controller.update("the meeting is tomorrow office project")
        before = abs(controller.bias_tamil)
        controller.update("naan meeting ku poren")
        assert abs(controller.bias_tamil) < before or before == 0.0

    def test_reset_clears_the_bias(self) -> None:
        controller = LogitBiasController()
        controller.update("the meeting is tomorrow morning office")
        controller.reset()
        assert controller.bias_tamil == 0.0

    def test_apply_raises(self) -> None:
        import numpy as np

        controller = LogitBiasController()
        sets = LanguageTokenSets(frozenset({1}), frozenset({2}), 10)
        with pytest.raises(NotImplementedError):
            controller.apply(np.zeros(10, dtype=np.float32), sets)


class TestLanguageTokenSets:
    def test_build_partitions_a_vocabulary(self) -> None:
        vocab = {0: "naan", 1: "meeting", 2: "poren", 3: "office", 4: "x", 5: ""}
        sets = LanguageTokenSets.build(lambda tid: vocab.get(tid, ""), vocab_size=6)
        assert 0 in sets.tamil
        assert 1 in sets.english
        # Subword fragments carry no language signal and must be skipped.
        assert 4 not in sets.tamil and 4 not in sets.english

    def test_build_survives_vocab_holes(self) -> None:
        def decode(tid: int) -> str:
            if tid == 3:
                raise ValueError("hole")
            return ["naan", "meeting", "poren", "", "office"][tid]

        sets = LanguageTokenSets.build(decode, vocab_size=5)
        assert sets.vocab_size == 5


class TestDescribeTarget:
    @pytest.mark.parametrize(
        ("ratio", "expected"),
        [
            (0.95, "near-pure Tamil"),
            (0.75, "Tamil-framed Tanglish"),
            (0.50, "balanced Tanglish"),
            (0.30, "English-framed Tanglish"),
            (0.10, "near-pure English"),
        ],
    )
    def test_labels(self, ratio: float, expected: str) -> None:
        assert describe_target(ratio) == expected
