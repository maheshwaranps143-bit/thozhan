"""Tamil G2P, allophony, and the unified phoneme inventory.

The allophony tests are the important ones. Tamil's positional voicing is
regular and well documented, and getting it wrong is what makes Indian TTS sound
flat — so these encode the four contexts explicitly.
"""

from __future__ import annotations

import pytest

from thozhan.phonemes import (
    ARPABET_TO_IPA,
    IPA_TO_VISEME,
    PronunciationDictionary,
    english_g2p,
    estimate_durations,
    g2p,
    normalise_for_tts,
    parse_tamil,
    phoneme_to_viseme,
    romanized_tamil_g2p,
    strip_boundaries,
    tamil_g2p,
    to_ipa_string,
)
from thozhan.visemes import VISEMES


class TestTamilParsing:
    def test_independent_vowel(self) -> None:
        syllables = parse_tamil("அ")
        assert syllables[0].consonant is None
        assert syllables[0].vowel == "a"

    def test_consonant_carries_the_inherent_vowel(self) -> None:
        syllables = parse_tamil("க")
        assert syllables[0].consonant == "k"
        assert syllables[0].vowel == "a"

    def test_vowel_sign_replaces_the_inherent_vowel(self) -> None:
        syllables = parse_tamil("கா")
        assert syllables[0].vowel == "aː"

    def test_virama_suppresses_the_vowel(self) -> None:
        syllables = parse_tamil("க்")
        assert syllables[0].vowel is None

    def test_multi_syllable_word(self) -> None:
        # வணக்கம் — va-ṇa-k-ka-m
        syllables = parse_tamil("வணக்கம்")
        assert len(syllables) == 5
        assert syllables[0].consonant == "ʋ"

    def test_geminate_is_detected(self) -> None:
        syllables = parse_tamil("அப்பா")
        assert any(s.geminate for s in syllables)

    def test_non_tamil_characters_are_skipped(self) -> None:
        assert parse_tamil("abc") == []


class TestAllophony:
    """The four positional realisations of the plosive series."""

    def test_word_initial_plosive_is_voiceless(self) -> None:
        # பால் [paːl] — initial ப is [p], not [b].
        assert tamil_g2p("பால்")[0] == "p"

    def test_post_nasal_plosive_voices(self) -> None:
        # தம்பி [tambi] — ப after ம is [b].
        phonemes = tamil_g2p("தம்பி")
        assert "b" in phonemes
        assert "p" not in phonemes

    def test_geminate_plosive_stays_voiceless_and_lengthens(self) -> None:
        # அப்பா [appaː] — the doubled ப stays voiceless.
        phonemes = tamil_g2p("அப்பா")
        assert any(p.startswith("p") for p in phonemes)
        assert "β" not in phonemes

    def test_intervocalic_plosive_lenites(self) -> None:
        # A single ப between vowels becomes the fricative [β].
        phonemes = tamil_g2p("அபா")
        assert "β" in phonemes

    def test_intervocalic_k_becomes_a_fricative(self) -> None:
        assert "x" in tamil_g2p("அகா")

    def test_dental_and_retroflex_are_distinguished(self) -> None:
        # த is dental [t̪], ட is retroflex [ʈ]. Collapsing them loses a
        # phonemic contrast in Tamil.
        assert "t̪" in tamil_g2p("தா")
        assert "ʈ" in tamil_g2p("டா")


class TestTamilG2P:
    def test_vanakkam(self) -> None:
        phonemes = tamil_g2p("வணக்கம்")
        assert phonemes[0] == "ʋ"
        assert "ɳ" in phonemes
        assert phonemes[-1] == "m"

    def test_empty_input(self) -> None:
        assert tamil_g2p("") == []

    def test_output_is_all_strings(self) -> None:
        assert all(isinstance(p, str) for p in tamil_g2p("போறேன்"))


class TestRomanizedTamil:
    def test_zh_maps_to_the_retroflex_approximant(self) -> None:
        assert "ɻ" in romanized_tamil_g2p("pazham")

    def test_long_vowels(self) -> None:
        assert "aː" in romanized_tamil_g2p("naan")

    def test_geminates(self) -> None:
        assert "kː" in romanized_tamil_g2p("vanakkam")

    def test_th_is_dental(self) -> None:
        assert "t̪" in romanized_tamil_g2p("thambi")

    def test_longest_match_wins(self) -> None:
        # "zh" must not be split into "z" + "h".
        phonemes = romanized_tamil_g2p("zha")
        assert phonemes[0] == "ɻ"


class TestEnglishG2P:
    def test_produces_phonemes(self) -> None:
        assert len(english_g2p("meeting")) > 0

    def test_dictionary_lookup_wins(self) -> None:
        dictionary = PronunciationDictionary({"meeting": ["m", "iː", "t", "ɪ", "ŋ"]})
        assert english_g2p("meeting", dictionary) == ["m", "iː", "t", "ɪ", "ŋ"]

    def test_lookup_is_case_insensitive(self) -> None:
        dictionary = PronunciationDictionary({"office": ["ɒ", "f", "ɪ", "s"]})
        assert english_g2p("OFFICE", dictionary) == ["ɒ", "f", "ɪ", "s"]

    def test_unknown_word_falls_back_to_rules(self) -> None:
        # Mediocre, but it must produce something rather than silence.
        assert len(english_g2p("zqkx", PronunciationDictionary({}))) > 0

    def test_arpabet_table_maps_into_the_inventory(self) -> None:
        assert all(ipa in IPA_TO_VISEME or ipa.rstrip("ː") in IPA_TO_VISEME
                   for ipa in ARPABET_TO_IPA.values())


class TestUnifiedG2P:
    def test_mixed_script_is_phonemised_end_to_end(self) -> None:
        phonemes = g2p("நான் meeting ku போறேன்")
        assert len(phonemes) > 0
        assert "|" in phonemes  # word boundaries preserved

    def test_romanised_and_script_converge(self) -> None:
        # The whole point: script choice must not change the sounds much.
        # Not identical — romanised Tamil G2P is rule-based and lossy — but the
        # sequences should be the same order of length.
        script = strip_boundaries(g2p("வணக்கம்"))
        roman = strip_boundaries(g2p("vanakkam"))
        assert abs(len(script) - len(roman)) <= 3

    def test_word_boundaries_between_words_only(self) -> None:
        phonemes = g2p("naan poren")
        assert phonemes.count("|") == 1

    def test_strip_boundaries(self) -> None:
        assert "|" not in strip_boundaries(g2p("naan meeting poren"))

    def test_ipa_rendering(self) -> None:
        assert " " in to_ipa_string(g2p("naan poren"))

    def test_empty_input(self) -> None:
        assert g2p("") == []


class TestVisemeMapping:
    def test_every_viseme_produced_is_canonical(self) -> None:
        assert set(IPA_TO_VISEME.values()) <= set(VISEMES)

    def test_bilabials_share_a_viseme(self) -> None:
        assert phoneme_to_viseme("p") == phoneme_to_viseme("b") == phoneme_to_viseme("m") == "PP"

    def test_retroflex_maps_to_the_alveolar_viseme(self) -> None:
        # The tongue tip is not visible, so ʈ and t look the same.
        assert phoneme_to_viseme("ʈ") == phoneme_to_viseme("t") == "DD"

    def test_tamil_dental_maps_to_TH(self) -> None:
        # A distinction the ARPABET table in visemes.py cannot express.
        assert phoneme_to_viseme("t̪") == "TH"

    def test_length_mark_is_stripped_on_fallback(self) -> None:
        assert phoneme_to_viseme("ɖː") == phoneme_to_viseme("ɖ")

    def test_unknown_phoneme_is_silent(self) -> None:
        assert phoneme_to_viseme("§") == "sil"


class TestDurations:
    def test_durations_sum_to_the_total(self) -> None:
        phonemes = strip_boundaries(g2p("naan meeting ku poren"))
        durations = estimate_durations(phonemes, 2.0)
        assert sum(durations) == pytest.approx(2.0)

    def test_one_duration_per_phoneme(self) -> None:
        phonemes = strip_boundaries(g2p("vanakkam"))
        assert len(estimate_durations(phonemes, 1.0)) == len(phonemes)

    def test_long_vowels_get_more_time(self) -> None:
        durations = estimate_durations(["a", "aː"], 1.0)
        assert durations[1] > durations[0]

    def test_empty_sequence_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            estimate_durations([], 1.0)


class TestNormaliseForTTS:
    def test_strips_markdown(self) -> None:
        # XTTS reads asterisks aloud.
        assert "*" not in normalise_for_tts("**naan** poren")

    def test_strips_emoji(self) -> None:
        assert "😀" not in normalise_for_tts("naan poren 😀")

    def test_dashes_become_pauses(self) -> None:
        assert "," in normalise_for_tts("naan — poren")

    def test_collapses_whitespace(self) -> None:
        assert normalise_for_tts("naan    poren") == "naan poren"
