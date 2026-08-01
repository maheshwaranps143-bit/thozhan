"""STT stage contract.

Script detection is implemented and tested for real. Transcription and Tanglish
normalisation are stubs, so their tests are xfail markers that will start
failing loudly — as ``XPASS`` — the moment someone implements them without
updating the expectations here.
"""

from __future__ import annotations

import pytest

from thozhan.stt import (
    Transcript,
    WhisperCppSTT,
    detect_script,
    normalise_tanglish,
)


class TestDetectScript:
    def test_pure_latin(self) -> None:
        assert detect_script("enna panra machan") == "latin"

    def test_pure_tamil(self) -> None:
        assert detect_script("என்ன பண்ற") == "tamil"

    def test_mixed(self) -> None:
        assert detect_script("நான் meeting ku போறேன்") == "mixed"

    def test_too_short_to_judge(self) -> None:
        assert detect_script("ok") == "unknown"
        assert detect_script("") == "unknown"

    def test_digits_and_punctuation_do_not_count(self) -> None:
        assert detect_script("123 !!! ...") == "unknown"


class TestTranscript:
    def test_empty_text_is_empty(self) -> None:
        assert Transcript(text="").is_empty()
        assert Transcript(text="   \n").is_empty()

    def test_text_is_not_empty(self) -> None:
        assert not Transcript(text="vanakkam").is_empty()

    def test_defaults_are_conservative(self) -> None:
        t = Transcript(text="hi")
        assert t.confidence is None
        assert t.script == "unknown"


class TestStubs:
    """Stage contracts that are not implemented yet.

    Each asserts the stub raises rather than silently returning something
    plausible. Fake outputs here would be worse than no implementation: they
    would make the pipeline look like it works.
    """

    def test_model_loading_raises(self, config) -> None:
        with pytest.raises(NotImplementedError):
            WhisperCppSTT(config.stt).load()

    def test_transcription_raises(self, config, utterance) -> None:
        with pytest.raises(NotImplementedError):
            WhisperCppSTT(config.stt)._transcribe_sync(utterance)

    def test_normalisation_raises(self) -> None:
        with pytest.raises(NotImplementedError):
            normalise_tanglish("நான் meeting ku போறேன்")


@pytest.mark.xfail(reason="normalisation not implemented", raises=NotImplementedError)
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Cases the normaliser has to get right. Expectations are provisional
        # until there is a real eval set of Tanglish recordings — see the TODO
        # in thozhan.stt.normalise_tanglish.
        ("என்ன பண்ற", "enna panra"),
        ("நான் meeting ku போறேன்", "naan meeting ku poren"),
        ("call panniten", "call panniten"),
    ],
)
def test_normalisation_targets(raw: str, expected: str) -> None:
    assert normalise_tanglish(raw, target_script="latin") == expected
