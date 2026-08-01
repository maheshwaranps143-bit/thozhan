"""Viseme stage contract: frame shape, wire format, phoneme mapping."""

from __future__ import annotations

import json

import numpy as np
import pytest

from thozhan.tts import AudioClip
from thozhan.visemes import (
    ARPABET_TO_VISEME,
    MORPH_TARGET_NAMES,
    VISEMES,
    AlignedVisemeExtractor,
    EnergyVisemeExtractor,
    PhonemeSpan,
    VisemeFrame,
    map_phoneme,
    phonemes_to_frames,
)


class TestVisemeFrame:
    def test_weight_vector_length_is_enforced(self) -> None:
        with pytest.raises(ValueError):
            VisemeFrame(t=0.0, weights=(0.0, 1.0))

    def test_silent_frame_closes_the_mouth(self) -> None:
        frame = VisemeFrame.silent(0.5)
        assert frame.weights[VISEMES.index("sil")] == 1.0
        assert sum(frame.weights) == 1.0

    def test_single_clamps_weight(self) -> None:
        assert VisemeFrame.single(0.0, "aa", 3.0).weights[VISEMES.index("aa")] == 1.0
        assert VisemeFrame.single(0.0, "aa", -1.0).weights[VISEMES.index("aa")] == 0.0

    def test_wire_format_uses_morph_target_names(self) -> None:
        wire = VisemeFrame.single(0.25, "PP").to_wire()
        assert wire["t"] == 0.25
        assert wire["w"] == {"viseme_PP": 1.0}

    def test_wire_format_drops_zero_weights(self) -> None:
        # At 60 fps most of the vector is zeros; sending them all is wasteful.
        wire = VisemeFrame.single(0.0, "aa", 0.5).to_wire()
        assert len(wire["w"]) == 1

    def test_wire_format_is_json_serialisable(self, zero_weights) -> None:
        json.dumps(VisemeFrame(t=0.0, weights=zero_weights).to_wire())


class TestPhonemeMapping:
    @pytest.mark.parametrize(
        ("phoneme", "viseme"),
        [
            ("P", "PP"), ("B", "PP"), ("M", "PP"),
            ("F", "FF"), ("V", "FF"),
            ("S", "SS"), ("Z", "SS"),
            ("AA1", "aa"), ("IY0", "ih"), ("UW2", "ou"),
        ],
    )
    def test_known_phonemes(self, phoneme: str, viseme: str) -> None:
        assert map_phoneme(phoneme) == viseme

    def test_stress_digits_are_stripped(self) -> None:
        assert map_phoneme("AA0") == map_phoneme("AA1") == map_phoneme("AA")

    def test_unknown_phoneme_falls_back_to_silence(self) -> None:
        # A wrong mouth shape for one frame beats crashing the pipeline.
        assert map_phoneme("ZZZ") == "sil"

    def test_every_mapped_viseme_is_in_the_canonical_set(self) -> None:
        assert set(ARPABET_TO_VISEME.values()) <= set(VISEMES)

    def test_every_viseme_has_a_morph_target_name(self) -> None:
        assert set(MORPH_TARGET_NAMES) == set(VISEMES)


class TestStubs:
    def test_aligned_extraction_raises(self) -> None:
        clip = AudioClip(
            samples=np.zeros(24_000, dtype=np.float32),
            sample_rate=24_000,
            text="vanakkam",
        )
        with pytest.raises(NotImplementedError):
            AlignedVisemeExtractor().extract(clip)

    def test_energy_extraction_raises(self) -> None:
        clip = AudioClip(samples=np.zeros(24_000, dtype=np.float32), sample_rate=24_000)
        with pytest.raises(NotImplementedError):
            EnergyVisemeExtractor().extract(clip)

    def test_frame_resampling_raises(self) -> None:
        with pytest.raises(NotImplementedError):
            phonemes_to_frames([PhonemeSpan("AA", 0.0, 0.2)], duration_s=0.2)


@pytest.mark.xfail(reason="extraction not implemented", raises=NotImplementedError)
class TestExtractorContract:
    """What any extractor must guarantee, once one exists.

    These are the properties the browser depends on. They stay xfail until an
    extractor lands, at which point they should be run against every backend.
    """

    def make_clip(self, seconds: float = 1.0) -> AudioClip:
        return AudioClip(
            samples=np.zeros(int(24_000 * seconds), dtype=np.float32),
            sample_rate=24_000,
            text="vanakkam da machan",
        )

    def test_frames_cover_the_whole_clip(self) -> None:
        frames = EnergyVisemeExtractor().extract(self.make_clip(1.0), fps=60)
        assert frames[0].t == pytest.approx(0.0)
        assert frames[-1].t == pytest.approx(1.0, abs=1 / 60)

    def test_frames_are_monotonic_in_time(self) -> None:
        frames = EnergyVisemeExtractor().extract(self.make_clip(), fps=60)
        assert all(b.t > a.t for a, b in zip(frames, frames[1:]))

    def test_weights_stay_in_range(self) -> None:
        frames = EnergyVisemeExtractor().extract(self.make_clip(), fps=60)
        assert all(0.0 <= w <= 1.0 for f in frames for w in f.weights)

    def test_silent_audio_produces_a_closed_mouth(self) -> None:
        frames = EnergyVisemeExtractor().extract(self.make_clip(), fps=60)
        sil = VISEMES.index("sil")
        assert all(f.weights[sil] > 0.5 for f in frames)
