"""Neural facial animation: blendshape frames, coarticulation, mel features.

The dominance-blending tests are the interesting ones — they check that the
model actually produces coarticulation, which is the whole reason it exists.
"""

from __future__ import annotations

import numpy as np
import pytest

from thozhan.blendshapes import (
    ARKIT_BLENDSHAPES,
    VISEME_TO_BLENDSHAPES,
    BlendshapeFrame,
    DominanceBlender,
    NeuralBlendshapeExtractor,
    hz_to_mel,
    log_mel_spectrogram,
    mel_filterbank,
    mel_to_hz,
    smooth,
    spans_from_phonemes,
    viseme_to_blendshapes,
)
from thozhan.visemes import VISEMES, PhonemeSpan, VisemeFrame


class TestBlendshapeFrame:
    def test_weight_count_is_enforced(self) -> None:
        with pytest.raises(ValueError):
            BlendshapeFrame(t=0.0, weights=(0.0, 1.0))

    def test_neutral_is_all_zeros(self) -> None:
        assert sum(BlendshapeFrame.neutral(0.0).weights) == 0.0

    def test_from_map_places_weights_correctly(self) -> None:
        frame = BlendshapeFrame.from_map(0.5, {"jawOpen": 0.8})
        assert frame.weights[ARKIT_BLENDSHAPES.index("jawOpen")] == pytest.approx(0.8)

    def test_from_map_clamps(self) -> None:
        frame = BlendshapeFrame.from_map(0.0, {"jawOpen": 3.0, "mouthClose": -1.0})
        assert frame.weights[ARKIT_BLENDSHAPES.index("jawOpen")] == 1.0
        assert frame.weights[ARKIT_BLENDSHAPES.index("mouthClose")] == 0.0

    def test_unknown_names_are_ignored(self) -> None:
        # A rig with extra shapes must not break anything.
        BlendshapeFrame.from_map(0.0, {"notARealShape": 1.0})

    def test_wire_format_drops_near_zero_weights(self) -> None:
        # 52 shapes at 60 fps: sending the zeros triples message size for nothing.
        wire = BlendshapeFrame.from_map(0.25, {"jawOpen": 0.5, "cheekPuff": 0.001}).to_wire()
        assert wire["w"] == {"jawOpen": 0.5}
        assert wire["t"] == 0.25

    def test_wire_format_is_json_serialisable(self) -> None:
        import json

        json.dumps(BlendshapeFrame.from_map(0.0, {"jawOpen": 0.4}).to_wire())

    def test_blend_interpolates(self) -> None:
        a = BlendshapeFrame.from_map(0.0, {"jawOpen": 0.0})
        b = BlendshapeFrame.from_map(0.0, {"jawOpen": 1.0})
        blended = a.blend(b, 0.5)
        assert blended.weights[ARKIT_BLENDSHAPES.index("jawOpen")] == pytest.approx(0.5)

    def test_max_of_preserves_both(self) -> None:
        # A smile and an open jaw must coexist; averaging halves both.
        smile = BlendshapeFrame.from_map(0.0, {"mouthSmileLeft": 0.6})
        jaw = BlendshapeFrame.from_map(0.0, {"jawOpen": 0.8})
        combined = smile.max_of(jaw)
        assert combined.weights[ARKIT_BLENDSHAPES.index("mouthSmileLeft")] == pytest.approx(0.6)
        assert combined.weights[ARKIT_BLENDSHAPES.index("jawOpen")] == pytest.approx(0.8)


class TestVisemeExpansion:
    def test_every_viseme_has_an_expansion(self) -> None:
        assert set(VISEME_TO_BLENDSHAPES) == set(VISEMES)

    def test_expansion_names_are_real_blendshapes(self) -> None:
        for expansion in VISEME_TO_BLENDSHAPES.values():
            for name in expansion:
                assert name in ARKIT_BLENDSHAPES

    def test_bilabial_closes_the_mouth(self) -> None:
        frame = viseme_to_blendshapes(VisemeFrame.single(0.0, "PP"))
        assert frame.weights[ARKIT_BLENDSHAPES.index("mouthClose")] > 0.5

    def test_open_vowel_opens_the_jaw(self) -> None:
        frame = viseme_to_blendshapes(VisemeFrame.single(0.0, "aa"))
        assert frame.weights[ARKIT_BLENDSHAPES.index("jawOpen")] > 0.5

    def test_rounded_vowel_puckers(self) -> None:
        frame = viseme_to_blendshapes(VisemeFrame.single(0.0, "ou"))
        assert frame.weights[ARKIT_BLENDSHAPES.index("mouthPucker")] > 0.5

    def test_partial_weight_scales_the_expansion(self) -> None:
        full = viseme_to_blendshapes(VisemeFrame.single(0.0, "aa", 1.0))
        half = viseme_to_blendshapes(VisemeFrame.single(0.0, "aa", 0.5))
        index = ARKIT_BLENDSHAPES.index("jawOpen")
        assert half.weights[index] == pytest.approx(full.weights[index] / 2)

    def test_timestamp_is_preserved(self) -> None:
        assert viseme_to_blendshapes(VisemeFrame.single(1.25, "aa")).t == 1.25


class TestDominanceBlender:
    def spans(self) -> list[PhonemeSpan]:
        # "boo" — /b/ then /uː/
        return [PhonemeSpan("b", 0.0, 0.08), PhonemeSpan("uː", 0.08, 0.30)]

    def test_produces_frames_covering_the_duration(self) -> None:
        frames = DominanceBlender().blend(self.spans(), duration_s=0.3, fps=60)
        assert len(frames) == pytest.approx(18, abs=1)
        assert frames[0].t == 0.0

    def test_empty_spans_yield_a_neutral_frame(self) -> None:
        frames = DominanceBlender().blend([], duration_s=0.5)
        assert len(frames) == 1

    def test_weights_stay_in_range(self) -> None:
        frames = DominanceBlender().blend(self.spans(), duration_s=0.3, fps=60)
        assert all(0.0 <= w <= 1.0 for f in frames for w in f.weights)

    def test_anticipatory_coarticulation(self) -> None:
        # The lips are already rounding during the /b/, because the /uː/ has
        # wide dominance that reaches back. This is the whole point.
        frames = DominanceBlender().blend(self.spans(), duration_s=0.3, fps=100)
        pucker = ARKIT_BLENDSHAPES.index("mouthPucker")
        during_b = max(f.weights[pucker] for f in frames if f.t < 0.08)
        assert during_b > 0.05

    def test_consonants_still_reach_their_target(self) -> None:
        # Consonant dominance is higher than vowel dominance so a bilabial
        # closure actually closes rather than being averaged away.
        frames = DominanceBlender().blend(self.spans(), duration_s=0.3, fps=100)
        close = ARKIT_BLENDSHAPES.index("mouthClose")
        assert max(f.weights[close] for f in frames) > 0.3

    def test_wider_vowel_dominance_smears_more(self) -> None:
        narrow = DominanceBlender(vowel_width_ms=30).blend(self.spans(), 0.3, 100)
        wide = DominanceBlender(vowel_width_ms=200).blend(self.spans(), 0.3, 100)
        pucker = ARKIT_BLENDSHAPES.index("mouthPucker")
        early_narrow = max(f.weights[pucker] for f in narrow if f.t < 0.05)
        early_wide = max(f.weights[pucker] for f in wide if f.t < 0.05)
        assert early_wide > early_narrow


class TestSmoothing:
    def test_empty_input(self) -> None:
        assert smooth([]) == []

    def test_first_frame_is_preserved(self) -> None:
        frames = [BlendshapeFrame.from_map(0.0, {"jawOpen": 0.5})]
        assert smooth(frames)[0].weights == frames[0].weights

    def test_attack_is_faster_than_release(self) -> None:
        # Mouths open faster than they close.
        index = ARKIT_BLENDSHAPES.index("jawOpen")
        opening = smooth(
            [BlendshapeFrame.from_map(0.0, {}), BlendshapeFrame.from_map(0.1, {"jawOpen": 1.0})],
            attack=0.6,
            release=0.2,
        )
        closing = smooth(
            [BlendshapeFrame.from_map(0.0, {"jawOpen": 1.0}), BlendshapeFrame.from_map(0.1, {})],
            attack=0.6,
            release=0.2,
        )
        assert opening[1].weights[index] > 1 - closing[1].weights[index]

    def test_output_length_matches_input(self) -> None:
        frames = [BlendshapeFrame.from_map(i / 60, {"jawOpen": 0.5}) for i in range(10)]
        assert len(smooth(frames)) == 10


class TestMelFeatures:
    def test_mel_scale_roundtrip(self) -> None:
        for hz in (0.0, 100.0, 1000.0, 8000.0):
            assert mel_to_hz(hz_to_mel(hz)) == pytest.approx(hz, abs=0.1)

    def test_mel_scale_is_monotonic(self) -> None:
        assert hz_to_mel(100) < hz_to_mel(1000) < hz_to_mel(8000)

    def test_filterbank_shape(self) -> None:
        filters = mel_filterbank(n_mels=80, n_fft=1024, sample_rate=24_000)
        assert filters.shape == (80, 513)

    def test_filterbank_is_non_negative(self) -> None:
        assert (mel_filterbank(40, 512, 16_000) >= 0).all()

    def test_spectrogram_shape(self) -> None:
        audio = np.random.randn(24_000).astype(np.float32) * 0.1
        mel = log_mel_spectrogram(audio, sample_rate=24_000, n_mels=80, fps=60)
        assert mel.shape[1] == 80
        assert mel.shape[0] == pytest.approx(58, abs=3)

    def test_short_audio_is_padded(self) -> None:
        mel = log_mel_spectrogram(np.zeros(100, dtype=np.float32), sample_rate=24_000)
        assert mel.shape[0] >= 1

    def test_silence_gives_the_floor(self) -> None:
        mel = log_mel_spectrogram(np.zeros(24_000, dtype=np.float32), sample_rate=24_000)
        assert np.all(mel <= np.log(1e-10) + 1e-6)

    def test_louder_audio_gives_more_energy(self) -> None:
        quiet = log_mel_spectrogram(
            np.random.randn(24_000).astype(np.float32) * 0.01, sample_rate=24_000
        )
        loud = log_mel_spectrogram(
            np.random.randn(24_000).astype(np.float32) * 0.5, sample_rate=24_000
        )
        assert loud.mean() > quiet.mean()


class TestNeuralExtractor:
    def test_feature_window_shape(self) -> None:
        extractor = NeuralBlendshapeExtractor(context_frames=8, n_mels=80)
        features = extractor.extract_features(
            np.random.randn(24_000).astype(np.float32) * 0.1, 24_000, fps=60
        )
        assert features.shape[1:] == (17, 80)

    def test_edges_are_replicated_not_zero_padded(self) -> None:
        # A zero-padded edge looks like silence and produces a closed mouth at
        # the start of every clip.
        extractor = NeuralBlendshapeExtractor(context_frames=4, n_mels=40)
        audio = np.random.randn(24_000).astype(np.float32) * 0.3
        features = extractor.extract_features(audio, 24_000, fps=60)
        first = features[0]
        assert not np.allclose(first[0], 0.0)

    def test_falls_back_to_dominance_when_spans_are_given(self) -> None:
        extractor = NeuralBlendshapeExtractor()
        spans = [PhonemeSpan("aː", 0.0, 0.5)]
        frames = extractor.extract(
            np.zeros(12_000, dtype=np.float32), 24_000, fps=60, spans=spans
        )
        assert len(frames) > 1

    def test_no_model_and_no_spans_raises(self) -> None:
        with pytest.raises(NotImplementedError):
            NeuralBlendshapeExtractor().extract(np.zeros(1000, dtype=np.float32), 24_000)

    def test_loading_raises(self) -> None:
        with pytest.raises(NotImplementedError):
            NeuralBlendshapeExtractor().load()


class TestSpansFromPhonemes:
    def test_builds_contiguous_spans(self) -> None:
        spans = spans_from_phonemes(["a", "b"], [0.1, 0.2])
        assert spans[0].start == 0.0
        assert spans[0].end == pytest.approx(0.1)
        assert spans[1].start == pytest.approx(0.1)
        assert spans[1].end == pytest.approx(0.3)

    def test_start_offset(self) -> None:
        assert spans_from_phonemes(["a"], [0.1], start=1.0)[0].start == 1.0

    def test_mismatched_lengths_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            spans_from_phonemes(["a", "b"], [0.1])
