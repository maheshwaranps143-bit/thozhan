"""Neural facial animation: audio in, ARKit blendshape weights out.

The 15-viseme table in :mod:`thozhan.visemes` is the 2005 approach. It maps each
phoneme to one mouth shape independently, which means it cannot express three
things that matter:

* **Coarticulation.** The mouth in "boo" is already rounded during the /b/,
  because it is anticipating the /uː/. A per-phoneme table cannot know that.
* **Emphasis.** A stressed syllable opens wider. Same phoneme, different mouth.
* **Everything above the mouth.** Brows, cheeks, eyelids all move with speech.

Two answers here, and both are better than the table:

* :class:`DominanceBlender` — Cohen-Massaro dominance functions. A classical
  method, fully implemented, that produces real coarticulation from phoneme
  spans by letting each segment's influence spread into its neighbours with a
  learned falloff. No model required.
* :class:`NeuralBlendshapeExtractor` — mel spectrogram to 52 ARKit blendshapes.
  This is what NVIDIA Audio2Face and the open NeuroSync models do. Feature
  extraction is implemented; the model is not trained.

Training data is the one part of this project where the data problem is easy:
the TTS stage generates unlimited audio with known phoneme alignments, so a
supervised set can be produced by running :class:`DominanceBlender` over
synthesised speech and using its output as weak labels, then refining. That is
strictly easier than the Tanglish corpus problem and should be done first.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    Float32Array = NDArray[np.float32]
else:
    Float32Array = "NDArray[np.float32]"

from thozhan.phonemes import Phoneme, describe, phoneme_to_viseme
from thozhan.visemes import VISEMES, PhonemeSpan, VisemeFrame

log = logging.getLogger("thozhan.blendshapes")


# ---------------------------------------------------------------------------
# ARKit blendshapes
# ---------------------------------------------------------------------------

ARKIT_BLENDSHAPES: tuple[str, ...] = (
    # Eyes
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft",
    "eyeLookUpLeft", "eyeSquintLeft", "eyeWideLeft",
    "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight",
    "eyeLookUpRight", "eyeSquintRight", "eyeWideRight",
    # Jaw
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    # Mouth
    "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    # Brows
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    # Cheeks and nose
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "noseSneerLeft", "noseSneerRight",
    # Tongue
    "tongueOut",
)
"""The 52 ARKit blendshapes. Standard across iPhone face capture, Ready Player
Me, MetaHuman and most rigged GLB heads, which is why they are the target rather
than a bespoke set."""

BLENDSHAPE_INDEX: dict[str, int] = {name: i for i, name in enumerate(ARKIT_BLENDSHAPES)}

VISEME_TO_BLENDSHAPES: dict[str, dict[str, float]] = {
    # Each viseme expands into the blendshapes that produce it. Weights are
    # articulatory: "PP" closes the lips and shuts the jaw, "ou" purses and
    # funnels. These are hand-set from the ARKit reference poses and are the
    # bridge that lets the existing viseme pipeline drive a 52-shape rig.
    "sil": {"jawOpen": 0.02},
    "PP": {"mouthClose": 0.9, "mouthPressLeft": 0.4, "mouthPressRight": 0.4, "jawOpen": 0.02},
    "FF": {"mouthFunnel": 0.2, "mouthRollLower": 0.6, "mouthUpperUpLeft": 0.25,
           "mouthUpperUpRight": 0.25, "jawOpen": 0.12},
    "TH": {"tongueOut": 0.35, "jawOpen": 0.22, "mouthLowerDownLeft": 0.2,
           "mouthLowerDownRight": 0.2},
    "DD": {"jawOpen": 0.25, "mouthShrugUpper": 0.2, "tongueOut": 0.1},
    "kk": {"jawOpen": 0.28, "mouthShrugLower": 0.15},
    "CH": {"mouthPucker": 0.5, "mouthFunnel": 0.35, "jawOpen": 0.18},
    "SS": {"jawOpen": 0.1, "mouthStretchLeft": 0.35, "mouthStretchRight": 0.35,
           "mouthPressLeft": 0.2, "mouthPressRight": 0.2},
    "nn": {"jawOpen": 0.16, "mouthClose": 0.25, "tongueOut": 0.08},
    "RR": {"mouthPucker": 0.4, "mouthFunnel": 0.3, "jawOpen": 0.2},
    "aa": {"jawOpen": 0.75, "mouthStretchLeft": 0.15, "mouthStretchRight": 0.15},
    "E":  {"jawOpen": 0.4, "mouthStretchLeft": 0.4, "mouthStretchRight": 0.4,
           "mouthSmileLeft": 0.15, "mouthSmileRight": 0.15},
    "ih": {"jawOpen": 0.22, "mouthStretchLeft": 0.3, "mouthStretchRight": 0.3},
    "oh": {"jawOpen": 0.45, "mouthFunnel": 0.5, "mouthPucker": 0.3},
    "ou": {"jawOpen": 0.18, "mouthPucker": 0.8, "mouthFunnel": 0.55},
}
"""Viseme to ARKit blendshape expansion.

Tamil retroflexes are worth a note: ``DD`` carries a small ``tongueOut`` weight
because Tamil ட and ண curl the tongue tip visibly further back than their
English counterparts. It is a small effect and this is a crude way to render it,
but leaving it at zero makes Tamil look like English being mouthed.
"""


@dataclass(slots=True)
class BlendshapeFrame:
    """Full facial pose at one instant.

    Attributes:
        t: Seconds from the start of the reply.
        weights: Weight per blendshape, in :data:`ARKIT_BLENDSHAPES` order.
    """

    t: float
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.weights) != len(ARKIT_BLENDSHAPES):
            raise ValueError(
                f"expected {len(ARKIT_BLENDSHAPES)} weights, got {len(self.weights)}"
            )

    @classmethod
    def neutral(cls, t: float) -> "BlendshapeFrame":
        """A resting face."""
        return cls(t=t, weights=tuple(0.0 for _ in ARKIT_BLENDSHAPES))

    @classmethod
    def from_map(cls, t: float, weights: dict[str, float]) -> "BlendshapeFrame":
        """Build from a sparse name-to-weight mapping.

        Args:
            t: Timestamp.
            weights: Blendshape names to weights. Unknown names are ignored, so
                a rig with extra shapes does not break anything.

        Returns:
            The frame.
        """
        values = [0.0] * len(ARKIT_BLENDSHAPES)
        for name, weight in weights.items():
            index = BLENDSHAPE_INDEX.get(name)
            if index is not None:
                values[index] = max(0.0, min(1.0, weight))
        return cls(t=t, weights=tuple(values))

    def to_wire(self, threshold: float = 0.01) -> dict[str, object]:
        """Serialise for the websocket, omitting near-zero weights.

        Args:
            threshold: Weights at or below this are dropped. At 60 fps over 52
                shapes, sending the zeros triples the message size for nothing.

        Returns:
            A dict the browser applies to ``morphTargetDictionary``.
        """
        return {
            "t": round(self.t, 4),
            "w": {
                name: round(weight, 3)
                for name, weight in zip(ARKIT_BLENDSHAPES, self.weights)
                if weight > threshold
            },
        }

    def blend(self, other: "BlendshapeFrame", alpha: float) -> "BlendshapeFrame":
        """Linear interpolation towards another frame.

        Args:
            other: Target pose.
            alpha: 0.0 keeps this frame, 1.0 becomes ``other``.

        Returns:
            The interpolated frame, timestamped from this one.
        """
        return BlendshapeFrame(
            t=self.t,
            weights=tuple(
                a + (b - a) * alpha for a, b in zip(self.weights, other.weights)
            ),
        )

    def max_of(self, other: "BlendshapeFrame") -> "BlendshapeFrame":
        """Per-shape maximum with another frame.

        The right combiner for layering an expression over speech: a smile and
        an open jaw should coexist, and averaging them halves both.

        Args:
            other: Frame to combine with.

        Returns:
            The combined frame.
        """
        return BlendshapeFrame(
            t=self.t, weights=tuple(max(a, b) for a, b in zip(self.weights, other.weights))
        )


def viseme_to_blendshapes(frame: VisemeFrame) -> BlendshapeFrame:
    """Expand a viseme frame into ARKit blendshapes.

    Lets the existing viseme pipeline drive a 52-shape rig without changing
    anything upstream. Contributions from simultaneously-active visemes combine
    by maximum rather than sum, so two half-weight visemes do not add up to a
    face pulling an impossible expression.

    Args:
        frame: Viseme weights.

    Returns:
        The equivalent blendshape pose.
    """
    combined: dict[str, float] = {}

    for viseme, weight in zip(VISEMES, frame.weights):
        if weight <= 0.001:
            continue
        for name, base in VISEME_TO_BLENDSHAPES.get(viseme, {}).items():
            combined[name] = max(combined.get(name, 0.0), base * weight)

    return BlendshapeFrame.from_map(frame.t, combined)


# ---------------------------------------------------------------------------
# Coarticulation
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DominanceBlender:
    """Cohen-Massaro dominance blending. Real coarticulation, no model needed.

    Each phoneme gets a dominance function — a bell curve over time centred on
    its span. At any instant, the mouth pose is the dominance-weighted average
    of every nearby phoneme's target pose. Consonants have narrow, tall
    dominance; vowels have wide, lower dominance.

    That single asymmetry produces the effect the phoneme table cannot: the /uː/
    in "boo" has wide dominance that reaches back across the /b/, so the lips are
    already rounding during the closure. Which is what real mouths do.

    Attributes:
        vowel_width_ms: Dominance half-width for vowels. Wider means more
            anticipation and a smoother, mushier mouth.
        consonant_width_ms: Half-width for consonants. Narrow keeps stops crisp.
        vowel_magnitude: Peak dominance of vowels.
        consonant_magnitude: Peak dominance of consonants. Higher than vowels
            because a bilabial closure must win over a neighbouring vowel or the
            lips never actually shut.
    """

    vowel_width_ms: float = 110.0
    consonant_width_ms: float = 55.0
    vowel_magnitude: float = 1.0
    consonant_magnitude: float = 1.6

    def blend(
        self, spans: Sequence[PhonemeSpan], duration_s: float, fps: int = 60
    ) -> list[BlendshapeFrame]:
        """Produce coarticulated frames from phoneme spans.

        Args:
            spans: Time-ordered phoneme spans covering the clip.
            duration_s: Total clip duration.
            fps: Output frame rate.

        Returns:
            Frames covering the whole duration.
        """
        if not spans:
            return [BlendshapeFrame.neutral(0.0)]

        targets = [self._target(span) for span in spans]
        params = [self._dominance_params(span) for span in spans]
        centres = [(span.start + span.end) / 2 for span in spans]

        frames: list[BlendshapeFrame] = []
        count = max(1, int(math.ceil(duration_s * fps)))

        for i in range(count):
            t = i / fps
            accumulated: dict[str, float] = {}
            total_dominance = 0.0

            for target, (magnitude, width_s), centre in zip(targets, params, centres):
                distance = abs(t - centre)
                if distance > width_s * 3:
                    continue  # negligible; skip the exp
                dominance = magnitude * math.exp(-((distance / width_s) ** 2))
                if dominance < 1e-4:
                    continue

                total_dominance += dominance
                for name, weight in target.items():
                    accumulated[name] = accumulated.get(name, 0.0) + weight * dominance

            if total_dominance > 0:
                accumulated = {k: v / total_dominance for k, v in accumulated.items()}

            frames.append(BlendshapeFrame.from_map(t, accumulated))

        return frames

    def _target(self, span: PhonemeSpan) -> dict[str, float]:
        """Blendshape pose this phoneme is aiming at."""
        viseme = phoneme_to_viseme(span.phoneme)
        return dict(VISEME_TO_BLENDSHAPES.get(viseme, VISEME_TO_BLENDSHAPES["sil"]))

    def _dominance_params(self, span: PhonemeSpan) -> tuple[float, float]:
        """Magnitude and half-width in seconds for one phoneme."""
        info = describe(span.phoneme)
        if info.manner == "vowel":
            return self.vowel_magnitude, self.vowel_width_ms / 1000.0
        return self.consonant_magnitude, self.consonant_width_ms / 1000.0


# ---------------------------------------------------------------------------
# Mel features
# ---------------------------------------------------------------------------


def hz_to_mel(hz: float) -> float:
    """Convert hertz to mels on the HTK scale."""
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    """Convert mels to hertz on the HTK scale."""
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    n_mels: int, n_fft: int, sample_rate: int, fmin: float = 0.0, fmax: float | None = None
) -> "Float32Array":
    """Build a triangular mel filterbank matrix.

    Args:
        n_mels: Number of mel bands.
        n_fft: FFT size.
        sample_rate: Audio sample rate.
        fmin: Lowest frequency.
        fmax: Highest frequency. Defaults to Nyquist.

    Returns:
        Shape ``(n_mels, n_fft // 2 + 1)``.
    """
    import numpy as np

    fmax = fmax if fmax is not None else sample_rate / 2
    n_bins = n_fft // 2 + 1

    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = np.array([mel_to_hz(m) for m in mel_points])
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    bin_points = np.clip(bin_points, 0, n_bins - 1)

    filters = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(n_mels):
        left, centre, right = bin_points[m], bin_points[m + 1], bin_points[m + 2]
        for k in range(left, centre):
            if centre > left:
                filters[m, k] = (k - left) / (centre - left)
        for k in range(centre, right):
            if right > centre:
                filters[m, k] = (right - k) / (right - centre)

    return filters


def log_mel_spectrogram(
    samples: "Float32Array",
    sample_rate: int = 24_000,
    n_mels: int = 80,
    n_fft: int = 1024,
    hop_length: int | None = None,
    fps: int = 60,
) -> "Float32Array":
    """Compute a log-mel spectrogram aligned to the output frame rate.

    Implemented with numpy rather than librosa so that the animation path adds
    no dependency. The hop length defaults to exactly one output frame, which
    means one spectrogram column per blendshape frame and no resampling.

    Args:
        samples: Mono float32 PCM.
        sample_rate: Rate of ``samples``.
        n_mels: Mel bands.
        n_fft: FFT size.
        hop_length: Samples between frames. Defaults to ``sample_rate / fps``.
        fps: Target frame rate, used when ``hop_length`` is not given.

    Returns:
        Shape ``(n_frames, n_mels)``, natural log of mel energy.
    """
    import numpy as np

    hop = hop_length if hop_length is not None else int(sample_rate / fps)
    if len(samples) < n_fft:
        samples = np.pad(samples, (0, n_fft - len(samples)))

    window = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(samples) - n_fft) // hop

    spectrogram = np.empty((n_frames, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_frames):
        frame = samples[i * hop : i * hop + n_fft] * window
        spectrogram[i] = np.abs(np.fft.rfft(frame)) ** 2

    filters = mel_filterbank(n_mels, n_fft, sample_rate)
    mel = spectrogram @ filters.T
    return np.log(np.maximum(mel, 1e-10)).astype(np.float32)


# ---------------------------------------------------------------------------
# Neural extractor
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class NeuralBlendshapeExtractor:
    """Predicts ARKit blendshapes directly from audio.

    The right long-term answer. A model that sees acoustic context gets
    coarticulation, emphasis and speaker-dependent articulation for free, and
    handles Tamil retroflexes correctly instead of approximating them — because
    it never had to decide which of 15 boxes a retroflex belongs in.

    Feature extraction below is implemented. The model is not trained, and no
    checkpoint exists.

    Training this is the most tractable ML task in the project, and worth doing
    before the Tanglish corpus: the TTS stage generates unlimited audio with
    exactly known phoneme timings, so :class:`DominanceBlender` can produce weak
    labels at any volume. See ``scripts/finetune_blendshapes.py``.

    Attributes:
        model_path: ONNX checkpoint.
        context_frames: Frames of acoustic context on each side of the target.
            Coarticulation reaches roughly 150 ms, so 8 frames at 60 fps is
            about right.
        n_mels: Mel bands per frame.
        fallback: Used until a model is loaded, so the avatar still moves.
    """

    model_path: Path | None = None
    context_frames: int = 8
    n_mels: int = 80
    fallback: DominanceBlender = field(default_factory=DominanceBlender)
    _session: object | None = field(default=None, repr=False)

    def load(self) -> None:
        """Load the ONNX model.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: onnxruntime.InferenceSession(self.model_path). The model is
        # small — a few conv layers over the mel window — so CPU is fine and
        # avoids contending with the LLM for the GPU.
        raise NotImplementedError("Neural blendshape model loading is not implemented yet")

    def extract_features(
        self, samples: "Float32Array", sample_rate: int, fps: int = 60
    ) -> "Float32Array":
        """Build the windowed mel features the model consumes.

        Implemented, and useful before any model exists: it is what generates
        the training set's inputs.

        Args:
            samples: Mono float32 PCM.
            sample_rate: Rate of ``samples``.
            fps: Output frame rate.

        Returns:
            Shape ``(n_frames, 2 * context_frames + 1, n_mels)``. Edges are
            replicated rather than zero-padded — a zero-padded edge looks like
            silence to the model and produces a closed mouth at the start of
            every clip.
        """
        import numpy as np

        mel = log_mel_spectrogram(
            samples, sample_rate=sample_rate, n_mels=self.n_mels, fps=fps
        )
        n_frames = len(mel)
        window = 2 * self.context_frames + 1

        padded = np.pad(mel, ((self.context_frames, self.context_frames), (0, 0)), mode="edge")
        windows = np.empty((n_frames, window, self.n_mels), dtype=np.float32)
        for i in range(n_frames):
            windows[i] = padded[i : i + window]

        return windows

    def extract(
        self, samples: "Float32Array", sample_rate: int, fps: int = 60,
        spans: Sequence[PhonemeSpan] | None = None,
    ) -> list[BlendshapeFrame]:
        """Predict blendshape frames for a clip.

        Args:
            samples: Mono float32 PCM.
            sample_rate: Rate of ``samples``.
            fps: Output frame rate.
            spans: Phoneme spans, used only by the fallback.

        Returns:
            One frame per output tick.

        Raises:
            NotImplementedError: When no model is loaded and no spans were given
                for the fallback to work from.
        """
        if self._session is None:
            if spans is None:
                raise NotImplementedError(
                    "Neural blendshape inference is not implemented, and the "
                    "dominance fallback needs phoneme spans"
                )
            duration_s = len(samples) / sample_rate
            return self.fallback.blend(spans, duration_s, fps)

        # TODO: features = self.extract_features(...); run the session; clamp
        # outputs to [0, 1] — an unconstrained regression head will overshoot
        # and produce a face turning inside out.
        raise NotImplementedError("Neural blendshape inference is not implemented yet")


def smooth(
    frames: Sequence[BlendshapeFrame], attack: float = 0.55, release: float = 0.25
) -> list[BlendshapeFrame]:
    """Apply asymmetric smoothing to a frame sequence.

    Mouths open faster than they close. A single symmetric filter either makes
    stops mushy or makes the jaw chatter; separate attack and release rates give
    both crisp onsets and natural decay.

    Args:
        frames: Input frames, time-ordered.
        attack: Interpolation rate when a weight is increasing. Higher is
            snappier.
        release: Rate when decreasing. Lower is smoother.

    Returns:
        Smoothed frames.
    """
    if not frames:
        return []

    out = [frames[0]]
    current = list(frames[0].weights)

    for frame in frames[1:]:
        for i, target in enumerate(frame.weights):
            rate = attack if target > current[i] else release
            current[i] += (target - current[i]) * rate
        out.append(BlendshapeFrame(t=frame.t, weights=tuple(current)))

    return out


def spans_from_phonemes(
    phonemes: Sequence[Phoneme], durations: Sequence[float], start: float = 0.0
) -> list[PhonemeSpan]:
    """Turn a phoneme sequence and its durations into spans.

    Args:
        phonemes: The sequence.
        durations: Duration in seconds for each phoneme.
        start: Time of the first phoneme.

    Returns:
        Time-ordered spans.

    Raises:
        ValueError: If the two sequences differ in length.
    """
    if len(phonemes) != len(durations):
        raise ValueError(
            f"{len(phonemes)} phonemes but {len(durations)} durations"
        )

    spans: list[PhonemeSpan] = []
    t = start
    for phoneme, duration in zip(phonemes, durations):
        spans.append(PhonemeSpan(phoneme=phoneme, start=t, end=t + duration))
        t += duration
    return spans
