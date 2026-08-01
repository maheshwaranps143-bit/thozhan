"""Semantic endpointing: decide when the user has actually finished talking.

The naive approach — wait for N milliseconds of silence — is what
:mod:`thozhan.stt` does today, and it is the single largest fixed cost in the
latency budget. At ``silence_ms=700`` every turn pays 700 ms before the pipeline
starts, whether the user finished mid-thought or landed on a full stop.

Worse, it is wrong in both directions. Set it low and the assistant interrupts
someone who paused to think. Set it high and every exchange drags. There is no
value that is right, because silence duration is not the signal — *whether the
sentence is finished* is the signal, and that is knowable from the words.

Consider:

    "naan meeting ku poren"          finished, could cut at 200 ms
    "naan meeting ku poren, aana"    obviously not finished, wait
    "enna panra"                     finished, it is a question
    "adhu konjam"                    not finished, "konjam" modifies nothing yet

A silence timer treats all four identically. This module does not.

Three detectors, in increasing order of ability and cost:

* :class:`SilenceTurnDetector` — the current behaviour, kept as a baseline to
  measure the others against.
* :class:`HeuristicTurnDetector` — real, implemented, and Tanglish-aware. Uses
  trailing-word class, punctuation, transcript length, and energy decay.
* :class:`SmartTurnDetector` — wraps a trained classifier. Feature extraction is
  implemented; the model is not trained.

Nothing here is tuned. The weights in :class:`HeuristicTurnDetector` are
first guesses, and the whole point of :mod:`thozhan.metrics` is to replace them
with measured ones.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    Float32Array = NDArray[np.float32]
else:
    Float32Array = "NDArray[np.float32]"

log = logging.getLogger("thozhan.turn_detect")


# ---------------------------------------------------------------------------
# Lexical signals
# ---------------------------------------------------------------------------

ENGLISH_CONTINUATIONS: frozenset[str] = frozenset(
    {
        "and", "but", "or", "so", "because", "if", "when", "while", "that",
        "which", "who", "then", "also", "plus", "though", "although", "since",
        "unless", "until", "after", "before", "like", "means", "actually",
        "basically", "for", "with", "about", "of", "to", "in", "on", "at",
    }
)
"""English words that cannot end a sentence. Ending on one means more is coming."""

TAMIL_CONTINUATIONS: frozenset[str] = frozenset(
    {
        # Conjunctions and discourse connectives, romanised.
        "aana", "aanaa", "aanal", "anaa",          # but
        "apram", "appuram", "aprom", "appram",     # then, after that
        "adhanaala", "adhanala", "athanala",       # therefore
        "athaan", "adhaan", "thaan",               # emphatic; rarely final
        "appadi", "apdi", "ippadi", "ipdi",        # like this / like that
        "innum",                                    # still, more
        "illana", "illainaa", "illena",            # otherwise
        "mattum",                                   # only
        "kooda", "kuda",                            # also, even
        "epdi", "eppadi",                           # how — mid-clause use
        "enna",                                     # what — often mid-clause
        "ennana", "ennanna",                        # "what happened is..."
        "na", "naa", "nnaa",                        # conditional/quotative clitic
        "nu", "nnu",                                # quotative complementiser
        "vandhu", "vanthu",                         # discourse filler, "like"
        "yenna", "yen",                             # because / why
        "pinna", "pina",                            # then, afterwards
        "vera",                                     # else, other
        "romba",                                    # very — modifies what follows
        "konjam",                                   # a little — same
        "oru",                                      # a/one — needs a noun after
        "andha", "indha", "antha", "intha",         # that/this — needs a noun
    }
)
"""Romanised Tamil words that signal an unfinished clause.

The determiners and intensifiers at the end of this set matter most: ``oru``,
``andha``, ``romba`` and ``konjam`` are all syntactically incapable of ending an
utterance, so hearing one is near-certain evidence the speaker is mid-sentence.
"""

FILLERS: frozenset[str] = frozenset(
    {
        "um", "uh", "umm", "uhh", "er", "err", "mm", "mmm", "hmm", "hmmm",
        "ah", "aa", "aaa", "eh", "oh", "hm", "erm",
        "adhu", "athu", "idhu", "ithu",  # "that... this..." used as hesitation
    }
)
"""Hesitation markers. Ending on one means the speaker is thinking, not done."""

TERMINAL_PUNCTUATION: frozenset[str] = frozenset(".!?।")
"""Whisper's own guess that the sentence ended. Weak, but not worthless."""

TAMIL_FINAL_SUFFIXES: tuple[str, ...] = (
    # Finite verb endings — a word carrying one of these usually closes a clause.
    "ren", "raen", "reen", "ren.", "kiren", "kiraen",
    "nga", "unga", "ngal", "ngala",
    "aachu", "achu", "aacchu",
    "ittu", "itten", "ittaen", "ittanga",
    "laam", "lam",
    "iruken", "irukken", "irukku", "iruku",
    "poren", "poraen", "ponen",
    "sollu", "sollunga", "paaru", "paarunga",
    "illa", "illai", "aama", "aamaa", "sari", "seri",
)
"""Romanised Tamil verb and copula endings that typically close a clause."""


def _last_word(text: str) -> str:
    """Final word of a transcript, lowercased and stripped of punctuation."""
    words = text.strip().split()
    if not words:
        return ""
    return words[-1].strip(".,!?;:\"'()[]{}…-—").lower()


def _ends_with_finite_verb(word: str) -> bool:
    """Whether a romanised Tamil word carries a clause-closing suffix."""
    return any(word.endswith(suffix) for suffix in TAMIL_FINAL_SUFFIXES)


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TurnSignals:
    """Everything a detector is allowed to look at.

    Attributes:
        silence_ms: Trailing non-speech duration, from the VAD.
        partial_text: Transcript so far, from the streaming decoder. May be
            empty if STT has not committed anything yet.
        speech_ms: Total speech duration in this utterance.
        frame_energies: RMS per frame over roughly the last second, oldest
            first. Used for the falling-intonation cue.
        word_count: Words committed so far.
        decoder_confident: Whether the decoder reported reasonable confidence.
            A low-confidence tail is a reason to keep listening.
    """

    silence_ms: float
    partial_text: str = ""
    speech_ms: float = 0.0
    frame_energies: tuple[float, ...] = ()
    word_count: int = 0
    decoder_confident: bool = True

    @classmethod
    def from_transcript(cls, silence_ms: float, text: str, **kwargs: object) -> "TurnSignals":
        """Convenience constructor that derives ``word_count`` from the text."""
        return cls(
            silence_ms=silence_ms,
            partial_text=text,
            word_count=len(text.split()),
            **kwargs,  # type: ignore[arg-type]
        )

    def energy_slope(self) -> float:
        """Least-squares slope of the frame energies, normalised.

        Falling energy is a terminal cue in both Tamil and English: speakers
        drop pitch and volume at the end of a statement and hold them level when
        they intend to continue.

        Returns:
            Negative when energy is falling, positive when rising, 0.0 when
            there is not enough data to tell. Scaled so that values are roughly
            in [-1, 1] for normal speech.
        """
        n = len(self.frame_energies)
        if n < 4:
            return 0.0

        mean_x = (n - 1) / 2
        mean_y = sum(self.frame_energies) / n
        numerator = sum(
            (i - mean_x) * (e - mean_y) for i, e in enumerate(self.frame_energies)
        )
        denominator = sum((i - mean_x) ** 2 for i in range(n))
        if denominator == 0:
            return 0.0

        slope = numerator / denominator
        # Normalise by mean energy so the result is level-independent.
        return slope * n / mean_y if mean_y > 1e-6 else 0.0


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------


class TurnDetector(ABC):
    """Decides whether the user's turn is over."""

    threshold: float = 0.5

    @abstractmethod
    def probability_complete(self, signals: TurnSignals) -> float:
        """Estimate the probability that the utterance is finished.

        Args:
            signals: Everything known about the utterance so far.

        Returns:
            A probability in [0, 1].
        """
        raise NotImplementedError

    def should_end(self, signals: TurnSignals) -> bool:
        """Whether to close the turn now.

        Args:
            signals: Current signals.

        Returns:
            True when :meth:`probability_complete` clears ``threshold``.
        """
        return self.probability_complete(signals) >= self.threshold


@dataclass(slots=True)
class SilenceTurnDetector(TurnDetector):
    """Baseline: end the turn after a fixed stretch of silence.

    This is what a plain VAD gives you. It exists so the smarter detectors have
    something to be measured against — "40% faster" is only meaningful against a
    named baseline.

    Attributes:
        silence_ms: Silence required to end the turn.
    """

    silence_ms: float = 700.0
    threshold: float = 0.5

    def probability_complete(self, signals: TurnSignals) -> float:
        """Step function at ``silence_ms``."""
        return 1.0 if signals.silence_ms >= self.silence_ms else 0.0


@dataclass(slots=True)
class HeuristicTurnDetector(TurnDetector):
    """Lexical and prosodic endpointing, tuned for Tanglish.

    Starts from a silence-based prior and adjusts it using what was said. A
    transcript ending in ``aana`` ("but") suppresses the probability hard; one
    ending in a finite verb with falling energy raises it, letting the turn close
    several hundred milliseconds earlier than a timer would allow.

    Bounds keep it safe. Below ``min_silence_ms`` the answer is always "not
    done", so a mid-word pause can never trigger. Above ``max_silence_ms`` the
    answer is always "done", so a lexical misfire can never hang the assistant.

    Attributes:
        min_silence_ms: Floor. No amount of lexical evidence ends a turn sooner.
        max_silence_ms: Ceiling. No amount of lexical evidence delays past this.
        target_silence_ms: Silence at which a neutral utterance reaches p=0.5.
        steepness: Slope of the logistic prior. Higher is more decisive.
    """

    min_silence_ms: float = 120.0
    max_silence_ms: float = 900.0
    target_silence_ms: float = 450.0
    steepness: float = 0.012
    threshold: float = 0.5

    # Multiplicative adjustments in odds space. Untuned first guesses; see the
    # module docstring. Each is the factor applied to the odds of "complete".
    odds_continuation: float = 0.06
    """Ends on "aana", "oru", "and" — very strong evidence of more to come."""
    odds_filler: float = 0.15
    """Ends on "um", "adhu" — the speaker is thinking."""
    odds_terminal_punctuation: float = 2.5
    """Whisper put a full stop there."""
    odds_finite_verb: float = 2.0
    """Ends on a Tamil finite verb ending — clause is syntactically closed."""
    odds_very_short: float = 0.35
    """Two words or fewer, and not a known complete utterance."""
    odds_falling_energy: float = 1.8
    """Energy is dropping — terminal intonation."""
    odds_rising_energy: float = 0.6
    """Energy is climbing — the speaker is building to something."""
    odds_low_confidence: float = 0.5
    """The decoder is unsure, so the transcript evidence is unreliable."""

    def probability_complete(self, signals: TurnSignals) -> float:
        """Score the utterance.

        Args:
            signals: Current signals.

        Returns:
            Probability in [0, 1].
        """
        if signals.silence_ms < self.min_silence_ms:
            return 0.0
        if signals.silence_ms >= self.max_silence_ms:
            return 1.0

        prior = self._silence_prior(signals.silence_ms)
        odds = _to_odds(prior)

        for factor, reason in self._adjustments(signals):
            odds *= factor
            log.debug("turn detect: %s (x%.2f)", reason, factor)

        return _from_odds(odds)

    def _silence_prior(self, silence_ms: float) -> float:
        """Logistic prior from silence duration alone."""
        return 1.0 / (1.0 + math.exp(-self.steepness * (silence_ms - self.target_silence_ms)))

    def _adjustments(self, signals: TurnSignals) -> list[tuple[float, str]]:
        """Every multiplicative adjustment that applies, with its reason."""
        out: list[tuple[float, str]] = []
        text = signals.partial_text.strip()

        if not text:
            # No transcript yet: fall back to the silence prior alone.
            return out

        last = _last_word(text)

        if last in TAMIL_CONTINUATIONS or last in ENGLISH_CONTINUATIONS:
            out.append((self.odds_continuation, f"continuation word {last!r}"))
        elif last in FILLERS:
            out.append((self.odds_filler, f"filler {last!r}"))
        elif _ends_with_finite_verb(last):
            out.append((self.odds_finite_verb, f"finite verb ending {last!r}"))

        if text[-1] in TERMINAL_PUNCTUATION:
            out.append((self.odds_terminal_punctuation, "terminal punctuation"))

        if signals.word_count <= 2 and last not in _SHORT_COMPLETE:
            out.append((self.odds_very_short, "very short transcript"))

        slope = signals.energy_slope()
        if slope < -0.15:
            out.append((self.odds_falling_energy, "falling energy"))
        elif slope > 0.15:
            out.append((self.odds_rising_energy, "rising energy"))

        if not signals.decoder_confident:
            out.append((self.odds_low_confidence, "low decoder confidence"))

        return out


_SHORT_COMPLETE: frozenset[str] = frozenset(
    {
        "aama", "aamaa", "illa", "illai", "sari", "seri", "ok", "okay",
        "yes", "no", "vanakkam", "nandri", "thanks", "correct", "wrong",
        "enna", "epdi", "yaaru", "eppo", "enga",
    }
)
"""Short utterances that are nonetheless complete — mostly answers and questions.

Without this, "aama" (yes) would be penalised for being two words or fewer and
the assistant would sit waiting for a sentence that already ended.
"""


def _to_odds(p: float) -> float:
    """Probability to odds, clamped away from the asymptotes."""
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return p / (1.0 - p)


def _from_odds(odds: float) -> float:
    """Odds back to probability."""
    return odds / (1.0 + odds)


@dataclass(slots=True)
class SmartTurnDetector(TurnDetector):
    """Wraps a trained endpointing classifier.

    The open implementations of this — Smart Turn v2 from the Pipecat project,
    LiveKit's turn detector — take raw audio and/or the partial transcript and
    output a completion probability directly. They beat any hand-written rule
    set, because turn-taking cues are prosodic in ways that do not survive
    transcription.

    Feature extraction below is real. The model is not trained, and no
    Tanglish-appropriate checkpoint exists — every published turn detector is
    trained on English or on multilingual data that does not include code-mixed
    Tamil. Training one is a roadmap item; see ``scripts/finetune_turn.py``.

    Attributes:
        model_path: ONNX checkpoint.
        fallback: Detector used until the model is loaded, so the pipeline still
            runs. Defaults to the heuristic.
    """

    model_path: Path | None = None
    fallback: TurnDetector = field(default_factory=HeuristicTurnDetector)
    threshold: float = 0.5
    _session: object | None = field(default=None, repr=False)

    FEATURE_NAMES: ClassVar[tuple[str, ...]] = (
        "silence_s", "speech_s", "word_count", "energy_slope",
        "ends_tamil_continuation", "ends_english_continuation", "ends_filler",
        "ends_finite_verb", "terminal_punctuation", "short_complete",
        "decoder_confident",
    )
    """Names matching :meth:`extract_features`, for training-set column headers.

    ``ClassVar`` matters here: a plain annotation on a ``slots=True`` dataclass
    becomes a slot descriptor rather than a class constant.
    """

    def load(self) -> None:
        """Load the ONNX model.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: self._session = onnxruntime.InferenceSession(
        #     str(self.model_path), providers=["CUDAExecutionProvider"])
        # TODO: keep this on CPU unless it measurably matters. The model is tiny
        # and a CUDA context switch away from the LLM costs more than the
        # inference saves.
        raise NotImplementedError("Turn detector model loading is not implemented yet")

    def probability_complete(self, signals: TurnSignals) -> float:
        """Run the classifier, or the fallback when no model is loaded.

        Args:
            signals: Current signals.

        Returns:
            Probability in [0, 1].
        """
        if self._session is None:
            return self.fallback.probability_complete(signals)
        # TODO: features = self.extract_features(signals); run the session.
        raise NotImplementedError("Turn detector inference is not implemented yet")

    def extract_features(self, signals: TurnSignals) -> list[float]:
        """Build the feature vector the classifier consumes.

        Implemented so that training data can be generated from logged sessions
        before any model exists — the recorder in :mod:`thozhan.metrics` writes
        these alongside the ground-truth label of whether the user actually had
        finished.

        Args:
            signals: Current signals.

        Returns:
            A fixed-length feature vector.
        """
        text = signals.partial_text.strip()
        last = _last_word(text)
        return [
            signals.silence_ms / 1000.0,
            signals.speech_ms / 1000.0,
            float(signals.word_count),
            signals.energy_slope(),
            float(last in TAMIL_CONTINUATIONS),
            float(last in ENGLISH_CONTINUATIONS),
            float(last in FILLERS),
            float(_ends_with_finite_verb(last)),
            float(bool(text) and text[-1] in TERMINAL_PUNCTUATION),
            float(last in _SHORT_COMPLETE),
            float(signals.decoder_confident),
        ]
