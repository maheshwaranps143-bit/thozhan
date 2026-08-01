"""Evaluation metrics: the difference between a demo and a result.

Every claim this project might make — "40% faster endpointing", "better Tanglish
than baseline" — is meaningless without a number attached to a named test set.
This module produces those numbers.

The Tanglish-specific problem
-----------------------------
Word error rate does not work on Tanglish. The same utterance transcribed as
"நான் meeting ku போறேன்" and "naan meeting ku poren" is *correct both times*,
but WER scores the second against the first at nearly 100%. Script choice is not
an error, and a metric that says it is will drive you to optimise the wrong
thing.

:func:`phoneme_error_rate` is the fix. Run both sides through
:mod:`thozhan.phonemes` and compare phoneme sequences. That is script-blind by
construction, and it is what you actually care about — whether the system heard
the right sounds.

WER is still reported, because it is what everyone else publishes and
comparability matters. It is just not the number to optimise.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Literal, Sequence

from thozhan.codemix import CodeMixProfile, code_mix_index
from thozhan.phonemes import g2p, strip_boundaries

Operation = Literal["hit", "substitution", "deletion", "insertion"]


# ---------------------------------------------------------------------------
# Edit distance
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AlignmentStep:
    """One aligned position between a reference and a hypothesis.

    Attributes:
        operation: What happened at this position.
        reference: The reference item, or None for an insertion.
        hypothesis: The hypothesis item, or None for a deletion.
    """

    operation: Operation
    reference: str | None
    hypothesis: str | None


def align(reference: Sequence[str], hypothesis: Sequence[str]) -> list[AlignmentStep]:
    """Align two sequences by minimum edit distance.

    Standard Levenshtein with backtracking. Substitution, deletion and insertion
    all cost 1, which is the convention WER and CER are defined against.

    Args:
        reference: Ground truth items — words, characters, or phonemes.
        hypothesis: Predicted items.

    Returns:
        The alignment, in reference order.
    """
    n, m = len(reference), len(hypothesis)
    # cost[i][j] = edit distance between reference[:i] and hypothesis[:j]
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        cost[i][0] = i
    for j in range(m + 1):
        cost[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                cost[i][j] = cost[i - 1][j - 1]
            else:
                cost[i][j] = 1 + min(
                    cost[i - 1][j - 1],  # substitution
                    cost[i - 1][j],      # deletion
                    cost[i][j - 1],      # insertion
                )

    steps: list[AlignmentStep] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and reference[i - 1] == hypothesis[j - 1]:
            steps.append(AlignmentStep("hit", reference[i - 1], hypothesis[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + 1:
            steps.append(AlignmentStep("substitution", reference[i - 1], hypothesis[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            steps.append(AlignmentStep("deletion", reference[i - 1], None))
            i -= 1
        else:
            steps.append(AlignmentStep("insertion", None, hypothesis[j - 1]))
            j -= 1

    steps.reverse()
    return steps


@dataclass(frozen=True, slots=True)
class ErrorRate:
    """Counted errors from one alignment.

    Attributes:
        hits: Correct items.
        substitutions: Wrong items.
        deletions: Reference items the hypothesis missed.
        insertions: Items the hypothesis invented.
        reference_length: Total reference items.
    """

    hits: int
    substitutions: int
    deletions: int
    insertions: int
    reference_length: int

    @property
    def errors(self) -> int:
        """Total edit operations."""
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        """Errors divided by reference length.

        Can exceed 1.0 when the hypothesis is much longer than the reference,
        which is exactly what happens when Whisper hallucinates on silence. That
        is a feature — a metric that caps at 1.0 hides the failure mode.
        """
        if self.reference_length == 0:
            return 0.0 if self.insertions == 0 else float("inf")
        return self.errors / self.reference_length

    @property
    def accuracy(self) -> float:
        """Hits divided by reference length, in [0, 1]."""
        if self.reference_length == 0:
            return 1.0
        return self.hits / self.reference_length

    @classmethod
    def from_alignment(cls, steps: Sequence[AlignmentStep]) -> "ErrorRate":
        """Count operations in an alignment."""
        counts = {"hit": 0, "substitution": 0, "deletion": 0, "insertion": 0}
        for step in steps:
            counts[step.operation] += 1
        return cls(
            hits=counts["hit"],
            substitutions=counts["substitution"],
            deletions=counts["deletion"],
            insertions=counts["insertion"],
            reference_length=counts["hit"] + counts["substitution"] + counts["deletion"],
        )

    def __str__(self) -> str:
        return (
            f"{self.rate:.1%} (S={self.substitutions} D={self.deletions} "
            f"I={self.insertions} N={self.reference_length})"
        )


# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------


def normalise_for_scoring(text: str) -> str:
    """Fold text before scoring: lowercase, strip punctuation, collapse spaces.

    Args:
        text: Raw text.

    Returns:
        Normalised text.
    """
    kept = [ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in text]
    return " ".join("".join(kept).split())


def word_error_rate(reference: str, hypothesis: str) -> ErrorRate:
    """Standard WER over normalised words.

    Reported for comparability with published numbers. For Tanglish, prefer
    :func:`phoneme_error_rate` — WER penalises script choice, which is not an
    error.

    Args:
        reference: Ground truth transcript.
        hypothesis: Predicted transcript.

    Returns:
        The counted error rate.
    """
    return ErrorRate.from_alignment(
        align(normalise_for_scoring(reference).split(), normalise_for_scoring(hypothesis).split())
    )


def character_error_rate(reference: str, hypothesis: str) -> ErrorRate:
    """Standard CER over normalised characters, spaces excluded.

    More informative than WER for Tamil, where a single agglutinated word
    carries what English spreads over four, so one wrong morpheme costs a whole
    word in WER.

    Args:
        reference: Ground truth transcript.
        hypothesis: Predicted transcript.

    Returns:
        The counted error rate.
    """
    ref = normalise_for_scoring(reference).replace(" ", "")
    hyp = normalise_for_scoring(hypothesis).replace(" ", "")
    return ErrorRate.from_alignment(align(list(ref), list(hyp)))


def phoneme_error_rate(reference: str, hypothesis: str) -> ErrorRate:
    """Script-blind error rate over phonemes.

    **The metric to optimise for Tanglish ASR.** Both sides go through
    :func:`thozhan.phonemes.g2p`, so "நான் போறேன்" and "naan poren" score as
    identical rather than as a total failure.

    The caveat is real: this measures error relative to *our own* phonemiser, so
    a systematic G2P bug shows up as suspiciously low error rather than as high
    error. Sanity-check against CER before trusting a big improvement.

    Args:
        reference: Ground truth transcript, either script.
        hypothesis: Predicted transcript, either script.

    Returns:
        The counted error rate.
    """
    ref = strip_boundaries(g2p(reference))
    hyp = strip_boundaries(g2p(hypothesis))
    return ErrorRate.from_alignment(align(ref, hyp))


@dataclass(frozen=True, slots=True)
class TranscriptionScore:
    """Every ASR metric for one utterance, so they can be compared directly.

    Attributes:
        wer: Word error rate.
        cer: Character error rate.
        per: Phoneme error rate — the one that matters here.
        cmi_reference: Code-mix index of the ground truth.
        cmi_hypothesis: Code-mix index of the prediction.
    """

    wer: ErrorRate
    cer: ErrorRate
    per: ErrorRate
    cmi_reference: float
    cmi_hypothesis: float

    @property
    def cmi_error(self) -> float:
        """Absolute CMI difference.

        Large values mean the recogniser is collapsing code-mixed speech towards
        one language — the exact failure Whisper's translate mode causes, and
        which WER alone will not reveal.
        """
        return abs(self.cmi_reference - self.cmi_hypothesis)

    @classmethod
    def compute(cls, reference: str, hypothesis: str) -> "TranscriptionScore":
        """Score one reference/hypothesis pair on every metric."""
        return cls(
            wer=word_error_rate(reference, hypothesis),
            cer=character_error_rate(reference, hypothesis),
            per=phoneme_error_rate(reference, hypothesis),
            cmi_reference=code_mix_index(reference),
            cmi_hypothesis=code_mix_index(hypothesis),
        )

    def summary(self) -> str:
        """One-line rendering."""
        return (
            f"WER={self.wer.rate:.1%} CER={self.cer.rate:.1%} "
            f"PER={self.per.rate:.1%} ΔCMI={self.cmi_error:.1f}"
        )


def corpus_score(pairs: Iterable[tuple[str, str]]) -> TranscriptionScore:
    """Aggregate scores across a corpus.

    Error counts are summed before dividing, not averaged per utterance. The
    difference matters: per-utterance averaging lets a single wrong two-word
    utterance count as much as a wrong twenty-word one.

    Args:
        pairs: ``(reference, hypothesis)`` tuples.

    Returns:
        Corpus-level metrics.
    """
    pairs = list(pairs)
    if not pairs:
        empty = ErrorRate(0, 0, 0, 0, 0)
        return TranscriptionScore(empty, empty, empty, 0.0, 0.0)

    def _sum(rates: list[ErrorRate]) -> ErrorRate:
        return ErrorRate(
            hits=sum(r.hits for r in rates),
            substitutions=sum(r.substitutions for r in rates),
            deletions=sum(r.deletions for r in rates),
            insertions=sum(r.insertions for r in rates),
            reference_length=sum(r.reference_length for r in rates),
        )

    scores = [TranscriptionScore.compute(ref, hyp) for ref, hyp in pairs]
    return TranscriptionScore(
        wer=_sum([s.wer for s in scores]),
        cer=_sum([s.cer for s in scores]),
        per=_sum([s.per for s in scores]),
        cmi_reference=CodeMixProfile.aggregate(r for r, _ in pairs).cmi,
        cmi_hypothesis=CodeMixProfile.aggregate(h for _, h in pairs).cmi,
    )


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LatencySummary:
    """Percentile summary of one timing series.

    p50 is what the system usually does; p90 is what the user remembers. Report
    both, and never report a mean — latency distributions are right-skewed and
    the mean hides the tail that ruins the experience.

    Attributes:
        name: What was measured.
        n: Sample count.
        p50: Median, seconds.
        p90: 90th percentile, seconds.
        p99: 99th percentile, seconds.
        worst: Maximum observed, seconds.
    """

    name: str
    n: int
    p50: float
    p90: float
    p99: float
    worst: float

    @classmethod
    def of(cls, name: str, values: Iterable[float]) -> "LatencySummary":
        """Summarise a series.

        Args:
            name: Label.
            values: Timings in seconds.

        Returns:
            The summary. All zeros for an empty series.
        """
        ordered = sorted(values)
        if not ordered:
            return cls(name, 0, 0.0, 0.0, 0.0, 0.0)

        def pick(q: float) -> float:
            index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
            return ordered[index]

        return cls(
            name=name,
            n=len(ordered),
            p50=pick(0.50),
            p90=pick(0.90),
            p99=pick(0.99),
            worst=ordered[-1],
        )

    def meets(self, budget_s: float, percentile: str = "p90") -> bool:
        """Whether this series stays inside a budget.

        Args:
            budget_s: Allowed time in seconds.
            percentile: Which percentile to test.

        Returns:
            True when the chosen percentile is at or under budget.
        """
        return getattr(self, percentile) <= budget_s

    def summary(self) -> str:
        """One-line rendering in milliseconds."""
        return (
            f"{self.name}: p50={self.p50 * 1000:.0f}ms p90={self.p90 * 1000:.0f}ms "
            f"p99={self.p99 * 1000:.0f}ms max={self.worst * 1000:.0f}ms (n={self.n})"
        )


# ---------------------------------------------------------------------------
# Turn detection
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class EndpointingScore:
    """Quality of a turn detector against labelled turn boundaries.

    Endpointing has an asymmetric cost that a single accuracy number hides.
    Cutting someone off mid-sentence is far worse than waiting an extra 200 ms,
    so ``cut_ins`` and ``latency_saved_s`` have to be read together — a detector
    that saves 400 ms while cutting off 5% of turns is worse than useless.

    Attributes:
        total: Turns evaluated.
        correct: Turns ended at the right moment, within tolerance.
        cut_ins: Turns ended while the user was still speaking.
        late: Turns ended more than tolerance after the user finished.
        latency_saved_s: Mean time saved versus the silence baseline.
    """

    total: int = 0
    correct: int = 0
    cut_ins: int = 0
    late: int = 0
    latency_saved_s: float = 0.0

    @property
    def cut_in_rate(self) -> float:
        """Fraction of turns that were interrupted. Keep this near zero."""
        return self.cut_ins / self.total if self.total else 0.0

    @property
    def accuracy(self) -> float:
        """Fraction of turns ended correctly."""
        return self.correct / self.total if self.total else 0.0

    def summary(self) -> str:
        """One-line rendering."""
        return (
            f"endpointing: acc={self.accuracy:.1%} cut-in={self.cut_in_rate:.1%} "
            f"saved={self.latency_saved_s * 1000:.0f}ms (n={self.total})"
        )


# ---------------------------------------------------------------------------
# Lip sync
# ---------------------------------------------------------------------------


def viseme_timing_accuracy(
    predicted: Sequence[tuple[float, str]],
    reference: Sequence[tuple[float, float, str]],
    tolerance_ms: float = 50.0,
) -> float:
    """Fraction of predicted viseme frames that match the reference at that time.

    A direct, interpretable substitute for SyncNet's LSE-D/LSE-C, which need a
    trained model and a rendered video. This needs neither, and it measures the
    thing that actually matters: is the right mouth shape on screen at the right
    moment.

    Args:
        predicted: ``(time_s, viseme)`` pairs from the extractor.
        reference: ``(start_s, end_s, viseme)`` spans from ground-truth
            alignment.
        tolerance_ms: How far outside a span a frame may fall and still count,
            absorbing frame-grid quantisation.

    Returns:
        Accuracy in [0, 1]. 0.0 when either input is empty.
    """
    if not predicted or not reference:
        return 0.0

    tolerance_s = tolerance_ms / 1000.0
    matches = 0

    for time_s, viseme in predicted:
        # Strict containment first. Falling straight to the tolerance window
        # lets a frame on a span boundary be captured by the *previous* span,
        # which scores every boundary frame as wrong.
        covering = [
            expected for start, end, expected in reference if start <= time_s <= end
        ]
        if not covering:
            covering = [
                expected
                for start, end, expected in reference
                if start - tolerance_s <= time_s <= end + tolerance_s
            ]
        if viseme in covering:
            matches += 1

    return matches / len(predicted)


def viseme_offset_ms(
    predicted: Sequence[tuple[float, str]],
    reference: Sequence[tuple[float, float, str]],
) -> float:
    """Mean signed timing offset between predicted and reference visemes.

    Separates a constant lag — which is trivially fixable by shifting the stream
    — from genuine misalignment, which is not. A large offset with high
    :func:`viseme_timing_accuracy` after correction means the extractor is fine
    and the playback clock is wrong.

    Args:
        predicted: ``(time_s, viseme)`` pairs.
        reference: ``(start_s, end_s, viseme)`` spans.

    Returns:
        Mean offset in milliseconds. Positive means the prediction lags. 0.0
        when nothing could be matched.
    """
    offsets: list[float] = []
    for time_s, viseme in predicted:
        candidates = [
            (start + end) / 2 for start, end, expected in reference if expected == viseme
        ]
        if candidates:
            nearest = min(candidates, key=lambda centre: abs(centre - time_s))
            offsets.append((time_s - nearest) * 1000.0)

    return statistics.fmean(offsets) if offsets else 0.0


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BenchmarkReport:
    """Everything one benchmark run produced.

    Attributes:
        name: Run label, usually a git ref or a config name.
        transcription: ASR scores, when the run included them.
        latencies: Per-stage latency summaries.
        endpointing: Turn detection scores, when evaluated.
        lipsync_accuracy: Viseme timing accuracy, when evaluated.
        notes: Free-form context — hardware, model versions, anything needed to
            interpret the numbers later.
    """

    name: str
    transcription: TranscriptionScore | None = None
    latencies: list[LatencySummary] = field(default_factory=list)
    endpointing: EndpointingScore | None = None
    lipsync_accuracy: float | None = None
    notes: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> str:
        """Serialise for storage and diffing between runs."""

        def encode(obj: object) -> object:
            if hasattr(obj, "__dataclass_fields__"):
                return {k: encode(v) for k, v in asdict(obj).items()}  # type: ignore[call-overload]
            if isinstance(obj, (list, tuple)):
                return [encode(o) for o in obj]
            return obj

        return json.dumps(encode(self), indent=2, default=str)

    def write(self, path: Path) -> None:
        """Write the report to disk, creating parent directories."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")

    def summary(self) -> str:
        """Multi-line human-readable rendering."""
        lines = [f"=== {self.name} ==="]
        if self.transcription:
            lines.append(f"  asr        {self.transcription.summary()}")
        for latency in self.latencies:
            lines.append(f"  {latency.summary()}")
        if self.endpointing:
            lines.append(f"  {self.endpointing.summary()}")
        if self.lipsync_accuracy is not None:
            lines.append(f"  lipsync    {self.lipsync_accuracy:.1%}")
        return "\n".join(lines)
