"""Streaming transcription: decode continuously, commit only what is stable.

The batch STT stage in :mod:`thozhan.stt` starts working when the user stops
talking. That wastes the entire duration of the utterance — the GPU sits idle
while someone speaks for three seconds, then does 300 ms of work that the user
waits for.

Streaming inverts that. The decoder runs repeatedly over a growing audio buffer
while the user is still talking, so by the time they stop, almost everything is
already transcribed. The problem is that a decoder run over incomplete audio
produces an unstable tail: the last few words routinely change once more audio
arrives.

LocalAgreement-n
----------------
The fix, from Liu et al. and used in UFAL's ``whisper_streaming``: run the
decoder repeatedly, and commit a word only once *n* consecutive hypotheses agree
on it. With ``n=2`` this means a word is emitted when two successive decoder
runs produce the same word at the same position. Unstable tails never get
committed because they change between runs.

The trade-off is latency versus stability: higher ``n`` means fewer retractions
and a longer delay before a word is final. ``n=2`` is the usual choice.

This module contains no model calls. The policy is pure logic over hypotheses
and is fully tested; only the decoder it drives is stubbed.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    Float32Array = NDArray[np.float32]
else:
    Float32Array = "NDArray[np.float32]"

log = logging.getLogger("thozhan.streaming")


@dataclass(frozen=True, slots=True)
class TimedWord:
    """One word with decoder-reported time bounds.

    Attributes:
        text: The word as the decoder emitted it, punctuation included.
        start: Start time in seconds, relative to the start of the utterance.
        end: End time in seconds.
        probability: Decoder confidence in [0, 1], when the backend reports it.
    """

    text: str
    start: float
    end: float
    probability: float | None = None

    def matches(self, other: "TimedWord", tolerance: float = 0.25) -> bool:
        """Whether two words from different decoder runs are the same word.

        Text must match after normalisation, and the start times must be within
        ``tolerance``. The timing check matters: Whisper will happily emit the
        same common word ("naan", "the") at a completely different position
        between runs, and treating those as agreement commits nonsense.

        Args:
            other: Word from another hypothesis.
            tolerance: Maximum start-time difference in seconds.

        Returns:
            True when the two refer to the same word occurrence.
        """
        return (
            normalise_word(self.text) == normalise_word(other.text)
            and abs(self.start - other.start) <= tolerance
        )


def normalise_word(word: str) -> str:
    """Fold a word for agreement comparison.

    Casing and edge punctuation flap between decoder runs even when the word is
    stable, so neither should block agreement. Internal characters are left
    alone — in romanised Tamil, an apostrophe or hyphen can be the whole
    difference between two words.

    Args:
        word: Raw decoder token.

    Returns:
        Lowercased text with leading and trailing punctuation stripped.
    """
    return word.strip().strip(".,!?;:\"'()[]{}…-—").lower()


class LocalAgreementPolicy:
    """Commits words once ``n`` consecutive hypotheses agree on them.

    Usage::

        policy = LocalAgreementPolicy(n=2)
        for hypothesis in decoder_runs:
            newly_final = policy.insert(hypothesis)
        tail = policy.flush()
    """

    def __init__(self, n: int = 2, timing_tolerance: float = 0.25) -> None:
        """Configure the policy.

        Args:
            n: How many consecutive hypotheses must agree. Must be at least 2 —
                ``n=1`` commits everything immediately, which is just batch
                decoding with extra steps.
            timing_tolerance: Passed to :meth:`TimedWord.matches`.

        Raises:
            ValueError: If ``n < 2``.
        """
        if n < 2:
            raise ValueError(f"LocalAgreement needs n >= 2, got {n}")
        self.n = n
        self.timing_tolerance = timing_tolerance
        self._hypotheses: deque[list[TimedWord]] = deque(maxlen=n)
        self._committed: list[TimedWord] = []

    @property
    def committed(self) -> list[TimedWord]:
        """Words committed so far, in order."""
        return list(self._committed)

    @property
    def committed_text(self) -> str:
        """Committed words joined into a string."""
        return " ".join(w.text for w in self._committed)

    @property
    def committed_until(self) -> float:
        """End time of the last committed word, or 0.0 if nothing is committed.

        This is where the audio buffer can safely be trimmed.
        """
        return self._committed[-1].end if self._committed else 0.0

    def insert(self, hypothesis: list[TimedWord]) -> list[TimedWord]:
        """Add a decoder hypothesis and return whatever became final.

        Args:
            hypothesis: Full word list from one decoder run over the whole
                buffer, including words already committed.

        Returns:
            Words committed by this call, in order. Empty until ``n``
            hypotheses have accumulated, and empty whenever the newest
            hypothesis disagrees with its predecessors past the commit point.
        """
        self._hypotheses.append(list(hypothesis))
        if len(self._hypotheses) < self.n:
            return []

        prefix = self._common_prefix()
        already = len(self._committed)
        if len(prefix) <= already:
            return []

        newly = prefix[already:]
        self._committed.extend(newly)
        log.debug("committed %d word(s): %s", len(newly), " ".join(w.text for w in newly))
        return newly

    def flush(self) -> list[TimedWord]:
        """Commit the remaining tail of the newest hypothesis.

        Call this once the utterance has ended. At that point there is no more
        audio to change the decoder's mind, so the stability guarantee that
        LocalAgreement provides is no longer needed and holding words back only
        adds latency.

        Returns:
            Words committed by this call.
        """
        if not self._hypotheses:
            return []
        newest = self._hypotheses[-1]
        newly = newest[len(self._committed) :]
        self._committed.extend(newly)
        return list(newly)

    def reset(self) -> None:
        """Clear all state, ready for the next utterance."""
        self._hypotheses.clear()
        self._committed.clear()

    def _common_prefix(self) -> list[TimedWord]:
        """Longest prefix on which every buffered hypothesis agrees.

        Returns:
            The agreed prefix, taken from the oldest hypothesis so that
            timestamps come from the run with the most surrounding context.
        """
        hypotheses = list(self._hypotheses)
        shortest = min(len(h) for h in hypotheses)
        reference = hypotheses[0]

        length = 0
        while length < shortest:
            word = reference[length]
            if not all(
                h[length].matches(word, self.timing_tolerance) for h in hypotheses[1:]
            ):
                break
            length += 1
        return reference[:length]


class StreamingDecoder(Protocol):
    """What :class:`StreamingTranscriber` needs from an STT backend.

    Deliberately narrower than :class:`thozhan.stt.SpeechToText`: streaming
    needs word-level timestamps, which not every backend exposes.
    """

    def decode_words(
        self, samples: "Float32Array", sample_rate: int, offset_s: float
    ) -> list[TimedWord]:
        """Decode a buffer into timestamped words.

        Args:
            samples: Mono float32 PCM.
            sample_rate: Samples per second.
            offset_s: Seconds of already-trimmed audio, added to every
                timestamp so they stay absolute across trims.

        Returns:
            Words in order.
        """
        ...


@dataclass(slots=True)
class StreamingTranscriber:
    """Drives a decoder over a growing buffer under a LocalAgreement policy.

    Feed audio as it arrives; get back words as they become final. The buffer is
    trimmed behind the commit point so that decode cost stays bounded no matter
    how long someone talks.

    Attributes:
        decoder: Backend to run.
        sample_rate: Rate of the incoming audio.
        policy: Agreement policy. Defaults to LocalAgreement-2.
        min_decode_s: Minimum audio to accumulate between decoder runs. Running
            more often than this burns GPU without producing new agreement.
        max_buffer_s: Buffer length above which a trim is forced even without a
            commit — a long stretch of unrecognisable audio must not grow the
            buffer without bound.
        keep_context_s: Audio retained behind the commit point when trimming.
            Whisper degrades badly when a buffer starts mid-word.
    """

    decoder: StreamingDecoder
    sample_rate: int = 16_000
    policy: LocalAgreementPolicy = field(default_factory=LocalAgreementPolicy)
    min_decode_s: float = 0.8
    max_buffer_s: float = 28.0
    keep_context_s: float = 1.5

    _buffer: list["Float32Array"] = field(default_factory=list, repr=False)
    _buffered_samples: int = 0
    _decoded_samples: int = 0
    _offset_s: float = 0.0

    @property
    def buffer_seconds(self) -> float:
        """Length of the unprocessed buffer in seconds."""
        return self._buffered_samples / self.sample_rate

    @property
    def pending_seconds(self) -> float:
        """Audio accumulated since the last decoder run."""
        return (self._buffered_samples - self._decoded_samples) / self.sample_rate

    def feed(self, samples: "Float32Array") -> list[TimedWord]:
        """Add audio and decode if enough has accumulated.

        Args:
            samples: Mono float32 PCM at ``sample_rate``.

        Returns:
            Words that became final as a result, possibly empty.
        """
        self._buffer.append(samples)
        self._buffered_samples += len(samples)

        if self.pending_seconds < self.min_decode_s:
            return []
        return self._decode()

    def finish(self) -> list[TimedWord]:
        """End the utterance: decode whatever is left, then flush the policy.

        Returns:
            Words committed by this call.
        """
        newly: list[TimedWord] = []
        if self.pending_seconds > 0:
            newly.extend(self._decode())
        newly.extend(self.policy.flush())
        return newly

    def reset(self) -> None:
        """Drop all audio and policy state, ready for the next utterance."""
        self._buffer.clear()
        self._buffered_samples = 0
        self._decoded_samples = 0
        self._offset_s = 0.0
        self.policy.reset()

    @property
    def text(self) -> str:
        """Everything committed so far."""
        return self.policy.committed_text

    def _decode(self) -> list[TimedWord]:
        """Run the decoder over the buffer and feed the result to the policy."""
        import numpy as np

        audio = np.concatenate(self._buffer) if self._buffer else np.zeros(0, np.float32)
        self._decoded_samples = len(audio)

        hypothesis = self.decoder.decode_words(audio, self.sample_rate, self._offset_s)
        newly = self.policy.insert(hypothesis)

        self._trim()
        return newly

    def _trim(self) -> None:
        """Discard audio that is safely behind the commit point.

        Trimming keeps ``keep_context_s`` of already-committed audio so the next
        decoder run does not start mid-word. When nothing has been committed but
        the buffer has grown past ``max_buffer_s``, trim anyway and accept the
        quality hit — an unbounded buffer means unbounded decode time, which is
        worse.
        """
        import numpy as np

        cut_s = self.policy.committed_until - self._offset_s - self.keep_context_s
        if cut_s <= 0 and self.buffer_seconds > self.max_buffer_s:
            cut_s = self.buffer_seconds - self.max_buffer_s / 2
            log.warning(
                "buffer exceeded %.0fs with nothing committed; force-trimming %.1fs",
                self.max_buffer_s,
                cut_s,
            )
        if cut_s <= 0:
            return

        cut_samples = int(cut_s * self.sample_rate)
        audio = np.concatenate(self._buffer)
        remaining = audio[cut_samples:]

        self._buffer = [remaining]
        self._buffered_samples = len(remaining)
        self._decoded_samples = len(remaining)
        self._offset_s += cut_samples / self.sample_rate


class WhisperStreamingDecoder:
    """Adapts whisper.cpp to the :class:`StreamingDecoder` protocol.

    Whisper is not a streaming model — every call re-decodes the whole buffer
    from scratch. LocalAgreement is what makes repeated whole-buffer decoding
    behave like a streaming system, at the cost of redundant compute. That cost
    is real: expect roughly ``buffer_seconds / min_decode_s`` times the work of
    a single batch decode.
    """

    def __init__(self, model: object, language: str = "ta") -> None:
        """Wrap a loaded whisper.cpp model.

        Args:
            model: A loaded ``pywhispercpp`` model.
            language: Language hint.
        """
        self.model = model
        self.language = language

    def decode_words(
        self, samples: "Float32Array", sample_rate: int, offset_s: float
    ) -> list[TimedWord]:
        """Decode with word timestamps.

        Args:
            samples: Mono float32 PCM.
            sample_rate: Must be 16000.
            offset_s: Added to every timestamp.

        Returns:
            Words in order.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: call the model with token_timestamps=True and max_len=1 so each
        # segment is a single word, then map segment t0/t1 (centiseconds in
        # whisper.cpp) to seconds and add offset_s.
        # TODO: whisper.cpp's word timestamps are approximate — they come from
        # cross-attention, not forced alignment. Check whether the drift is
        # inside LocalAgreementPolicy's timing_tolerance on real Tamil audio; if
        # not, raise the tolerance rather than tightening the decoder.
        # TODO: suppress the no-speech hallucination loop. Whisper emits
        # confident garbage ("Thank you.", subtitle credits) on silence, and
        # LocalAgreement will happily commit it if two runs agree. Gate on the
        # no_speech_prob the decoder reports.
        raise NotImplementedError("Streaming whisper.cpp decoding is not implemented yet")
