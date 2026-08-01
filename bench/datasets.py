"""The Tanglish corpus format, and tools for building one.

There is no public Tanglish speech dataset. Not a small one — none. Every
decision in this project's Tamil handling is therefore a guess, and will stay a
guess until someone records, transcribes and releases one.

This module defines the format that corpus should take and the tooling to
validate, split and analyse it. The data itself cannot be produced here; it
needs people speaking into microphones. What can be produced is everything
around it, so that collection can start immediately and the analysis is ready
when the recordings arrive.

Format
------
One JSON object per line (JSONL), one line per utterance::

    {"id": "spk01-0042",
     "audio": "audio/spk01/0042.wav",
     "text": "naan meeting ku poren, apram call panren",
     "text_tamil": "நான் meeting கு போறேன், அப்பறம் call பண்றேன்",
     "speaker": "spk01",
     "duration_s": 3.2,
     "split": "train",
     "dialect": "chennai",
     "recording": "quiet-room"}

``text`` is the romanised form and is required. ``text_tamil`` is the
Tamil-script form and is optional but valuable — a corpus with both is what
makes the transliteration half of :mod:`thozhan.phonemes` trainable rather than
rule-based.

Why both transcriptions
-----------------------
The single most useful property this corpus can have is *parallel script*. A
model trained on romanised targets produces consistent romanised output, which
eliminates :func:`thozhan.stt.normalise_tanglish` entirely. Having the Tamil
script alongside it means the same corpus also trains the reverse direction, and
gives an exact reference for evaluating G2P.
"""

from __future__ import annotations

import json
import logging
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Literal

from thozhan.codemix import CodeMixProfile, code_mix_index, switch_point_fraction

log = logging.getLogger("bench.datasets")

Split = Literal["train", "dev", "test"]


class ManifestError(ValueError):
    """Raised when a manifest is malformed or internally inconsistent."""


@dataclass(slots=True)
class Record:
    """One utterance in the corpus.

    Attributes:
        id: Unique identifier, conventionally ``{speaker}-{index}``.
        audio: Path to the audio, relative to the manifest's directory.
        text: Romanised transcript. Required.
        text_tamil: Tamil-script transcript, when available.
        speaker: Speaker identifier. Required, because splits must be
            speaker-disjoint.
        duration_s: Audio duration.
        split: Which partition this belongs to.
        dialect: Regional variety, when known. Chennai and Madurai Tanglish
            differ enough to be worth stratifying over.
        recording: Recording condition — "quiet-room", "street", "phone". A
            corpus recorded only in quiet rooms produces a system that only
            works in quiet rooms.
        notes: Anything else worth keeping.
    """

    id: str
    audio: str
    text: str
    speaker: str
    duration_s: float = 0.0
    text_tamil: str | None = None
    split: Split = "train"
    dialect: str | None = None
    recording: str | None = None
    notes: str | None = None

    @property
    def cmi(self) -> float:
        """Code-mix index of the romanised transcript."""
        return code_mix_index(self.text)

    @property
    def spf(self) -> float:
        """Switch-point fraction of the romanised transcript."""
        return switch_point_fraction(self.text)

    def validate(self, root: Path | None = None) -> list[str]:
        """Check this record for problems.

        Args:
            root: Directory the ``audio`` path is relative to. When given, the
                audio file's existence is checked.

        Returns:
            Human-readable problem descriptions, empty when the record is fine.
        """
        problems: list[str] = []
        if not self.id:
            problems.append("missing id")
        if not self.text.strip():
            problems.append("empty text")
        if not self.speaker:
            problems.append("missing speaker")
        if self.duration_s <= 0:
            problems.append(f"non-positive duration {self.duration_s}")
        if self.duration_s > 30:
            problems.append(f"duration {self.duration_s:.1f}s exceeds Whisper's 30s window")
        if root is not None and not (root / self.audio).is_file():
            problems.append(f"audio not found: {self.audio}")
        return problems

    def to_json(self) -> str:
        """Serialise to one JSONL line, omitting empty optional fields."""
        data = {k: v for k, v in asdict(self).items() if v is not None}
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, line: str) -> "Record":
        """Parse one JSONL line.

        Args:
            line: A JSON object.

        Returns:
            The record.

        Raises:
            ManifestError: If required fields are missing.
        """
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"invalid JSON: {exc}") from exc

        missing = {"id", "audio", "text", "speaker"} - data.keys()
        if missing:
            raise ManifestError(f"missing required fields: {sorted(missing)}")

        known = {f for f in cls.__slots__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(slots=True)
class Manifest:
    """A corpus, loaded from JSONL.

    Attributes:
        records: The utterances.
        root: Directory audio paths resolve against.
    """

    records: list[Record] = field(default_factory=list)
    root: Path | None = None

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[Record]:
        return iter(self.records)

    @classmethod
    def load(cls, path: str | Path) -> "Manifest":
        """Read a JSONL manifest.

        Args:
            path: Manifest file.

        Returns:
            The loaded manifest, with ``root`` set to the file's directory.

        Raises:
            ManifestError: On a malformed line, reporting the line number.
        """
        path = Path(path)
        records: list[Record] = []

        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    records.append(Record.from_json(line))
                except ManifestError as exc:
                    raise ManifestError(f"{path}:{number}: {exc}") from exc

        log.info("loaded %d records from %s", len(records), path)
        return cls(records=records, root=path.parent)

    def save(self, path: str | Path) -> None:
        """Write the manifest as JSONL.

        Args:
            path: Destination. Parent directories are created.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for record in self.records:
                handle.write(record.to_json() + "\n")
        log.info("wrote %d records to %s", len(self.records), path)

    def validate(self, check_audio: bool = True) -> list[str]:
        """Check the whole manifest.

        Beyond per-record checks, this catches the two mistakes that silently
        invalidate results: duplicate ids, and speakers appearing in more than
        one split. The second is the dangerous one — a speaker in both train and
        test turns the test set into a memorisation check and inflates every
        number.

        Args:
            check_audio: Whether to verify that audio files exist.

        Returns:
            Problem descriptions, empty when the manifest is sound.
        """
        problems: list[str] = []
        root = self.root if check_audio else None

        seen_ids: set[str] = set()
        for record in self.records:
            if record.id in seen_ids:
                problems.append(f"duplicate id: {record.id}")
            seen_ids.add(record.id)
            problems.extend(f"{record.id}: {p}" for p in record.validate(root))

        speaker_splits: defaultdict[str, set[str]] = defaultdict(set)
        for record in self.records:
            speaker_splits[record.speaker].add(record.split)
        for speaker, splits in speaker_splits.items():
            if len(splits) > 1:
                problems.append(
                    f"speaker {speaker} appears in multiple splits {sorted(splits)}; "
                    "splits must be speaker-disjoint or the test set is meaningless"
                )

        return problems

    def split(self, name: Split) -> "Manifest":
        """Subset by split.

        Args:
            name: Which split.

        Returns:
            A new manifest containing only that split.
        """
        return Manifest([r for r in self.records if r.split == name], self.root)

    def filter_by_cmi(self, minimum: float = 0.0, maximum: float = 50.0) -> "Manifest":
        """Subset by code-mix index.

        Useful for two things: excluding monolingual utterances that crept in
        during collection, and building targeted eval sets for heavily mixed
        speech, which is where every model fails first.

        Args:
            minimum: Lowest CMI to keep.
            maximum: Highest CMI to keep.

        Returns:
            A new manifest.
        """
        return Manifest(
            [r for r in self.records if minimum <= r.cmi <= maximum], self.root
        )

    def total_hours(self) -> float:
        """Total audio duration in hours."""
        return sum(r.duration_s for r in self.records) / 3600.0

    def profile(self) -> CodeMixProfile:
        """Aggregate code-mix profile over the corpus."""
        return CodeMixProfile.aggregate(r.text for r in self.records)

    def describe(self) -> str:
        """Multi-line summary, for checking a corpus is balanced before training.

        Returns:
            Counts, durations, and the distributions that matter — speaker,
            dialect, recording condition, and code-mix level.
        """
        if not self.records:
            return "empty manifest"

        profile = self.profile()
        speakers = Counter(r.speaker for r in self.records)
        dialects = Counter(r.dialect or "unknown" for r in self.records)
        conditions = Counter(r.recording or "unknown" for r in self.records)
        splits = Counter(r.split for r in self.records)

        buckets = Counter()
        for record in self.records:
            if record.cmi < 5:
                buckets["monolingual (CMI<5)"] += 1
            elif record.cmi < 20:
                buckets["light mix (5-20)"] += 1
            elif record.cmi < 35:
                buckets["moderate mix (20-35)"] += 1
            else:
                buckets["heavy mix (35+)"] += 1

        lines = [
            f"records:      {len(self.records)}",
            f"audio:        {self.total_hours():.2f} hours",
            f"speakers:     {len(speakers)}",
            f"mean CMI:     {profile.cmi:.1f}",
            f"mean SPF:     {profile.spf:.2f}",
            f"tamil ratio:  {profile.tamil_ratio:.2f}",
            "",
            "splits:       " + ", ".join(f"{k}={v}" for k, v in sorted(splits.items())),
            "dialects:     " + ", ".join(f"{k}={v}" for k, v in dialects.most_common()),
            "conditions:   " + ", ".join(f"{k}={v}" for k, v in conditions.most_common()),
            "mixing:       " + ", ".join(f"{k}={v}" for k, v in buckets.most_common()),
        ]

        if len(speakers) < 10:
            lines.append("")
            lines.append(
                f"WARNING: only {len(speakers)} speakers. Results will not "
                "generalise; aim for 50+ before believing any number."
            )

        return "\n".join(lines)


def assign_splits(
    manifest: Manifest,
    dev_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 20260801,
) -> Manifest:
    """Assign train/dev/test splits, partitioned by speaker.

    Splitting by utterance is the classic mistake: the same speaker ends up on
    both sides and the model gets scored on voices it has already heard. This
    partitions speakers instead, so the test set measures generalisation to new
    people, which is the only thing worth measuring.

    Args:
        manifest: Corpus to split. Not modified.
        dev_fraction: Target fraction of *speakers* for dev.
        test_fraction: Target fraction of *speakers* for test.
        seed: RNG seed, so splits are reproducible across runs.

    Returns:
        A new manifest with ``split`` assigned on every record.

    Raises:
        ValueError: If the fractions leave no speakers for training.
    """
    if dev_fraction + test_fraction >= 1.0:
        raise ValueError("dev_fraction + test_fraction must leave room for training")

    speakers = sorted({r.speaker for r in manifest.records})
    rng = random.Random(seed)
    rng.shuffle(speakers)

    n_dev = max(1, round(len(speakers) * dev_fraction)) if speakers else 0
    n_test = max(1, round(len(speakers) * test_fraction)) if speakers else 0
    if n_dev + n_test >= len(speakers):
        raise ValueError(
            f"{len(speakers)} speakers cannot be split into "
            f"train/dev/test at those fractions"
        )

    assignment: dict[str, Split] = {}
    for speaker in speakers[:n_dev]:
        assignment[speaker] = "dev"
    for speaker in speakers[n_dev : n_dev + n_test]:
        assignment[speaker] = "test"
    for speaker in speakers[n_dev + n_test :]:
        assignment[speaker] = "train"

    records = [
        Record(**{**asdict(r), "split": assignment[r.speaker]}) for r in manifest.records
    ]
    log.info(
        "split %d speakers: %d train, %d dev, %d test",
        len(speakers),
        len(speakers) - n_dev - n_test,
        n_dev,
        n_test,
    )
    return Manifest(records, manifest.root)


def merge(manifests: Iterable[Manifest]) -> Manifest:
    """Combine manifests, keeping the first record for any duplicated id.

    Args:
        manifests: Manifests to merge.

    Returns:
        The merged manifest, with ``root`` taken from the first input.
    """
    merged: dict[str, Record] = {}
    root: Path | None = None

    for manifest in manifests:
        root = root or manifest.root
        for record in manifest.records:
            merged.setdefault(record.id, record)

    return Manifest(list(merged.values()), root)
