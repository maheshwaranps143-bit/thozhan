"""The corpus manifest format.

The speaker-disjoint split test is the one that matters. A speaker appearing in
both train and test turns the test set into a memorisation check and silently
inflates every number the project would ever report.
"""

from __future__ import annotations

import pytest

from bench.datasets import (
    Manifest,
    ManifestError,
    Record,
    assign_splits,
    merge,
)


def record(**overrides: object) -> Record:
    """Build a valid record with overrides."""
    defaults = {
        "id": "spk01-0000",
        "audio": "audio/spk01/0000.wav",
        "text": "naan meeting ku poren",
        "speaker": "spk01",
        "duration_s": 2.5,
    }
    return Record(**{**defaults, **overrides})  # type: ignore[arg-type]


class TestRecord:
    def test_cmi_and_spf_are_derived(self) -> None:
        assert record().cmi > 0
        assert 0 <= record().spf <= 1

    def test_json_roundtrip(self) -> None:
        original = record(text_tamil="நான் meeting கு போறேன்", dialect="chennai")
        assert Record.from_json(original.to_json()) == original

    def test_json_omits_empty_optional_fields(self) -> None:
        assert "text_tamil" not in record().to_json()

    def test_missing_required_fields_are_rejected(self) -> None:
        with pytest.raises(ManifestError, match="missing required"):
            Record.from_json('{"id": "x"}')

    def test_malformed_json_is_rejected(self) -> None:
        with pytest.raises(ManifestError, match="invalid JSON"):
            Record.from_json("{not json")

    def test_unknown_fields_are_ignored(self) -> None:
        # Forward compatibility: a newer manifest must not break an older reader.
        parsed = Record.from_json(
            '{"id":"a","audio":"a.wav","text":"naan","speaker":"s","future_field":1}'
        )
        assert parsed.id == "a"

    def test_validation_catches_empty_text(self) -> None:
        assert any("empty text" in p for p in record(text="  ").validate())

    def test_validation_catches_bad_duration(self) -> None:
        assert any("duration" in p for p in record(duration_s=0).validate())

    def test_validation_catches_over_long_audio(self) -> None:
        # Whisper's window is 30 s; anything longer is silently truncated.
        assert any("30s" in p for p in record(duration_s=45).validate())

    def test_validation_checks_audio_existence(self, tmp_path) -> None:
        assert any("audio not found" in p for p in record().validate(root=tmp_path))

    def test_valid_record_has_no_problems(self, tmp_path) -> None:
        audio = tmp_path / "audio" / "spk01"
        audio.mkdir(parents=True)
        (audio / "0000.wav").write_bytes(b"")
        assert record().validate(root=tmp_path) == []


class TestManifest:
    def test_load_and_save_roundtrip(self, tmp_path) -> None:
        path = tmp_path / "manifest.jsonl"
        Manifest([record(), record(id="spk01-0001")]).save(path)
        assert len(Manifest.load(path)) == 2

    def test_load_skips_comments_and_blanks(self, tmp_path) -> None:
        path = tmp_path / "manifest.jsonl"
        path.write_text(
            "# a comment\n\n" + record().to_json() + "\n", encoding="utf-8"
        )
        assert len(Manifest.load(path)) == 1

    def test_load_reports_the_line_number(self, tmp_path) -> None:
        path = tmp_path / "manifest.jsonl"
        path.write_text(record().to_json() + "\n{bad}\n", encoding="utf-8")
        with pytest.raises(ManifestError, match=":2:"):
            Manifest.load(path)

    def test_duplicate_ids_are_caught(self) -> None:
        manifest = Manifest([record(), record()])
        assert any("duplicate id" in p for p in manifest.validate(check_audio=False))

    def test_speaker_across_splits_is_caught(self) -> None:
        # The mistake that invalidates every result downstream.
        manifest = Manifest(
            [record(split="train"), record(id="spk01-0001", split="test")]
        )
        problems = manifest.validate(check_audio=False)
        assert any("multiple splits" in p for p in problems)

    def test_split_subsets(self) -> None:
        manifest = Manifest(
            [record(split="train"), record(id="b", speaker="spk02", split="test")]
        )
        assert len(manifest.split("train")) == 1

    def test_filter_by_cmi(self) -> None:
        mixed = record(id="a", text="naan meeting ku poren")
        monolingual = record(id="b", text="naan enna panren epdi iruken")
        manifest = Manifest([mixed, monolingual])
        assert len(manifest.filter_by_cmi(minimum=10.0)) == 1

    def test_total_hours(self) -> None:
        manifest = Manifest([record(duration_s=1800), record(id="b", duration_s=1800)])
        assert manifest.total_hours() == pytest.approx(1.0)

    def test_describe_on_empty(self) -> None:
        assert "empty" in Manifest().describe()

    def test_describe_reports_the_distributions(self) -> None:
        manifest = Manifest([record(dialect="chennai", recording="quiet-room")])
        text = manifest.describe()
        assert "chennai" in text
        assert "quiet-room" in text

    def test_describe_warns_about_too_few_speakers(self) -> None:
        assert "WARNING" in Manifest([record()]).describe()

    def test_iteration_and_length(self) -> None:
        manifest = Manifest([record(), record(id="b")])
        assert len(list(manifest)) == len(manifest) == 2


class TestSplitAssignment:
    def make(self, speakers: int, per_speaker: int = 3) -> Manifest:
        return Manifest(
            [
                record(id=f"spk{s:02d}-{i:04d}", speaker=f"spk{s:02d}")
                for s in range(speakers)
                for i in range(per_speaker)
            ]
        )

    def test_splits_are_speaker_disjoint(self) -> None:
        split = assign_splits(self.make(20))
        by_speaker: dict[str, set[str]] = {}
        for r in split:
            by_speaker.setdefault(r.speaker, set()).add(r.split)
        assert all(len(splits) == 1 for splits in by_speaker.values())

    def test_all_three_splits_are_populated(self) -> None:
        split = assign_splits(self.make(20))
        assert all(len(split.split(name)) > 0 for name in ("train", "dev", "test"))

    def test_deterministic_for_a_seed(self) -> None:
        manifest = self.make(20)
        a = assign_splits(manifest, seed=42)
        b = assign_splits(manifest, seed=42)
        assert [r.split for r in a] == [r.split for r in b]

    def test_different_seeds_differ(self) -> None:
        manifest = self.make(30)
        a = assign_splits(manifest, seed=1)
        b = assign_splits(manifest, seed=2)
        assert [r.split for r in a] != [r.split for r in b]

    def test_source_manifest_is_not_modified(self) -> None:
        manifest = self.make(20)
        assign_splits(manifest)
        assert all(r.split == "train" for r in manifest)

    def test_too_few_speakers_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            assign_splits(self.make(2))

    def test_impossible_fractions_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            assign_splits(self.make(20), dev_fraction=0.6, test_fraction=0.6)

    def test_split_result_validates_cleanly(self) -> None:
        split = assign_splits(self.make(20))
        assert split.validate(check_audio=False) == []


class TestMerge:
    def test_combines_manifests(self) -> None:
        merged = merge([Manifest([record(id="a")]), Manifest([record(id="b")])])
        assert len(merged) == 2

    def test_first_wins_on_duplicate_ids(self) -> None:
        first = record(id="a", text="first")
        second = record(id="a", text="second")
        merged = merge([Manifest([first]), Manifest([second])])
        assert len(merged) == 1
        assert merged.records[0].text == "first"

    def test_merging_nothing(self) -> None:
        assert len(merge([])) == 0
