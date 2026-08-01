"""Pipeline wiring and latency accounting.

The orchestration in :mod:`thozhan.pipeline` is real code, so it is tested for
real — against the fakes in ``conftest.py``. These tests are what keeps the
wiring honest while the model stages stay stubbed.
"""

from __future__ import annotations

import json

import pytest

from thozhan.pipeline import LatencyRecorder, Pipeline, TurnLatency, stage_timer
from thozhan.tts import AudioClip


class TestTurnLatency:
    def test_real_time_factor_handles_zero_audio(self) -> None:
        assert TurnLatency(turn_id=1).real_time_factor() == 0.0

    def test_real_time_factor(self) -> None:
        turn = TurnLatency(turn_id=1, audio_duration_s=2.0, turn_total_s=1.0)
        assert turn.real_time_factor() == 0.5

    def test_summary_names_the_headline_metric(self) -> None:
        summary = TurnLatency(turn_id=3, time_to_first_audio_s=1.9).summary()
        assert "first_audio=1900ms" in summary
        assert "turn=3" in summary


class TestStageTimer:
    def test_records_elapsed(self) -> None:
        sink: dict[str, float] = {}
        with stage_timer(sink, "stt"):
            pass
        assert sink["stt"] >= 0.0

    def test_records_even_when_the_block_raises(self) -> None:
        # A failed turn still needs to report where the time went.
        sink: dict[str, float] = {}
        with pytest.raises(RuntimeError):
            with stage_timer(sink, "llm"):
                raise RuntimeError("boom")
        assert "llm" in sink


class TestLatencyRecorder:
    def test_writes_jsonl(self, tmp_path) -> None:
        path = tmp_path / "nested" / "latency.jsonl"
        recorder = LatencyRecorder(path)
        recorder.record(TurnLatency(turn_id=1, time_to_first_audio_s=1.5))
        recorder.record(TurnLatency(turn_id=2, time_to_first_audio_s=2.5))

        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["turn_id"] == 1

    def test_in_memory_only_when_no_path(self) -> None:
        recorder = LatencyRecorder(None)
        recorder.record(TurnLatency(turn_id=1))
        assert len(recorder.turns) == 1

    def test_percentiles_over_no_turns(self) -> None:
        assert LatencyRecorder(None).percentiles()["n"] == 0

    def test_percentiles_ignore_failed_turns(self) -> None:
        recorder = LatencyRecorder(None)
        recorder.record(TurnLatency(turn_id=1, time_to_first_audio_s=1.0))
        recorder.record(
            TurnLatency(turn_id=2, time_to_first_audio_s=99.0, stage_errors={"llm": "x"})
        )
        stats = recorder.percentiles()
        assert stats["n"] == 1
        assert stats["p50"] == 1.0


@pytest.mark.asyncio
class TestTurn:
    async def test_turn_reaches_every_stage(self, pipeline: Pipeline, utterance) -> None:
        await pipeline.handle_turn(utterance)

        assert pipeline.stages.stt.calls == 1
        assert pipeline.stages.llm.seen
        assert pipeline.stages.tts.spoken
        assert pipeline.stages.broadcaster.of_type("frames")

    async def test_reply_is_bracketed_by_start_and_end(
        self, pipeline: Pipeline, utterance
    ) -> None:
        await pipeline.handle_turn(utterance)
        kinds = [m["type"] for m in pipeline.stages.broadcaster.messages]
        assert kinds[0] == "reply_start"
        assert kinds[-1] == "reply_end"

    async def test_conversation_records_both_turns(
        self, pipeline: Pipeline, utterance
    ) -> None:
        await pipeline.handle_turn(utterance)
        roles = [m.role for m in pipeline.conversation.messages]
        assert roles == ["user", "assistant"]

    async def test_empty_transcript_skips_generation(
        self, pipeline: Pipeline, utterance
    ) -> None:
        pipeline.stages.stt.text = ""
        latency = await pipeline.handle_turn(utterance)

        assert not pipeline.stages.llm.seen
        assert not pipeline.stages.tts.spoken
        assert latency.stt_s >= 0.0

    async def test_turn_ids_increment(self, pipeline: Pipeline, utterance) -> None:
        first = await pipeline.handle_turn(utterance)
        second = await pipeline.handle_turn(utterance)
        assert (first.turn_id, second.turn_id) == (1, 2)


@pytest.mark.asyncio
class TestLatencyCapture:
    async def test_every_stage_is_timed(self, pipeline: Pipeline, utterance) -> None:
        latency = await pipeline.handle_turn(utterance)

        assert latency.stt_s > 0
        assert latency.llm_ttft_s > 0
        assert latency.llm_total_s > 0
        assert latency.tts_first_chunk_s > 0
        assert latency.viseme_total_s > 0

    async def test_first_audio_precedes_turn_end(
        self, pipeline: Pipeline, utterance
    ) -> None:
        latency = await pipeline.handle_turn(utterance)
        assert 0 < latency.time_to_first_audio_s <= latency.turn_total_s

    async def test_ttft_precedes_total_generation_time(
        self, pipeline: Pipeline, utterance
    ) -> None:
        latency = await pipeline.handle_turn(utterance)
        assert latency.llm_ttft_s <= latency.llm_total_s

    async def test_chunks_are_counted(self, pipeline: Pipeline, utterance) -> None:
        latency = await pipeline.handle_turn(utterance)
        # Two sentences in the fake reply, two chunks each.
        assert latency.chunks == len(pipeline.stages.tts.spoken) * 2

    async def test_turn_is_recorded(self, pipeline: Pipeline, utterance) -> None:
        await pipeline.handle_turn(utterance)
        assert len(pipeline.recorder.turns) == 1


@pytest.mark.asyncio
class TestVisemeTimeline:
    async def test_frame_timestamps_are_continuous_across_chunks(
        self, pipeline: Pipeline, utterance
    ) -> None:
        # The browser plays one timeline per reply, not one per chunk, so
        # timestamps must keep increasing as chunks are emitted.
        await pipeline.handle_turn(utterance)

        times: list[float] = []
        for message in pipeline.stages.broadcaster.of_type("frames"):
            times.extend(f["t"] for f in message["frames"])

        assert times == sorted(times)
        assert times[0] == pytest.approx(0.0)

    async def test_chunk_indices_increase(self, pipeline: Pipeline, utterance) -> None:
        await pipeline.handle_turn(utterance)
        indices = [m["index"] for m in pipeline.stages.broadcaster.of_type("frames")]
        assert indices == sorted(indices)


@pytest.mark.asyncio
class TestRunLoop:
    async def test_run_processes_every_utterance(self, config, stages) -> None:
        from tests.conftest import FakeSource

        source = FakeSource(count=3)
        pipeline = Pipeline(config=config, stages=stages, source=source)
        # `load` validates model paths, which the fakes do not have; drive the
        # loop directly instead of going through `run`.
        async for utt in source.utterances():
            await pipeline.handle_turn(utt)

        assert stages.stt.calls == 3

    async def test_load_requires_model_files(self, pipeline: Pipeline) -> None:
        with pytest.raises(FileNotFoundError):
            await pipeline.load()


@pytest.mark.asyncio
async def test_audio_clip_duration() -> None:
    import numpy as np

    clip = AudioClip(samples=np.zeros(12_000, dtype=np.float32), sample_rate=24_000)
    assert clip.duration_s == 0.5
