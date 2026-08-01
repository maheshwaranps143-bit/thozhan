"""Benchmark runner: turn a manifest and a pipeline into numbers.

Two things this must do that ad-hoc scripts never do:

**Budgets.** A latency number with no threshold is a fact nobody acts on. Every
stage here has a declared budget, and the run fails when one is exceeded. That
turns "the pipeline got slower" from something you notice three weeks later into
something CI tells you on the commit that caused it.

**Baselines.** "40% faster" is meaningless without naming what it is faster
than. :func:`compare` diffs two reports and reports regressions explicitly.

Usage::

    python -m bench.harness --manifest data/tanglish/test.jsonl --name baseline
    python -m bench.harness --manifest data/tanglish/test.jsonl --name with-streaming \\
        --compare reports/baseline.json

Running against real models needs those models. The harness itself, the budget
logic, and the comparison are all implemented and tested; the pipeline they
drive is stubbed, so a real run stops at the first model call.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from bench.datasets import Manifest, Record
from thozhan.config import Config
from thozhan.metrics import (
    BenchmarkReport,
    EndpointingScore,
    LatencySummary,
    TranscriptionScore,
    corpus_score,
)
from thozhan.turn_detect import HeuristicTurnDetector, SilenceTurnDetector, TurnSignals

log = logging.getLogger("bench.harness")


@dataclass(frozen=True, slots=True)
class Budget:
    """A latency threshold a stage must stay inside.

    Attributes:
        stage: Which timing series this applies to.
        limit_s: Allowed seconds.
        percentile: Which percentile to test. p90 by default — budgeting on the
            median lets a bad tail through, and the tail is what users notice.
    """

    stage: str
    limit_s: float
    percentile: str = "p90"

    def check(self, summary: LatencySummary) -> tuple[bool, str]:
        """Test a summary against this budget.

        Args:
            summary: Measured latencies for this stage.

        Returns:
            ``(passed, message)``.
        """
        value = getattr(summary, self.percentile)
        passed = value <= self.limit_s
        verdict = "ok" if passed else "OVER"
        return passed, (
            f"{self.stage} {self.percentile}={value * 1000:.0f}ms "
            f"budget={self.limit_s * 1000:.0f}ms [{verdict}]"
        )


DEFAULT_BUDGETS: tuple[Budget, ...] = (
    Budget("stt", 0.35),
    Budget("llm_ttft", 0.20),
    Budget("tts_first_chunk", 0.45),
    Budget("visemes", 0.08),
    Budget("time_to_first_audio", 1.20),
    Budget("turn_total", 3.00),
)
"""Targets from the README, minus the VAD tail that semantic endpointing removes.

``time_to_first_audio`` at 1.2 s is deliberately aggressive — it is roughly what
the architecture should manage once streaming STT and semantic endpointing are
both working, and it should fail loudly until they are.
"""


@dataclass(slots=True)
class BenchmarkRunner:
    """Runs a benchmark over a manifest.

    Attributes:
        config: Pipeline configuration under test.
        budgets: Latency budgets to enforce.
        warmup: Utterances to run and discard before measuring. The first call
            after model load pays CUDA graph capture and pollutes p50.
    """

    config: Config
    budgets: tuple[Budget, ...] = DEFAULT_BUDGETS
    warmup: int = 3

    _timings: dict[str, list[float]] = field(default_factory=dict, init=False)

    def record(self, stage: str, seconds: float) -> None:
        """Add one timing sample.

        Args:
            stage: Series name.
            seconds: Elapsed time.
        """
        self._timings.setdefault(stage, []).append(seconds)

    def summaries(self) -> list[LatencySummary]:
        """Percentile summaries for every recorded series."""
        return [LatencySummary.of(name, values) for name, values in sorted(self._timings.items())]

    def check_budgets(self) -> tuple[bool, list[str]]:
        """Test every budget against the recorded timings.

        Returns:
            ``(all_passed, messages)``. A budget with no samples is skipped
            rather than failed — a stage that did not run is not a regression.
        """
        by_name = {s.name: s for s in self.summaries()}
        messages: list[str] = []
        passed = True

        for budget in self.budgets:
            summary = by_name.get(budget.stage)
            if summary is None or summary.n == 0:
                messages.append(f"{budget.stage}: no samples, skipped")
                continue
            ok, message = budget.check(summary)
            passed = passed and ok
            messages.append(message)

        return passed, messages

    async def run_transcription(self, manifest: Manifest) -> TranscriptionScore:
        """Score ASR over a manifest.

        Args:
            manifest: Corpus with reference transcripts.

        Returns:
            Corpus-level ASR metrics.

        Raises:
            NotImplementedError: Reaches the stubbed STT stage.
        """
        pairs: list[tuple[str, str]] = []

        for index, record in enumerate(manifest):
            hypothesis = await self._transcribe(record)
            if index >= self.warmup:
                pairs.append((record.text, hypothesis))

        return corpus_score(pairs)

    async def _transcribe(self, record: Record) -> str:
        """Transcribe one record, timing the stage.

        Args:
            record: Utterance to transcribe.

        Returns:
            The hypothesis transcript.

        Raises:
            NotImplementedError: Always, for now.
        """
        start = time.perf_counter()
        # TODO: load the audio from (manifest.root / record.audio), build an
        # Utterance, and run it through the configured SpeechToText backend.
        # soundfile.read gives float32 directly; resample to 16k if needed.
        try:
            raise NotImplementedError("Benchmark transcription needs a loaded STT backend")
        finally:
            self.record("stt", time.perf_counter() - start)

    def run_endpointing(
        self, manifest: Manifest, tolerance_ms: float = 200.0
    ) -> EndpointingScore:
        """Score semantic endpointing against the silence baseline.

        Replays each utterance's transcript as a growing partial and asks the
        detector, at each silence duration, whether the turn is over. The
        reference boundary is the end of the utterance, so a detector firing
        before the last word is a cut-in.

        This runs entirely on text and needs no models, which makes it the one
        benchmark that produces real numbers today.

        Args:
            manifest: Corpus with reference transcripts.
            tolerance_ms: How late a decision may be and still count as correct.

        Returns:
            The endpointing score, relative to a 700 ms silence baseline.
        """
        detector = HeuristicTurnDetector()
        baseline = SilenceTurnDetector(silence_ms=700.0)
        score = EndpointingScore()
        saved: list[float] = []

        for record in manifest:
            words = record.text.split()
            if not words:
                continue

            fired_at = self._first_fire(detector, words, complete=True)
            baseline_at = self._first_fire(baseline, words, complete=True)

            # Would it have fired on an incomplete utterance?
            premature = self._first_fire(detector, words[:-1], complete=False)

            score.total += 1
            if premature is not None:
                score.cut_ins += 1
            elif fired_at is None:
                score.late += 1
            else:
                score.correct += 1
                if baseline_at is not None:
                    saved.append((baseline_at - fired_at) / 1000.0)

        score.latency_saved_s = sum(saved) / len(saved) if saved else 0.0
        return score

    @staticmethod
    def _first_fire(
        detector: object, words: list[str], complete: bool, step_ms: float = 20.0
    ) -> float | None:
        """Silence duration at which a detector first ends the turn.

        Args:
            detector: The detector under test.
            words: Transcript words available at this point.
            complete: Whether this represents a genuinely finished utterance.
                Incomplete replays are used to detect cut-ins.
            step_ms: Simulation granularity.

        Returns:
            Milliseconds of silence when it fired, or None if it never did
            within 1500 ms.
        """
        text = " ".join(words)
        for silence_ms in range(0, 1500, int(step_ms)):
            signals = TurnSignals.from_transcript(float(silence_ms), text)
            if detector.should_end(signals):  # type: ignore[attr-defined]
                return float(silence_ms)
        return None


def compare(current: BenchmarkReport, baseline_path: Path) -> list[str]:
    """Diff a report against a stored baseline.

    Args:
        current: Fresh report.
        baseline_path: JSON file written by a previous run.

    Returns:
        Human-readable comparison lines, one per stage, marking regressions.
        A missing baseline file yields a single note rather than an error —
        the first run has nothing to compare against and that is fine.
    """
    import json

    if not baseline_path.is_file():
        return [f"no baseline at {baseline_path}; nothing to compare"]

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    old = {entry["name"]: entry for entry in baseline.get("latencies", [])}
    lines: list[str] = []

    for summary in current.latencies:
        previous = old.get(summary.name)
        if previous is None:
            lines.append(f"{summary.name}: new")
            continue

        delta = summary.p90 - previous["p90"]
        pct = (delta / previous["p90"] * 100) if previous["p90"] else 0.0
        marker = "REGRESSION" if pct > 5 else ("improved" if pct < -5 else "same")
        lines.append(
            f"{summary.name}: p90 {previous['p90'] * 1000:.0f}ms → "
            f"{summary.p90 * 1000:.0f}ms ({pct:+.1f}%) [{marker}]"
        )

    return lines


async def main_async(args: argparse.Namespace) -> int:
    """Run the benchmark.

    Args:
        args: Parsed command line.

    Returns:
        Process exit code. Non-zero when a budget was exceeded.
    """
    config = Config.from_env()
    manifest = Manifest.load(args.manifest)

    problems = manifest.validate(check_audio=not args.no_audio_check)
    if problems:
        for problem in problems[:20]:
            log.error("manifest: %s", problem)
        if not args.force:
            log.error("%d manifest problem(s); pass --force to run anyway", len(problems))
            return 2

    print(manifest.describe())
    print()

    runner = BenchmarkRunner(config=config)
    report = BenchmarkReport(name=args.name)

    # Endpointing needs no models, so it always runs.
    report.endpointing = runner.run_endpointing(manifest)

    if not args.endpointing_only:
        try:
            report.transcription = await runner.run_transcription(manifest)
        except NotImplementedError as exc:
            log.warning("skipping ASR benchmark: %s", exc)

    report.latencies = runner.summaries()
    report.notes = {"device": config.device, "manifest": str(args.manifest)}

    print(report.summary())
    print()

    passed, messages = runner.check_budgets()
    for message in messages:
        print(f"  {message}")

    if args.output:
        report.write(Path(args.output))
        print(f"\nwrote {args.output}")

    if args.compare:
        print()
        for line in compare(report, Path(args.compare)):
            print(f"  {line}")

    return 0 if passed else 1


def main() -> None:
    """Entry point: ``python -m bench.harness``."""
    parser = argparse.ArgumentParser(description="Thozhan benchmark harness")
    parser.add_argument("--manifest", required=True, help="JSONL corpus manifest")
    parser.add_argument("--name", default="run", help="label for this run")
    parser.add_argument("--output", help="where to write the JSON report")
    parser.add_argument("--compare", help="baseline report to diff against")
    parser.add_argument(
        "--endpointing-only",
        action="store_true",
        help="skip stages that need models; runs today",
    )
    parser.add_argument(
        "--no-audio-check", action="store_true", help="skip audio file existence checks"
    )
    parser.add_argument("--force", action="store_true", help="run despite manifest problems")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(name)s | %(message)s")
    raise SystemExit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
