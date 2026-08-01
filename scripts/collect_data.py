#!/usr/bin/env python3
"""Record and annotate Tanglish speech, one utterance at a time.

The corpus this builds is the most valuable thing in the repository. Code can be
rewritten in an afternoon; a few hundred hours of annotated code-mixed Tamil
cannot, and does not exist anywhere else.

Two modes:

    record    prompt a speaker, capture audio, write the manifest
    annotate  transcribe existing audio into the manifest format

The prompts in :data:`PROMPTS` are designed to elicit natural code-mixing rather
than read speech. Reading a written sentence aloud produces different mixing
behaviour from actually talking — people code-switch far less when reading,
which is exactly the wrong distribution to train on. Every prompt asks a
question the speaker answers in their own words.

Usage::

    python scripts/collect_data.py record --speaker spk01 --out data/tanglish
    python scripts/collect_data.py annotate --audio-dir data/raw --out data/tanglish
    python scripts/collect_data.py split --manifest data/tanglish/all.jsonl
    python scripts/collect_data.py stats --manifest data/tanglish/all.jsonl

Recording needs ``sounddevice``. Everything else is dependency-free.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.datasets import Manifest, Record, assign_splits  # noqa: E402
from thozhan.codemix import CodeMixProfile, describe_target, dominant_language  # noqa: E402

log = logging.getLogger("collect")

SAMPLE_RATE = 16_000

PROMPTS: tuple[str, ...] = (
    # Open questions that produce spontaneous speech. Deliberately mundane —
    # everyday topics are where code-mixing is densest and most natural.
    "Innaikku enna panninga? Describe your day.",
    "Un favourite food pathi sollunga. Why do you like it?",
    "Last week office la illa college la enna nadanthuchu?",
    "Oru movie recommend pannunga, and tell me why.",
    "Chennai traffic pathi enna nenaikireenga?",
    "Un family pathi konjam sollunga.",
    "Ethachum oru problem solve panna kadaisiya eppo? What happened?",
    "Weekend la usually enna panreenga?",
    "Un phone la enna apps use panreenga the most?",
    "Ethachum oru skill kathukanum nu nenaikireengala? Which one and why?",
    "Sapadu order panna app use panreengala? Describe the last time.",
    "Un school days pathi oru story sollunga.",
    "Enna music kekreenga? Any favourite artist?",
    "Kadaisiya enga travel panninga? How was it?",
    "Work from home better a office better a? Explain.",
    "Oru recipe step by step sollunga.",
    "Un best friend a describe pannunga.",
    "Ethachum technical problem face panneengala recently?",
    "Bank la or government office la enna experience?",
    "Next year enna plan panreenga?",
)
"""Elicitation prompts. Extend freely — more topical variety is strictly better,
and twenty prompts will not fill a hundred hours."""


def cmd_record(args: argparse.Namespace) -> int:
    """Record utterances interactively.

    Args:
        args: Parsed command line.

    Returns:
        Exit code.
    """
    try:
        import sounddevice as sd
        import soundfile as sf
    except ImportError:
        log.error("recording needs sounddevice and soundfile: pip install sounddevice soundfile")
        return 1

    out = Path(args.out)
    audio_dir = out / "audio" / args.speaker
    audio_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out / "all.jsonl"
    manifest = Manifest.load(manifest_path) if manifest_path.is_file() else Manifest(root=out)

    existing = sum(1 for r in manifest if r.speaker == args.speaker)
    print(f"speaker {args.speaker}: {existing} existing recordings")
    print("Press Enter to start each recording, Enter again to stop. Ctrl-C to finish.\n")

    index = existing
    try:
        while index < existing + args.count:
            prompt = PROMPTS[index % len(PROMPTS)]
            print(f"[{index + 1}] {prompt}")
            input("    Enter to record...")

            print("    recording — Enter to stop", end="", flush=True)
            frames: list[object] = []
            with sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                callback=lambda data, *_: frames.append(data.copy()),
            ):
                input()

            if not frames:
                print("    nothing captured, skipping\n")
                continue

            import numpy as np

            audio = np.concatenate(frames).flatten()
            duration = len(audio) / SAMPLE_RATE
            if duration < 0.5:
                print(f"    only {duration:.1f}s, skipping\n")
                continue

            record_id = f"{args.speaker}-{index:04d}"
            audio_path = audio_dir / f"{index:04d}.wav"
            sf.write(audio_path, audio, SAMPLE_RATE)

            print(f"    {duration:.1f}s saved. Now transcribe it, romanised:")
            text = input("    > ").strip()
            if not text:
                audio_path.unlink()
                print("    no transcript, discarded\n")
                continue

            profile = CodeMixProfile.measure(text)
            print(
                f"    CMI={profile.cmi:.0f} SPF={profile.spf:.2f} "
                f"({describe_target(profile.tamil_ratio)})"
            )
            if profile.cmi < 5:
                print(
                    f"    NOTE: this is monolingual {dominant_language(text)}. "
                    "Useful as a control, but the corpus needs mixed speech."
                )

            manifest.records.append(
                Record(
                    id=record_id,
                    audio=str(audio_path.relative_to(out)).replace("\\", "/"),
                    text=text,
                    speaker=args.speaker,
                    duration_s=round(duration, 2),
                    dialect=args.dialect,
                    recording=args.condition,
                )
            )
            manifest.save(manifest_path)
            index += 1
            print()

    except KeyboardInterrupt:
        print("\nstopped")

    print(f"\n{manifest.describe()}")
    return 0


def cmd_annotate(args: argparse.Namespace) -> int:
    """Build manifest entries for audio files that already exist.

    Args:
        args: Parsed command line.

    Returns:
        Exit code.
    """
    try:
        import soundfile as sf
    except ImportError:
        log.error("annotation needs soundfile: pip install soundfile")
        return 1

    out = Path(args.out)
    audio_dir = Path(args.audio_dir)
    manifest_path = out / "all.jsonl"
    manifest = Manifest.load(manifest_path) if manifest_path.is_file() else Manifest(root=out)
    known = {r.audio for r in manifest}

    files = sorted(p for p in audio_dir.rglob("*.wav"))
    print(f"{len(files)} wav files under {audio_dir}\n")

    for path in files:
        relative = str(path.relative_to(out)).replace("\\", "/") if out in path.parents else str(path)
        if relative in known:
            continue

        info = sf.info(path)
        print(f"{path.name}  ({info.duration:.1f}s)")
        text = input("  transcript (romanised, blank to skip) > ").strip()
        if not text:
            continue

        manifest.records.append(
            Record(
                id=path.stem,
                audio=relative,
                text=text,
                speaker=args.speaker or path.parent.name,
                duration_s=round(info.duration, 2),
                dialect=args.dialect,
                recording=args.condition,
            )
        )
        manifest.save(manifest_path)

    print(f"\n{manifest.describe()}")
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    """Assign speaker-disjoint train/dev/test splits.

    Args:
        args: Parsed command line.

    Returns:
        Exit code.
    """
    manifest = Manifest.load(args.manifest)
    split = assign_splits(manifest, dev_fraction=args.dev, test_fraction=args.test)

    problems = split.validate(check_audio=False)
    if problems:
        for problem in problems[:10]:
            log.error("%s", problem)
        return 1

    out = Path(args.manifest).parent
    split.save(out / "all.jsonl")
    for name in ("train", "dev", "test"):
        subset = split.split(name)  # type: ignore[arg-type]
        subset.save(out / f"{name}.jsonl")
        print(f"{name}: {len(subset)} records, {subset.total_hours():.2f} hours")

    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    """Print corpus statistics.

    Args:
        args: Parsed command line.

    Returns:
        Exit code.
    """
    manifest = Manifest.load(args.manifest)
    print(manifest.describe())

    problems = manifest.validate(check_audio=not args.no_audio_check)
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for problem in problems[:20]:
            print(f"  {problem}")
        return 1

    print("\nno problems found")
    return 0


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    record = sub.add_parser("record", help="record utterances interactively")
    record.add_argument("--speaker", required=True, help="speaker id, e.g. spk01")
    record.add_argument("--out", default="data/tanglish", help="corpus directory")
    record.add_argument("--count", type=int, default=20, help="utterances to record")
    record.add_argument("--dialect", default=None, help="e.g. chennai, madurai, coimbatore")
    record.add_argument("--condition", default="quiet-room", help="recording condition")
    record.set_defaults(func=cmd_record)

    annotate = sub.add_parser("annotate", help="transcribe existing audio")
    annotate.add_argument("--audio-dir", required=True)
    annotate.add_argument("--out", default="data/tanglish")
    annotate.add_argument("--speaker", default=None)
    annotate.add_argument("--dialect", default=None)
    annotate.add_argument("--condition", default=None)
    annotate.set_defaults(func=cmd_annotate)

    split = sub.add_parser("split", help="assign speaker-disjoint splits")
    split.add_argument("--manifest", required=True)
    split.add_argument("--dev", type=float, default=0.1)
    split.add_argument("--test", type=float, default=0.1)
    split.set_defaults(func=cmd_split)

    stats = sub.add_parser("stats", help="describe and validate a corpus")
    stats.add_argument("--manifest", required=True)
    stats.add_argument("--no-audio-check", action="store_true")
    stats.set_defaults(func=cmd_stats)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
