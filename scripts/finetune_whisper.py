#!/usr/bin/env python3
"""LoRA fine-tune Whisper on Tanglish, with romanised targets.

This is the change that makes `thozhan.stt.normalise_tanglish` unnecessary.

The problem it solves: vanilla Whisper transcribes the same Tanglish utterance
as Tamil script one time and romanised the next, because it has never seen
code-mixed Tamil-English and has no reason to prefer either. Post-hoc
normalisation tries to repair that downstream, which is fighting the model.

Training on consistently romanised targets moves the decision into the weights.
The model stops choosing, because romanised output is simply what it learned to
produce. Everything downstream — the LLM prompt, the phonemiser, the metrics —
gets a single stable representation for free.

**This script has never been run.** It requires the corpus from
``scripts/collect_data.py``, which does not exist yet. It is written out so the
training run is a matter of having data rather than having code, and so the
hyperparameters are a reviewable decision rather than a shell-history artifact.

Requirements::

    pip install transformers datasets accelerate peft evaluate soundfile

Usage::

    python scripts/finetune_whisper.py \\
        --manifest data/tanglish/train.jsonl \\
        --eval-manifest data/tanglish/dev.jsonl \\
        --base openai/whisper-large-v3 \\
        --out models/whisper-tanglish-lora
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.datasets import Manifest  # noqa: E402

log = logging.getLogger("finetune-whisper")

MIN_HOURS_WARNING = 10.0
"""Below this, LoRA on large-v3 will overfit rather than adapt. Published
low-resource Whisper adaptations mostly use 20-100 hours; 10 is the floor at
which the result is worth evaluating at all."""


def build_dataset(manifest: Manifest, processor: object) -> object:
    """Turn a manifest into a Hugging Face dataset of features and labels.

    Args:
        manifest: Corpus split.
        processor: ``WhisperProcessor`` for the base model.

    Returns:
        A ``datasets.Dataset`` with ``input_features`` and ``labels``.
    """
    import soundfile as sf
    from datasets import Dataset

    root = manifest.root or Path(".")

    def generate():
        for record in manifest:
            audio, rate = sf.read(root / record.audio, dtype="float32")
            if rate != 16_000:
                # Whisper's feature extractor assumes 16 kHz and does not
                # resample. Silently feeding it 24 kHz produces garbage that
                # trains fine and evaluates terribly.
                raise ValueError(
                    f"{record.audio} is {rate} Hz; resample the corpus to 16 kHz first"
                )
            yield {"audio": audio, "text": record.text}

    dataset = Dataset.from_generator(generate)

    def prepare(batch):
        batch["input_features"] = processor.feature_extractor(  # type: ignore[attr-defined]
            batch["audio"], sampling_rate=16_000
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch["text"]).input_ids  # type: ignore[attr-defined]
        return batch

    return dataset.map(prepare, remove_columns=["audio", "text"])


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", required=True, help="training split")
    parser.add_argument("--eval-manifest", help="dev split")
    parser.add_argument("--base", default="openai/whisper-large-v3")
    parser.add_argument("--out", default="models/whisper-tanglish-lora")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--language", default="ta")
    parser.add_argument("--force", action="store_true", help="train despite warnings")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")

    manifest = Manifest.load(args.manifest)
    print(manifest.describe())

    hours = manifest.total_hours()
    if hours < MIN_HOURS_WARNING and not args.force:
        log.error(
            "only %.1f hours of audio. LoRA on %s will memorise this rather than "
            "learn from it. Collect more, or pass --force to proceed anyway.",
            hours,
            args.base,
        )
        raise SystemExit(1)

    speakers = len({r.speaker for r in manifest})
    if speakers < 10:
        log.warning(
            "%d speakers. The model will learn these voices, not the language. "
            "Evaluate on held-out speakers and expect the gap to be large.",
            speakers,
        )

    from peft import LoraConfig, get_peft_model
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    processor = WhisperProcessor.from_pretrained(
        args.base, language=args.language, task="transcribe"
    )
    model = WhisperForConditionalGeneration.from_pretrained(args.base)

    # Forcing the language and task tokens stops the decoder re-deciding per
    # utterance, which is half of the script inconsistency we are trying to fix.
    model.generation_config.language = args.language
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    # Attention projections only. Adapting the feed-forward layers as well costs
    # roughly triple the parameters for a marginal gain at this data scale.
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    train_dataset = build_dataset(manifest, processor)
    eval_dataset = (
        build_dataset(Manifest.load(args.eval_manifest), processor)
        if args.eval_manifest
        else None
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        warmup_ratio=0.1,
        fp16=True,
        gradient_checkpointing=True,
        eval_strategy="epoch" if eval_dataset else "no",
        save_strategy="epoch",
        logging_steps=25,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to=[],
    )

    # TODO: this needs a proper collator. Whisper's input features are fixed
    # length but the label sequences are not, so labels must be padded to the
    # batch maximum with -100 in the pad positions. transformers ships
    # DataCollatorSpeechSeq2SeqWithPadding in its examples but not in the
    # library; copy it in rather than relying on the default collator, which
    # will silently produce wrong loss.
    # TODO: add a compute_metrics that reports thozhan.metrics.phoneme_error_rate
    # alongside WER. WER on romanised targets will look bad for reasons that are
    # not errors, and optimising against it will make the model worse.
    raise NotImplementedError(
        "Data collator and metrics are not written. See the TODOs above — this "
        "script is complete apart from them, and neither can be validated "
        "without the corpus."
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processor.feature_extractor,
    )
    trainer.train()
    model.save_pretrained(args.out)
    log.info("saved adapter to %s", args.out)


if __name__ == "__main__":
    main()
