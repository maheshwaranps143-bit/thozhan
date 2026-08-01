#!/usr/bin/env python3
"""Train the audio-to-blendshape model, and generate its training data.

This is the most tractable machine learning task in the project, and it should
be done first. Unlike the Tanglish corpus, the data problem here is trivial: the
TTS stage produces unlimited audio with exactly known phoneme timings, so
supervised pairs can be generated at any volume without a single human
recording anything.

Two stages:

    generate    synthesise speech, align phonemes, produce (mel, blendshape) pairs
    train       fit a small conv model from mel windows to 52 ARKit weights

Weak supervision
----------------
The labels come from :class:`thozhan.blendshapes.DominanceBlender`, which is a
classical coarticulation model rather than ground truth. So why train a network
on the output of an algorithm you already have?

Because the blender needs phoneme spans and the network does not. At inference
the network takes raw audio, which means it works on speech the phonemiser
cannot handle — including the romanised Tanglish where
:func:`thozhan.phonemes.romanized_tamil_g2p` is admittedly guessing. The network
distils "what the blender would say if it had good phonemes" into something that
listens instead of parsing.

The ceiling is the blender's quality. To exceed it you need real facial capture
paired with speech, which is a different and much larger project.

**This script has never been run.**

Requirements::

    pip install torch onnx

Usage::

    python scripts/finetune_blendshapes.py generate --out data/blendshapes --count 2000
    python scripts/finetune_blendshapes.py train --data data/blendshapes --out models/blendshapes
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from thozhan.blendshapes import (  # noqa: E402
    ARKIT_BLENDSHAPES,
    DominanceBlender,
    log_mel_spectrogram,
    spans_from_phonemes,
)
from thozhan.phonemes import estimate_durations, g2p, strip_boundaries  # noqa: E402

log = logging.getLogger("finetune-blendshapes")

N_MELS = 80
CONTEXT_FRAMES = 8
FPS = 60


def cmd_generate(args: argparse.Namespace) -> int:
    """Synthesise audio and produce training pairs.

    Args:
        args: Parsed command line.

    Returns:
        Exit code.

    Raises:
        NotImplementedError: The synthesis half needs a loaded TTS backend.
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # TODO: load XttsV2TTS, synthesise each line, and for each clip:
    #   phonemes = strip_boundaries(g2p(line))
    #   durations = estimate_durations(phonemes, clip.duration_s)
    #   spans = spans_from_phonemes(phonemes, durations)
    #   labels = DominanceBlender().blend(spans, clip.duration_s, FPS)
    #   features = log_mel_spectrogram(clip.samples, clip.sample_rate, fps=FPS)
    # then save features and labels as .npy shards.
    # TODO: vary the speaker reference across shards. A model trained on one
    # cloned voice learns that voice's articulation and transfers badly.
    # TODO: augment with noise and mild time-stretching. The model will see
    # streamed TTS chunks at inference, which have different boundary artefacts
    # from whole-utterance synthesis.
    # TODO: source the text from both Tamil script and romanised Tanglish, so
    # the model covers the case where the phonemiser is weakest — which is the
    # entire reason for training it.
    raise NotImplementedError(
        "Training-pair generation needs a loaded XTTS backend. Everything it "
        "would call — g2p, estimate_durations, DominanceBlender, "
        "log_mel_spectrogram — is implemented and tested."
    )


def build_model(n_mels: int = N_MELS, context: int = CONTEXT_FRAMES) -> object:
    """Build the audio-to-blendshape network.

    Deliberately small. The mapping from local acoustics to mouth shape is not
    a hard function — it is nearly memorisable — and a large model here would
    just overfit the synthetic labels while costing inference budget the GPU
    does not have to spare.

    Architecture: three 1-D convolutions over the mel window, then a linear head
    to 52 outputs with a sigmoid, because blendshape weights are bounded in
    [0, 1] and an unconstrained head produces faces that turn inside out.

    Args:
        n_mels: Mel bands per frame.
        context: Frames of context each side.

    Returns:
        A ``torch.nn.Module``.
    """
    import torch.nn as nn

    window = 2 * context + 1

    return nn.Sequential(
        nn.Conv1d(n_mels, 256, kernel_size=3, padding=1),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Conv1d(256, 256, kernel_size=3, padding=1),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Conv1d(256, 128, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(128 * window, 256),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(256, len(ARKIT_BLENDSHAPES)),
        nn.Sigmoid(),
    )


def cmd_train(args: argparse.Namespace) -> int:
    """Fit the model.

    Args:
        args: Parsed command line.

    Returns:
        Exit code.
    """
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    data = Path(args.data)
    feature_files = sorted(data.glob("features_*.npy"))
    label_files = sorted(data.glob("labels_*.npy"))

    if not feature_files:
        log.error("no training shards in %s; run `generate` first", data)
        return 1
    if len(feature_files) != len(label_files):
        log.error("%d feature shards but %d label shards", len(feature_files), len(label_files))
        return 1

    features = np.concatenate([np.load(f) for f in feature_files])
    labels = np.concatenate([np.load(f) for f in label_files])
    log.info("loaded %d frames from %d shards", len(features), len(feature_files))

    # Features arrive as (n, window, n_mels); Conv1d wants (n, channels, length).
    features = features.transpose(0, 2, 1)

    dataset = TensorDataset(torch.from_numpy(features).float(), torch.from_numpy(labels).float())
    n_val = max(1, int(len(dataset) * 0.1))
    train_set, val_set = torch.utils.data.random_split(
        dataset, [len(dataset) - n_val, n_val], generator=torch.Generator().manual_seed(0)
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # L1 rather than MSE. Blendshape weights are mostly zero, and MSE lets the
    # model win by predicting near-zero everywhere — which produces a face that
    # barely moves and a loss curve that looks great.
    criterion = torch.nn.L1Loss()

    best = float("inf")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimiser.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(x)

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                val_total += criterion(model(x), y).item() * len(x)

        train_loss = total / len(train_set)
        val_loss = val_total / len(val_set)
        log.info("epoch %d: train=%.5f val=%.5f", epoch + 1, train_loss, val_loss)

        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), out / "blendshapes.pt")

    # ONNX, because thozhan.blendshapes.NeuralBlendshapeExtractor loads
    # onnxruntime rather than torch — the assistant should not carry a torch
    # import for a model this small.
    model.load_state_dict(torch.load(out / "blendshapes.pt"))
    model.eval()
    dummy = torch.randn(1, N_MELS, 2 * CONTEXT_FRAMES + 1, device=device)
    torch.onnx.export(
        model,
        dummy,
        out / "blendshapes.onnx",
        input_names=["mel_window"],
        output_names=["weights"],
        dynamic_axes={"mel_window": {0: "batch"}, "weights": {0: "batch"}},
        opset_version=17,
    )
    log.info("exported %s (val L1 %.5f)", out / "blendshapes.onnx", best)
    return 0


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    generate = sub.add_parser("generate", help="synthesise training pairs")
    generate.add_argument("--out", default="data/blendshapes")
    generate.add_argument("--count", type=int, default=2000, help="utterances to synthesise")
    generate.add_argument("--text-file", help="lines to synthesise; defaults to built-in prompts")
    generate.set_defaults(func=cmd_generate)

    train = sub.add_parser("train", help="fit the model")
    train.add_argument("--data", default="data/blendshapes")
    train.add_argument("--out", default="models/blendshapes")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--lr", type=float, default=1e-3)
    train.set_defaults(func=cmd_train)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
