#!/usr/bin/env bash
#
# Fetch the three models Thozhan needs. Roughly 8 GB total.
#
# NOTHING IN THIS SCRIPT RUNS BY DEFAULT. Every download is commented out.
# Read it, decide which variants you want, uncomment those lines, and run it.
# The commands are written out rather than automated on purpose: model URLs,
# licences and quantisation choices all change, and silently pulling 8 GB of
# weights is not something a setup script should do behind your back.
#
# On Windows, run this under Git Bash or WSL.
#
# Usage:
#   bash scripts/download_models.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${ROOT}/models"

mkdir -p "${MODELS}/whisper" "${MODELS}/llm" "${MODELS}/xtts_v2"

echo "Model directory: ${MODELS}"
echo
echo "This script does nothing until you uncomment the downloads you want."
echo


# ---------------------------------------------------------------------------
# 1. Whisper.cpp — speech to text
# ---------------------------------------------------------------------------
#
# ggml weights live in the ggerganov/whisper.cpp repo on Hugging Face.
# Sizes: tiny 75 MB, base 142 MB, small 466 MB, medium 1.5 GB, large-v3 3.1 GB.
#
# For Tamil, use large-v3. Accuracy on Indian languages falls off a cliff below
# `medium`, and Tanglish is harder than either language alone. `small` is the
# fallback for the low-cost-hardware goal, and it will be noticeably worse.

# curl -L -o "${MODELS}/whisper/ggml-large-v3.bin" \
#   https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin

# Smaller alternative for cheap hardware:
# curl -L -o "${MODELS}/whisper/ggml-small.bin" \
#   https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin

# Optional: build the whisper.cpp binary itself, if you want to run it outside
# Python (useful for benchmarking decode time in isolation).
# git clone https://github.com/ggerganov/whisper.cpp "${ROOT}/vendor/whisper.cpp"
# cmake -B build -S "${ROOT}/vendor/whisper.cpp" -DGGML_CUDA=ON
# cmake --build build --config Release -j


# ---------------------------------------------------------------------------
# 2. Llama 3.1 8B Instruct — language model
# ---------------------------------------------------------------------------
#
# LICENCE: Llama 3.1 is under the Meta Llama 3.1 Community License, not a
# standard OSS licence. Accept it on the Meta or Hugging Face model page before
# downloading. It has redistribution and acceptable-use terms that matter if
# this project is ever shipped to anyone else.
#
# Quantisation, at 8k context, weights only:
#   Q8_0    8.5 GB   effectively lossless, will not fit alongside XTTS on 12 GB
#   Q6_K    6.6 GB   very close to Q8, tight on a 4070
#   Q4_K_M  4.9 GB   the usual default; recommended starting point here
#   Q3_K_M  4.0 GB   noticeable quality loss, and Tamil degrades first
#   Q2_K    3.2 GB   for the cheap-hardware experiment only

# curl -L -o "${MODELS}/llm/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf" \
#   https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf

# Gated repos need auth. Either:
#   huggingface-cli login
#   huggingface-cli download bartowski/Meta-Llama-3.1-8B-Instruct-GGUF \
#     Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
#     --local-dir "${MODELS}/llm" --local-dir-use-symlinks False
#
# TODO: evaluate a Tamil-adapted model instead. Llama 3.1's Tamil is weak and
# it drifts to English after a few turns. Worth benchmarking against
# abhinand/tamil-llama-7b-instruct and sarvamai/sarvam-1 before committing to
# Llama as the permanent choice.


# ---------------------------------------------------------------------------
# 3. XTTS-v2 — text to speech
# ---------------------------------------------------------------------------
#
# LICENCE: Coqui Public Model License (CPML), which restricts commercial use.
# Read it before doing anything beyond personal experimentation.
#
# You need config.json, model.pth, vocab.json and speakers_xtts.pth.

# for f in config.json model.pth vocab.json speakers_xtts.pth; do
#   curl -L -o "${MODELS}/xtts_v2/${f}" \
#     "https://huggingface.co/coqui/XTTS-v2/resolve/main/${f}"
# done

# Voice cloning reference. Record 6-10 seconds of clean speech — no music, no
# background noise, one speaker — and save it as 24 kHz mono wav:
#
#   ffmpeg -i your_recording.m4a -ar 24000 -ac 1 "${MODELS}/xtts_v2/speaker.wav"
#
# Use a Tamil or Tanglish reference clip, not an English one. XTTS clones accent
# along with timbre, and an English reference makes the output sound like an
# English speaker reading Tamil.


# ---------------------------------------------------------------------------
# 4. Avatar (manual)
# ---------------------------------------------------------------------------
#
# Not scripted — there is no canonical source. Get a GLB head with Oculus-style
# `viseme_*` morph targets and put it at web/assets/avatar.glb.
#
# Ready Player Me exports include the full viseme set:
#   https://readyplayer.me   →  export as GLB with "Oculus Visemes" enabled
#
# If your avatar names its morph targets differently, change MORPH_TARGET_NAMES
# in thozhan/visemes.py rather than renaming things in the mesh.


# ---------------------------------------------------------------------------
# 5. three.js (for the offline goal)
# ---------------------------------------------------------------------------
#
# web/index.html currently imports three.js from unpkg, which means the avatar
# page is not actually offline. Vendor it:
#
# npm pack three@0.169.0
# tar -xzf three-0.169.0.tgz
# mkdir -p "${ROOT}/web/vendor"
# cp -r package/build package/examples/jsm "${ROOT}/web/vendor/"
#
# Then point the import map in web/index.html at ./vendor/.


echo "Done. Verify with:"
echo "  ls -lh ${MODELS}/whisper ${MODELS}/llm ${MODELS}/xtts_v2"
echo "  python -c 'from thozhan.config import Config; Config.from_env().validate_paths()'"
