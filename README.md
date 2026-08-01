# Thozhan

A self-hosted voice assistant that speaks Tanglish — Tamil-English code-mixed
speech — and drives a lip-synced 3D avatar. Everything runs on your own
machine. No cloud APIs, no telemetry, no account.

**Status: scaffold. The pipeline stages are stubbed and nothing speaks yet.**
See [Current status](#current-status) before you invest time in this.

---

## What it is

Six stages in a loop:

1. Capture microphone audio, cut into utterances by a voice activity detector.
2. Transcribe with **Whisper.cpp**.
3. Generate a reply with **Llama 3.1 8B Instruct** via **llama.cpp**.
4. Synthesise speech with **XTTS-v2**, using a cloned voice.
5. Extract visemes — mouth shapes — from the synthesised audio.
6. Stream those visemes to a browser page that applies them as morph-target
   weights on a GLB avatar.

The stages are streamed and overlapped: the LLM's first sentence goes to TTS
while it is still writing the second, so the avatar starts speaking before the
reply is finished.

## Why Tanglish

Bilingual Tamil speakers do not speak Tamil or English. They speak both in the
same sentence — "naan meeting ku poren", "call panniten", "adhu configure panna
mudiyala". Assistants force a choice: pick a language, get a monolingual
response. Answering in either pure Tamil or pure English sounds equally
unnatural to someone who talks like that.

This turns out to be hard, and the difficulty is not evenly spread:

- **Whisper** has no code-mixed training data. It returns the same utterance as
  Tamil script one time and romanised text the next, and occasionally decides to
  translate. Normalising that is unsolved here — see `normalise_tanglish` in
  [`thozhan/stt.py`](thozhan/stt.py).
- **Llama 3.1** has some Tamil in its pretraining mix, but not much. It drifts
  back to English after a few turns. Prompting may not be enough; a fine-tune is
  on the roadmap.
- **XTTS-v2** takes one language code per call and applies one phonemiser to the
  whole string. There is no Tanglish setting. Three approaches are sketched in
  [`thozhan/tts.py`](thozhan/tts.py); none has been tried.

These are the actual open problems. The plumbing around them is the easy part.

## Why offline

- **Latency.** A round trip to a cloud API is 200-800 ms before the model does
  any work. In a voice loop with four model calls, that is the difference
  between a conversation and a walkie-talkie.
- **Privacy.** Everything a voice assistant hears is by definition ambient audio
  from your home. That should not leave the machine.
- **Cost.** Four models per turn against metered APIs adds up fast, and the
  usage pattern — bursty, conversational — is the worst case for per-token
  billing.
- **It keeps working.** No API deprecations, no rate limits, no service going
  away.

The cost is that you need a GPU and about 8 GB of disk for weights.

## Architecture

```
   ┌──────────┐
   │   mic    │  16 kHz mono, 30 ms frames
   └────┬─────┘
        │  webrtcvad segments utterances (700 ms trailing silence)
        ▼
   ┌─────────────────────┐
   │  STT                │  Whisper.cpp, large-v3, language hint "ta"
   │  thozhan/stt.py     │  → Transcript(text, script, confidence)
   └────┬────────────────┘
        │
        ▼
   ┌─────────────────────┐
   │  LLM                │  Llama 3.1 8B Instruct, Q4_K_M, llama.cpp
   │  thozhan/llm.py     │  → streamed tokens
   └────┬────────────────┘
        │  sentence_chunks() regroups tokens into speakable units
        │  ── this seam is what lets synthesis start early ──
        ▼
   ┌─────────────────────┐
   │  TTS                │  XTTS-v2, voice cloned from a 10 s reference
   │  thozhan/tts.py     │  → streamed AudioClip chunks @ 24 kHz
   └────┬────────────────┘
        │
        ├──────────────────────────┐
        ▼                          ▼
   ┌─────────────────────┐   ┌──────────┐
   │  Visemes            │   │ speaker  │
   │  thozhan/visemes.py │   └──────────┘
   │  → VisemeFrame[]    │
   └────┬────────────────┘
        │  websocket, JSON, batched per audio chunk
        ▼
   ┌─────────────────────────────────────┐
   │  Browser — web/index.html           │
   │  three.js + GLB, morph targets      │
   │  playback clocked off AudioContext  │
   └─────────────────────────────────────┘

   thozhan/pipeline.py wires all of the above and times every hop.
   thozhan/config.py   reads .env and validates it at startup.
```

### Latency is the metric

A voice assistant that answers correctly in four seconds feels broken. The
number that matters is **time to first audio**: the gap between you finishing
your sentence and the avatar starting to speak. Everything after that overlaps
with playback.

`pipeline.py` records per-stage timings for every turn and writes them to
`logs/latency.jsonl`. The budget being aimed at on an RTX 4070:

| Stage | Target |
|---|---|
| VAD trailing silence | ~700 ms (fixed cost, tunable) |
| Whisper large-v3, 3 s utterance | ~300 ms |
| Llama time-to-first-token | ~150 ms |
| First sentence generated | ~400 ms |
| XTTS-v2 first audio chunk | ~400 ms |
| Visemes for first chunk | ~50 ms |
| **Time to first audio** | **~2000 ms** |

**None of these have been measured.** They are targets taken from published
benchmarks of the individual components, and the whole point of the latency
instrumentation is to find out how wrong they are.

## Current status

Scaffold. The structure, contracts and orchestration are written; the model
calls are not.

| Component | State |
|---|---|
| Config, `.env` loading, validation | Implemented, tested |
| Pipeline orchestration and async wiring | Implemented, tested against fakes |
| Latency instrumentation | Implemented, tested |
| Sentence chunking (LLM → TTS seam) | Implemented, tested |
| Viseme data model and wire format | Implemented, tested |
| Script detection, phoneme→viseme map | Implemented, tested |
| Browser avatar page | Written, unverified — no server to talk to yet |
| Microphone capture and VAD | **Stub** — raises `NotImplementedError` |
| Whisper.cpp transcription | **Stub** |
| Tanglish normalisation | **Stub**, and unsolved |
| llama.cpp generation | **Stub** |
| XTTS-v2 synthesis | **Stub** |
| Tanglish text preparation for TTS | **Stub**, and unsolved |
| Viseme extraction (both backends) | **Stub** |
| Websocket server | **Stub** |

Stubs raise `NotImplementedError` rather than returning plausible-looking
values. Running `python -m thozhan.pipeline` today gets as far as building the
stage objects and then stops on the first stub it hits — `resolved_device()`
without a `.env`, or path validation with one. That is the intended behaviour
for a scaffold: a stage that fakes its output makes the whole system look like
it works.

Every stub carries `TODO` comments describing the specific approach intended,
including the parts that are still open questions.

## Setup

### Requirements

- Python 3.11+
- An NVIDIA GPU with 12 GB VRAM, or patience
- ~8 GB disk for model weights
- A working microphone and speakers

### Install

```bash
git clone https://github.com/Nithesh-cod/thozhan.git
cd thozhan
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` will not install cleanly everywhere as-is. Two packages need
per-platform handling:

**llama-cpp-python** — the PyPI wheel is CPU-only. For CUDA:

```bash
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
```

**pywhispercpp** — needs to be built with CUDA support for GPU decode:

```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install pywhispercpp --no-cache-dir
```

**coqui-tts** pulls in torch. Install the CUDA build of torch first if you want
XTTS on the GPU; on CPU it runs well below real time and is not usable
interactively.

### Models

```bash
bash scripts/download_models.sh
```

The script downloads nothing by default — every command in it is commented out.
Read it, uncomment what you want, and run it. It covers Whisper ggml weights,
the Llama 3.1 8B GGUF, and the XTTS-v2 checkpoint, with notes on quantisation
choices and licences.

Two licences to be aware of before you build on this:

- **Llama 3.1** is under the Meta Llama 3.1 Community License, not a standard
  open-source licence.
- **XTTS-v2** is under the Coqui Public Model License, which restricts
  commercial use.

### Configure

```bash
cp .env.example .env
```

Then edit the model paths. `.env.example` documents every variable.

Verify:

```bash
python -c "from thozhan.config import Config; Config.from_env().validate_paths()"
```

### Avatar

Put a GLB with Oculus-style `viseme_*` morph targets at `web/assets/avatar.glb`
— a [Ready Player Me](https://readyplayer.me) export with "Oculus Visemes"
enabled works. See [`web/assets/README.md`](web/assets/README.md). Without one,
the page falls back to a grey sphere with a box for a jaw, which is enough to
verify the viseme path but is not an avatar.

Serve `web/` over HTTP — `file://` will not work, the GLB loader needs a real
origin:

```bash
python -m http.server 8080 --directory web
```

### Run

```bash
python -m thozhan.pipeline
```

This currently raises `NotImplementedError` at the first stage it reaches.

### Tests

```bash
pytest
```

The tests cover the implemented parts for real and mark the stubs as `xfail`.
The pipeline tests run the full orchestration against fake stages, so they pass
on a machine with no GPU and no weights.

## Hardware

**Development target** — Lenovo LOQ, RTX 4070 Laptop (8 GB VRAM), 16 GB RAM.

VRAM is the binding constraint. Rough budget with everything resident:

| | VRAM |
|---|---|
| Llama 3.1 8B Q4_K_M @ 8k ctx | ~5.5 GB |
| Whisper large-v3 | ~2.5 GB |
| XTTS-v2 | ~2 GB |
| **Total** | **~10 GB** |

That does not fit in 8 GB. Options, in order of preference: drop Whisper to
`medium` (~1.5 GB), reduce `LLAMA_N_CTX`, or load Whisper on the CPU — a 3 s
utterance decodes in about a second on eight cores, which is survivable if the
GPU is the bottleneck elsewhere. Some 4070 Laptop configurations ship 12 GB, in
which case everything fits.

**Stretch goal** — run a quantised build on cheap hardware. Not attempted. A
plausible target is Whisper `small` + Llama 3.1 8B at Q3_K_M or a 3B model +
XTTS on CPU, on something like an Orange Pi 5 or a used desktop with a 3060.
Expect several seconds to first audio and materially worse Tamil. Whether that
is still useful is an open question, not a claim.

## Roadmap

Ordered by what unblocks the most.

**1. Make one turn work end to end.** Mic capture and VAD, Whisper
transcription, llama.cpp generation, XTTS synthesis, host-side playback. No
avatar, no visemes. Get a real latency number for the first time.

**2. Get the avatar moving.** Websocket server, `EnergyVisemeExtractor` as the
crude-but-working first pass, verify the browser path end to end.

**3. Real lip sync.** Pick an aligner. Check first whether XTTS can expose its
own internal durations — that would be exact and free. Otherwise evaluate
Montreal Forced Aligner's Tamil model against whisperx.

**4. Attack the Tanglish problems.** Build an evaluation set of real Tanglish
recordings first; there is no point tuning against intuition. Then:
transliteration and normalisation for STT output, few-shot or a LoRA to stop
Llama drifting to English, and a decision on the TTS phonemiser strategy.

**5. Latency.** Profile against the budget above. Likely wins: shrinking the VAD
tail with a smarter endpointer, a smaller Whisper model if the accuracy cost is
acceptable, speculative decoding, and starting TTS on the first clause rather
than the first sentence.

**6. Barge-in.** Let the user interrupt mid-reply. Needs the turn loop
restructured around a cancellable reply task, plus echo cancellation so the
assistant does not hear itself.

**7. The cheap-hardware experiment.** Only worth attempting once there is a
working baseline to compare against.

Not planned: wake word, multi-user, plugins or tool calling, mobile. Those are
all reasonable things to want and none of them matter until step 1 works.

## Layout

```
thozhan/
  config.py      environment parsing, validation
  stt.py         mic capture, VAD, Whisper.cpp, script detection
  llm.py         conversation state, llama.cpp, sentence chunking
  tts.py         XTTS-v2, audio output
  visemes.py     phoneme→viseme mapping, extraction, websocket broadcast
  pipeline.py    orchestration and latency instrumentation
web/
  index.html     avatar page
  main.js        three.js scene, websocket client, morph-target application
  assets/        put avatar.glb here (not committed)
scripts/
  download_models.sh
prompts/
  system_tanglish.txt
tests/
  conftest.py    fake stages, so the pipeline is testable without models
```

## Contributing

It is a scaffold; the useful contributions right now are implementations of the
stubs, in roadmap order. If you have Tanglish speech recordings you can share,
that is worth more than code — the evaluation set does not exist yet, and
without it every decision in the Tanglish handling is guesswork.

## Licence

MIT for this code. The models have their own terms — see
[Models](#models) above.

---

*Thozhan (தோழன்) — Tamil for "friend", the male form. The feminine is thozhi.*
