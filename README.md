# Thozhan

A self-hosted voice assistant that speaks Tanglish — Tamil-English code-mixed
speech — and drives a lip-synced 3D avatar. Everything runs on your own
machine. No cloud APIs, no telemetry, no account.

**Status: scaffold. The model calls are stubbed and nothing speaks yet.**
The architecture, algorithms and instrumentation are written and tested; the
four model backends are not. See [Current status](#current-status) before you
invest time in this.

---

## What it is

Six stages in a loop:

1. Capture microphone audio, segmented into utterances by a voice activity
   detector and a semantic endpointer.
2. Transcribe with **Whisper.cpp**, streaming, while the user is still talking.
3. Generate a reply with **Llama 3.1 8B Instruct** via **llama.cpp**.
4. Synthesise speech with **XTTS-v2**, using a cloned voice.
5. Extract visemes — mouth shapes — from the synthesised audio.
6. Stream those to a browser page that applies them as morph-target weights on a
   GLB avatar.

The stages are streamed and overlapped: the LLM's first clause goes to TTS while
it is still writing the second, so the avatar starts speaking before the reply
is finished.

## Why Tanglish

Bilingual Tamil speakers do not speak Tamil or English. They speak both in the
same sentence — "naan meeting ku poren", "call panniten", "adhu configure panna
mudiyala". Assistants force a choice: pick a language, get a monolingual
response. Answering in either pure Tamil or pure English sounds equally
unnatural to someone who talks like that.

This turns out to be hard, and the difficulty is not evenly spread:

- **Whisper** has no code-mixed training data. It returns the same utterance as
  Tamil script one time and romanised the next, and occasionally translates.
- **Llama 3.1** has some Tamil in its pretraining mix, but not much. It drifts
  back to English after a few turns.
- **XTTS-v2** takes one language code per call and applies one phonemiser to the
  whole string. There is no Tanglish setting.

Three answers are implemented, and one is not:

- [`thozhan/phonemes.py`](thozhan/phonemes.py) removes the XTTS problem by
  phonemising Tamil and English separately into one shared IPA inventory, so
  there is no language left to declare. Includes Tamil's positional voicing —
  the plosive series க ச ட த ப has four surface realisations depending on
  context, and getting that wrong is most of what makes Indian TTS sound flat.
- [`thozhan/codemix.py`](thozhan/codemix.py) makes mixing measurable and
  controllable: per-token language identification for romanised Tamil, the
  Gambäck & Das Code-Mixing Index, and a controller that steers generation
  towards a target ratio.
- [`thozhan/metrics.py`](thozhan/metrics.py) scores transcription with a
  script-blind phoneme error rate, because WER counts "நான் போறேன்" versus
  "naan poren" as near-total failure when both are correct.
- **The corpus does not exist.** No public Tanglish speech dataset exists, so
  every decision above is currently a guess. The tooling to build one is in
  [`scripts/collect_data.py`](scripts/collect_data.py) and
  [`bench/datasets.py`](bench/datasets.py). This is the highest-value missing
  piece in the project.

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
        │  webrtcvad frames  ──►  turn_detect.py
        │                         semantic endpointing: decides the turn is over
        │                         from what was said, not from a fixed timer
        ▼
   ┌─────────────────────┐
   │  STT                │  Whisper.cpp, large-v3, language hint "ta"
   │  stt.py             │  streaming.py runs it continuously during speech and
   │  streaming.py       │  commits words only once two decodes agree
   └────┬────────────────┘
        │  Transcript(text, script, confidence)
        ▼
   ┌─────────────────────┐
   │  LLM                │  Llama 3.1 8B Instruct, Q4_K_M, llama.cpp
   │  llm.py             │  memory.py injects recalled facts into the prompt
   │  codemix.py         │  codemix.py steers the Tamil/English ratio
   └────┬────────────────┘
        │  streamed tokens
        │  clause_chunks() regroups them into speakable units
        │  ── this seam is what lets synthesis start early ──
        ▼
   ┌─────────────────────┐
   │  TTS                │  XTTS-v2, voice cloned from a 10 s reference
   │  tts.py             │  phonemes.py phonemises Tamil and English into one
   │  phonemes.py        │  shared inventory, so no language code is needed
   └────┬────────────────┘
        │  streamed AudioClip chunks @ 24 kHz
        ├──────────────────────────┐
        ▼                          ▼
   ┌─────────────────────┐   ┌──────────┐
   │  Visemes            │   │ speaker  │
   │  visemes.py         │   └────┬─────┘
   │  blendshapes.py     │        │
   │  → 15 visemes or    │        │ aec.py watches for the user interrupting
   │    52 ARKit shapes  │        │ and cancels the reply mid-sentence
   └────┬────────────────┘        │
        │  websocket, JSON, batched per audio chunk
        ▼
   ┌─────────────────────────────────────┐
   │  Browser — web/index.html           │
   │  three.js + GLB, morph targets      │
   │  playback clocked off AudioContext  │
   │  plus blinks, saccades, breathing   │
   └─────────────────────────────────────┘

   pipeline.py   wires all of the above and times every hop
   config.py     reads .env and validates it at startup
   residency.py  decides what fits in VRAM before anything is loaded
   metrics.py    scores transcription, latency, endpointing, lip sync
```

### Latency is the metric

A voice assistant that answers correctly in four seconds feels broken. The
number that matters is **time to first audio**: the gap between you finishing
your sentence and the avatar starting to speak. Everything after that overlaps
with playback.

`pipeline.py` records per-stage timings for every turn and writes them to
`logs/latency.jsonl`.

| Stage | Naive | With what is implemented |
|---|---|---|
| End-of-turn detection | ~700 ms fixed VAD tail | ~150-300 ms, semantic |
| Whisper large-v3, 3 s utterance | ~300 ms | ~50 ms, streamed during speech |
| Llama time-to-first-token | ~150 ms | ~150 ms |
| First speakable chunk generated | ~400 ms sentence | ~200 ms clause |
| XTTS-v2 first audio chunk | ~400 ms | ~400 ms |
| Visemes for first chunk | ~50 ms | ~50 ms |
| **Time to first audio** | **~2000 ms** | **~1000 ms** |

**None of these have been measured.** The left column is taken from published
benchmarks of the individual components; the right column is what the
architecture should manage once the model backends exist. Finding out how wrong
both are is what [`bench/harness.py`](bench/harness.py) is for — it enforces
declared budgets and exits non-zero when one is exceeded.

## Current status

Scaffold. Structure, algorithms, orchestration and instrumentation are written
and tested. Every model call is stubbed.

### Implemented and tested

| Component | File |
|---|---|
| Config, `.env` loading, cross-field validation | `config.py` |
| Pipeline orchestration, async wiring, barge-in task cancellation | `pipeline.py` |
| Latency instrumentation and percentiles | `pipeline.py` |
| LocalAgreement-2 streaming policy and buffer management | `streaming.py` |
| Semantic endpointing, Tanglish-aware | `turn_detect.py` |
| Sentence and clause chunking | `llm.py` |
| Language tagging, CMI, switch-point fraction, bias controller | `codemix.py` |
| Tamil G2P with positional voicing; unified Tamil+English inventory | `phonemes.py` |
| WER, CER, script-blind phoneme error rate, latency, lip-sync metrics | `metrics.py` |
| ARKit blendshapes, dominance coarticulation, mel features | `blendshapes.py` |
| Episodic and semantic memory, hashing embedder, vector search | `memory.py` |
| Tool registry, schema generation, risk gating | `tools.py` |
| VRAM budgeting, residency planning, GPU probing | `residency.py` |
| Barge-in detection and conversation state machine | `aec.py` |
| Viseme data model and wire format | `visemes.py` |
| Corpus manifest, validation, speaker-disjoint splits | `bench/datasets.py` |
| Benchmark harness with budgets and baseline comparison | `bench/harness.py` |
| Browser avatar: morph targets, audio clock, procedural life | `web/main.js` |

### Stubbed

| Component | File |
|---|---|
| Microphone capture and VAD | `stt.py` |
| Whisper.cpp transcription | `stt.py`, `streaming.py` |
| llama.cpp generation, speculative prefill | `llm.py` |
| XTTS-v2 synthesis and playback | `tts.py` |
| Viseme extraction, both backends | `visemes.py` |
| Websocket server | `visemes.py` |
| Neural blendshape inference | `blendshapes.py` |
| Echo cancellation | `aec.py` |
| Fact extraction, tool implementations | `memory.py`, `tools.py` |
| CUDA auto-detection | `config.py` |

### Does not exist

- **The Tanglish speech corpus.** Tooling is written; the recordings are not.
- **Every trained checkpoint** — the Whisper LoRA, the LLM LoRA, the turn
  detector, the blendshape model. Training scripts are in `scripts/`; none has
  been run.

Stubs raise `NotImplementedError` rather than returning plausible-looking
values. Running `python -m thozhan.pipeline` today gets as far as building the
stage objects and then stops on the first stub it hits. That is the intended
behaviour for a scaffold: a stage that fakes its output makes the whole system
look like it works.

Every stub carries `TODO` comments describing the intended approach, including
the parts that are still open questions.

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

### Check the VRAM budget first

```bash
python -c "from thozhan.residency import plan_for_this_machine; print(plan_for_this_machine().summary())"
```

This is worth doing before downloading 8 GB of weights. On an 8 GB card the
default stack does not fit, and the planner says so along with what to change.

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

Then edit the model paths. `.env.example` documents every variable, including
the streaming, endpointing, code-mix, memory, tools and barge-in settings.

Verify:

```bash
python -c "from thozhan.config import Config; Config.from_env().validate_paths()"
```

### Avatar

Put a GLB with Oculus-style `viseme_*` or ARKit blendshape morph targets at
`web/assets/avatar.glb` — a [Ready Player Me](https://readyplayer.me) export
with "Oculus Visemes" enabled has both. See
[`web/assets/README.md`](web/assets/README.md). Without one, the page falls back
to a grey sphere with a box for a jaw, which verifies the viseme path but is not
an avatar.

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

477 tests, covering everything implemented. The pipeline tests run the full
orchestration against fake stages, so they pass on a machine with no GPU and no
weights. Stubs are asserted to raise rather than to return anything.

### Benchmarks

```bash
python -m bench.harness --manifest data/tanglish/test.jsonl --name baseline --endpointing-only
```

`--endpointing-only` needs no models and produces real numbers today, given a
manifest. Everything else waits on the model backends.

## Hardware

**Development target** — Lenovo LOQ, RTX 4070 Laptop (8 GB VRAM), 16 GB RAM.

VRAM is the binding constraint. `thozhan/residency.py` does this arithmetic
properly, including activation memory, which back-of-envelope budgets routinely
forget:

| | VRAM |
|---|---|
| Llama 3.1 8B Q4_K_M @ 8k ctx, with KV cache | ~5.9 GB |
| Whisper large-v3, with activations | ~2.5 GB |
| XTTS-v2, with activations | ~2.2 GB |
| **Total** | **~10.6 GB** |

That does not fit in 8 GB, and it does not fit after moving Whisper to the CPU
either. The planner will tell you a plan "fits" while having pushed the LLM off
the GPU — check `plan.viable`, not `plan.fits`, because a 15× slower LLM is not
an assistant. `suggest_alternatives()` lists the real options: smaller Whisper,
lower `LLAMA_N_CTX`, or a harsher quant, with the quality cost of each noted.

Some 4070 Laptop configurations ship 12 GB, in which case everything fits.

**Stretch goal** — run a quantised build on cheap hardware. Not attempted. See
[ROADMAP.md](ROADMAP.md) phase 8.

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the full sequencing, with the prerequisites and
open questions for each phase.

The short version:

0. **One turn, end to end.** Nothing else matters until this works.
1. The avatar moves — websocket server plus the crude viseme path.
2. Latency — semantic endpointing, streaming STT, clause chunking. All three
   implemented, none measured.
3. **The corpus.** The highest-value missing piece, and the one thing that
   cannot be shortcut with more code.
4. Tanglish quality — the fine-tunes and the controllable mixing ratio. Blocked
   on 3.
5. Real lip sync. Data problem is easy here; worth doing early.
6. Barge-in. Blocked on echo cancellation.
7. Memory and tools.
8. Cheap hardware.

## Layout

```
thozhan/
  config.py        environment parsing, cross-field validation
  stt.py           mic capture, VAD, Whisper.cpp, script detection
  streaming.py     LocalAgreement-2 streaming transcription policy
  turn_detect.py   semantic endpointing, Tanglish-aware
  llm.py           conversation state, llama.cpp, sentence/clause chunking
  codemix.py       language tagging, CMI, code-mix control
  phonemes.py      Tamil G2P with allophony, unified Tamil+English inventory
  tts.py           XTTS-v2, audio output
  visemes.py       viseme model, extraction, websocket broadcast
  blendshapes.py   ARKit shapes, coarticulation, mel features, neural model
  memory.py        episodic and semantic memory over SQLite
  tools.py         local tool registry with risk gating
  aec.py           echo cancellation, barge-in detection, state machine
  residency.py     VRAM budgeting and model placement
  metrics.py       WER, CER, phoneme error rate, latency, lip-sync scoring
  pipeline.py      orchestration and latency instrumentation
bench/
  datasets.py      corpus manifest format, validation, splits
  harness.py       benchmark runner with budgets and baseline comparison
web/
  index.html       avatar page
  main.js          three.js scene, websocket client, procedural life
  assets/          put avatar.glb here (not committed)
scripts/
  download_models.sh
  collect_data.py            record and annotate the corpus
  finetune_whisper.py        LoRA, romanised targets
  finetune_llm.py            LoRA, Tanglish register
  finetune_blendshapes.py    audio to ARKit blendshapes
prompts/
  system_tanglish.txt
tests/
  conftest.py      fake stages, so the pipeline is testable without models
```

## Contributing

The useful contributions right now, in order:

1. **Tanglish speech recordings.** Worth more than any code in this repository.
   `python scripts/collect_data.py record --speaker <id>` will walk you through
   it. The corpus does not exist and nothing in phase 4 is possible without it.
2. Implementations of the phase 0 stubs.
3. A native-speaker review of `TAMIL_FUNCTION_WORDS` and `TAMIL_SUFFIXES` in
   `codemix.py`, and of the allophony rules in `phonemes.py`. Both are written
   from reference grammars and have never been checked by someone who speaks the
   language natively.

## Licence

MIT for this code. The models have their own terms — see [Models](#models) above.

---

*Thozhan (தோழன்) — Tamil for "friend", the male form. The feminine is thozhi.*
