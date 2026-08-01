# Roadmap

Ordered by what unblocks the most. Every phase names what has to be true before
it is worth starting, so the sequencing is a decision rather than a preference.

The honest summary up front: **phase 0 has not been done.** Everything below it
is architecture that exists in code and has never processed a real utterance.
Until one turn works end to end, none of the numbers in this file mean anything.

---

## Phase 0 — one turn, end to end

Nothing else matters until this works.

Mic capture and VAD, Whisper transcription, llama.cpp generation, XTTS
synthesis, host-side playback. No avatar, no visemes, no streaming, no
endpointing. Get a real latency number for the first time and find out how wrong
the budget in the README is.

| Task | File | State |
|---|---|---|
| Microphone capture, VAD segmentation | `thozhan/stt.py` | stub |
| Whisper.cpp model loading and decode | `thozhan/stt.py` | stub |
| llama.cpp loading and streaming generation | `thozhan/llm.py` | stub |
| XTTS-v2 loading and streamed synthesis | `thozhan/tts.py` | stub |
| Audio playback | `thozhan/tts.py` | stub |
| CUDA auto-detection | `thozhan/config.py` | stub |

**Exit criterion:** `python -m thozhan.pipeline` holds a conversation, and
`logs/latency.jsonl` contains real per-stage timings.

**Watch for:** the VRAM budget. Run
`python -c "from thozhan.residency import plan_for_this_machine; print(plan_for_this_machine().summary())"`
first. On an 8 GB card the default stack does not fit and the planner will say
so, along with what to change.

---

## Phase 1 — the avatar moves

Websocket server, then the crude viseme path, then the browser end to end.

| Task | File | State |
|---|---|---|
| Websocket server and broadcast | `thozhan/visemes.py` | stub |
| Energy-based viseme extraction | `thozhan/visemes.py` | stub |
| Static file serving for `web/` | `thozhan/visemes.py` | stub |

`EnergyVisemeExtractor` is deliberately crude — it cannot tell "ma" from "aa" —
but it is language-independent and proves the whole websocket-to-morph-target
path before any alignment work starts.

The browser side is already written, including procedural blinking, saccades,
breathing and head motion. Those matter more than lip-sync accuracy for
perceived quality: a face that only moves its mouth reads as a corpse.

**Exit criterion:** the avatar's mouth moves in time with the audio.

---

## Phase 2 — latency

The three changes that attack the ~2000 ms budget. All three are implemented and
wired into `Pipeline`; none has been measured.

### 2a. Semantic endpointing — the biggest single win

`AUDIO_SILENCE_MS=700` is a fixed cost on every turn, and it is wrong in both
directions: set it low and the assistant interrupts someone who paused to think,
set it high and every exchange drags.

`HeuristicTurnDetector` decides from what was said instead. A transcript ending
in `aana` ("but") or `oru` ("a/one") cannot be finished; one ending in a finite
verb with falling intonation almost certainly is.

- Implemented: `thozhan/turn_detect.py`
- Benchmarkable today: `python -m bench.harness --manifest ... --endpointing-only`
- Weights are untuned first guesses. Tune against the corpus.
- Watch `cut_in_rate` above all — a detector that saves 400 ms while
  interrupting 5% of turns is worse than no detector at all.

**Expected:** ~400 ms recovered. **Measured:** nothing yet.

### 2b. Streaming STT

Whisper currently starts working when the user stops. It should be ~90% done by
then. LocalAgreement-2 makes repeated whole-buffer decoding behave like
streaming by committing a word only once two consecutive decoder runs agree.

- Implemented and tested: `thozhan/streaming.py`
- Missing: `WhisperStreamingDecoder.decode_words`, which needs word-level
  timestamps from whisper.cpp
- Cost: roughly `buffer_seconds / min_decode_s` times the compute of one batch
  decode. Real, and worth it only while the GPU is otherwise idle
- Watch for Whisper's silence hallucinations ("Thank you.", subtitle credits) —
  LocalAgreement will commit them happily if two runs agree

**Expected:** ~250 ms. **Measured:** nothing yet.

### 2c. Clause chunking

Start synthesis at the first clause instead of the first full stop.

- Implemented and tested: `thozhan/llm.py`, `split_clauses` / `clause_chunks`
- Trade-off is prosody: XTTS renders each chunk independently, so splitting
  mid-sentence flattens intonation across the break. `min_chars` guards it
- Both strategies are available via `chunker()` so the trade can be measured
  rather than argued about

**Expected:** ~200 ms. **Measured:** nothing yet.

### 2d. Speculative execution

Lower priority — do these only after 2a–2c are measured.

- **Prefill** on partial transcripts (`LlamaCppLLM.prefill`, stub). Saves
  prompt-eval time by spending idle GPU. Measure the discard rate first: above
  ~30% revisions the wasted work contends with TTS and the net is negative
- **Speculative decoding** with Llama 3.2 1B as draft. 2–3× on accepted tokens,
  and the draft model costs VRAM the budget may not have

**Target after phase 2:** ~700 ms to first audio.

---

## Phase 3 — the corpus

**This is the moat.** Everything in phase 4 depends on it, and it is the one
thing here that cannot be shortcut with more code.

There is no public Tanglish speech dataset. Not a small one — none. Every
decision in this project's Tamil handling is currently a guess.

| Task | File | State |
|---|---|---|
| Recording and annotation pipeline | `scripts/collect_data.py` | implemented |
| Manifest format, validation, splits | `bench/datasets.py` | implemented |
| Script-blind evaluation metrics | `thozhan/metrics.py` | implemented |
| **The recordings themselves** | — | **does not exist** |

What the corpus needs:

- **50+ speakers.** Fewer and the models learn voices rather than the language.
  `Manifest.describe()` warns below 10
- **20+ hours** before a fine-tune is worth attempting; `finetune_whisper.py`
  refuses below 10 without `--force`
- **Parallel script.** Both romanised and Tamil-script transcripts. This is the
  single most valuable property — it makes transliteration trainable instead of
  rule-based, and gives G2P an exact reference
- **Spontaneous speech, not read speech.** People code-switch far less when
  reading aloud, which is exactly the wrong distribution. The prompts in
  `collect_data.py` are open questions for this reason
- **Varied recording conditions.** A corpus recorded only in quiet rooms
  produces a system that only works in quiet rooms
- **Speaker-disjoint splits.** `assign_splits` enforces this. A speaker in both
  train and test turns the test set into a memorisation check and silently
  inflates every number

Releasing this corpus would be a larger contribution than the rest of the
repository combined.

---

## Phase 4 — Tanglish quality

Blocked on phase 3. Attempting any of it without the corpus means tuning against
intuition.

### 4a. Fine-tune Whisper on romanised targets

Makes `normalise_tanglish` unnecessary by moving the script decision into the
weights. Whisper stops choosing between Tamil script and romanised because
romanised is simply what it learned to produce.

- Script written: `scripts/finetune_whisper.py`
- Missing: the data collator and metrics (marked TODO), plus the corpus
- Consider starting from IndicWhisper rather than vanilla — better Tamil baseline
- **Score with `phoneme_error_rate`, not WER.** WER counts script choice as
  error, and optimising against it will make the model worse

### 4b. LoRA the LLM to stop the English drift

Llama 3.1 produces Tanglish for a turn or two and then reverts, because English
is where its probability mass lives. Prompting fights the prior and the prior
wins.

- Script written: `scripts/finetune_llm.py`
- The CMI filter is the part that makes synthetic data viable — a generator
  asked for Tanglish produces a lot of near-English, and the filter rejects it
  automatically
- **CMI counts tokens, it does not check grammar.** Have a native speaker read a
  sample before training on thousands of generated examples

### 4c. Controllable code-mix ratio

Nobody has done this. A slider from near-Tamil to near-English, natural at every
point, is a genuinely novel demo and a paper.

- Measurement implemented and tested: `thozhan/codemix.py`
- Controller implemented; `LogitBiasController.apply` is a stub
- Requires 4b first, and the training set must **vary** its mixing ratio — train
  entirely at one level and the model has no representation of any other, which
  makes the controller useless

### 4d. Unified phonemiser

Solves the XTTS one-language-per-call problem by handing it phonemes instead of
text.

- Implemented: `thozhan/phonemes.py`, including Tamil's positional voicing
  (word-initial, geminate, post-nasal, intervocalic). Getting that right is most
  of what separates natural Tamil TTS from the flat robotic kind
- Weakest link is romanised Tamil, which has no standard orthography. Better
  approach: transliterate to Tamil script first, then run `tamil_g2p`
- English G2P falls back to poor rules without CMUdict — install `nltk` or
  `g2p-en`

---

## Phase 5 — real lip sync

Independent of phases 3 and 4, and **the data problem here is easy**: TTS
generates unlimited audio with known phoneme timings, so training pairs cost
nothing but compute. Worth doing early for that reason.

| Task | File | State |
|---|---|---|
| ARKit blendshape vocabulary and expansion | `thozhan/blendshapes.py` | implemented |
| Cohen-Massaro dominance blending | `thozhan/blendshapes.py` | implemented |
| Mel spectrogram features | `thozhan/blendshapes.py` | implemented |
| Training-pair generation | `scripts/finetune_blendshapes.py` | stub |
| Model training and ONNX export | `scripts/finetune_blendshapes.py` | implemented |
| Inference | `thozhan/blendshapes.py` | stub |

**Check first whether XTTS can expose its own internal durations.** Its GPT
decoder has alignment information; if it can be read out, you get exact phoneme
timings for free and the entire forced-aligner question disappears.

The dominance blender already produces genuine coarticulation — the lips round
during the /b/ in "boo" because the /uː/ has wider dominance reaching backwards.
The network exists to distil that into something that works from raw audio,
including on romanised Tanglish where the phonemiser is guessing.

Ceiling: the blender's quality. Exceeding it needs real facial capture paired
with speech, which is a different and much larger project.

---

## Phase 6 — barge-in

Let the user interrupt. A turn-based assistant makes you sit through a wrong
answer.

| Task | File | State |
|---|---|---|
| Cancellable reply task | `thozhan/pipeline.py` | implemented |
| Conversation state machine | `thozhan/aec.py` | implemented |
| Interruption vs backchannel detection | `thozhan/aec.py` | implemented |
| Echo cancellation | `thozhan/aec.py` | stub |

Echo cancellation is the blocker. Without it the assistant hears its own output
and interrupts itself; `config.py` warns when barge-in is enabled without it.
Headphones make `NullEchoCanceller` correct, which is a legitimate way to ship
this early.

The reference signal must be delay-aligned against true output latency. Measure
it once at startup with a chirp and correlate — a misaligned canceller is worse
than none.

---

## Phase 7 — usefulness

An assistant that only answers questions is a demo.

| Task | File | State |
|---|---|---|
| Episodic and semantic memory | `thozhan/memory.py` | implemented |
| Fact extraction from conversation | `thozhan/memory.py` | stub |
| Tool registry, schemas, risk gate | `thozhan/tools.py` | implemented |
| Tool implementations | `thozhan/tools.py` | stubs |

Memory works today with a dependency-free hashing embedder. It does lexical
matching only — "call" and "phone" are unrelated to it — but it is script-blind,
which most English-trained sentence embedders are not. **Measure before
assuming the neural option is better on Tanglish.**

Fact extraction must be selective and off the hot path. Storing every statement
buries the facts that matter under "user said hello", and extracting during a
turn adds latency to every reply for a benefit that can wait.

Tools are gated by risk because the threat is a confused model, not a malicious
user. An LLM that mis-hears "delete the meeting from my calendar" calls the tool
with complete confidence.

Any tool that reaches a cloud API undoes the point of the project. Home
Assistant's local API and a self-hosted CalDAV server are the right shapes.

---

## Phase 8 — cheap hardware

Only worth attempting once there is a working baseline to compare against.

Plausible target: Whisper `small` plus a 3B model plus XTTS, on something like an
Orange Pi 5 or a used desktop with a 3060. Expect several seconds to first audio
and materially worse Tamil — quantisation degrades Tamil before English, so
verify with the eval set rather than assuming English benchmarks transfer.

Whether the result is still useful is an open question, not a claim.

---

## Not planned

Wake word, multi-user, mobile, and any cloud fallback. All reasonable to want;
none matters until phase 0 works.

**Speech-to-speech** deserves a specific note. Models like Moshi that consume and
emit audio tokens directly would cut latency to ~200 ms and enable true
full-duplex conversation. It is the correct long-term architecture and it is
currently impossible here: no open speech-language model supports Tamil. Phase 3
is a prerequisite for even attempting it.

---

## Measuring any of this

```bash
python -m bench.harness --manifest data/tanglish/test.jsonl --name baseline --output reports/baseline.json
```

Budgets are declared in `bench/harness.py` and the run exits non-zero when one
is exceeded, so a regression fails on the commit that caused it rather than
being noticed three weeks later. `--compare` diffs against a stored baseline.

`--endpointing-only` runs without any models and produces real numbers today.
