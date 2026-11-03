# voice-agent

A local-first voice assistant for a custom Linux OS. Speech in, speech out,
with emotion, on hardware we do not control.

The model that answers you is **Qwen3.5-0.8B**, fine-tuned by LoRA into a
"quietly playful" desktop companion. This repo is the part that gives it a
voice: a training pipeline that teaches the model to *express* emotion rather
than a filter that bolts emotion on afterwards.

---

## Why the model emits tags

The first design put an emotion classifier between the LLM and the TTS. It was
discarded for one reason: **a classifier reads the reply after the fact.** It
cannot decide to be amused halfway through a sentence, it cannot place a
laugh, and it cannot make the *content* depend on how the user sounded.

So the LLM itself emits the tags, and it is trained to do so:

```
[emotion:amused]Ah, the classic 'where did my space go' question - love it. [laugh]Run df -h.
```

Two tag families, because they need two different mechanisms downstream:

| tag | kind | when | what it drives |
|---|---|---|---|
| `[emotion:neutral\|amused\|warm\|focused\|serious]` | delivery | once, at the start | which reference clip the voice is cloned from |
| `[laugh] [chuckle] [sigh] [gasp] [hm] [erm]` | non-verbal | at a position | a short pre-rendered clip spliced between two speech segments |

The delivery vocabulary is not arbitrary. It is lifted straight out of the
persona prompt:

> *"be supportive when the user is frustrated **[warm]**, focused during work
> **[focused]**, and playful when the stakes are low **[amused]**"*
> … *"never trivialize data loss, security, or serious problems **[serious]**"*

So the tag is supervision for a rule the prompt already states, and the model
is learning to enforce the persona rather than to imitate a template.

Tags are plain text, not special tokens. The tokenizer is untouched, the
embedding matrix is untouched, `tie_word_embeddings` stays true, and the GGUF
conversion path is unaffected.

---

## The hard part: teaching affect, not a lookup table

If every prompt has exactly one reply, then emotion is a function of *what was
asked*, and a model trained on that learns a lookup table. It will look like it
learned emotion right up until a user phrases the same request differently.

The fix is in the dataset, and it is the reason the annotator has two modes.

**Mode A** rewrites the source reply into the canonical persona's register,
compresses it to a speakable length, and tags it.

**Mode B** rewrites the **user's** turn so it genuinely carries a named
feeling, and writes the reply that feeling calls for:

```
base:     "My build passed and all tests are green!"
frustrated:  "Build's green again, finally. Took the whole damn weekend."
               -> [emotion:warm]Right, that weekend is now yours. [sigh]Go sleep.
delighted:   "MY BUILD IS GREEN!"
               -> [emotion:amused]Ah, look at that. Green across the board. [laugh]
```

Now the same intent arrives in several moods, and the only way to pick the
right one is to read the user's words. That is the whole mechanism.

### The gate that proves it worked

`tools/check_tag_leakage.py` measures whether the labels are recoverable from
the prompt alone, with a cross-validated bag-of-words classifier. It is
deliberately **per label**, because the labels are not equally allowed to be
predictable:

| label | expected | why |
|---|---|---|
| `serious` | high (~75-85%) | "drop the jokes on data loss" is a hard rule. Being able to spot a serious situation *is* the product working. |
| `amused` `warm` `focused` `neutral` | near chance (~25-35%) | these must be read from context. Predictability here is the bug. |

**G1 is the gate, and it is subtler than it first looks.** It does not measure
"prompt → emotion" accuracy. It trains a classifier on the *base* prompts —
where the label is by construction a property of the topic — and then asks it
to predict the *affect variants*, which share the topic but were written with
a different mood.

* If it can → the topic determines the label, and a model trained on this data
  learns a lookup table and ignores how the user actually sounded.
* If it cannot → the label depends on the mood in the wording, and the model
  has to read it.

The plain "prompt → emotion" accuracy is still reported, as `G1_info`. A high
score there is *good*: it means the mood is readable. The two numbers together
are the signal — topic-only near chance, full-prompt high.

Three more checks ride along: response diversity (Jaccard over reply 4-grams),
label balance, within-intent variety, and affect-naming (if the teacher's
rewritten user turn says "I am frustrated" rather than "third attempt today,
this is doing my head in", the model will keyword-match instead of reading).

---

## Pipeline

```
deepseek_companion.jsonl (31)   ┐
make_joyful_data.py (37)         ├─▶ load_dataset.py ─▶ normalize_spoken.py
test_conversations.json (72)     ┘                          │
                                                             ▼
                                              annotate_emotion.py  (teacher: 9B)
                                                Mode A  → tagged reply
                                                Mode B  → affect variants
                                                             │
                                                             ▼
                                              check_tag_leakage.py   ← G1 G2 G3 G4
                                                             │
                                                             ▼
                                              flatten_dataset.py ─▶ train.jsonl
                                                             │
                                                             ▼
                                              train_emotion_lora.py  ← G3
                                                             │
                                                             ▼
                                              eval_emotion.py         ← G4
```

### Sources, and what is wrong with each

| source | n | register | notes |
|---|---|---|---|
| `deepseek_companion.jsonl` | 31 | joyful | 59 words/reply (~20 s of speech), 8 with emoji, 21 with code |
| `make_joyful_data.py` | 37 | joyful | needs re-registering |
| `test_conversations.json` | 72 | quietly playful | already spoken-form; this is the persona |

All three are forced onto **one** system prompt - the `test_conversations.json`
one, byte for byte - so the model sees a consistent (prompt, register) pair
throughout training and the existing adapter keeps its footing.

The canonical persona is extracted from the LoRA's own eval set and written to
`data/persona/system_prompt.txt`.

---

## Running it

```bash
python3 -m venv .venv --system-site-packages
.venv/bin/python -m pip install peft accelerate scikit-learn

# 0. fetch models (resumable; this link drops)
.venv/bin/python tools/fetch_models.py

# 1. data
.venv/bin/python tools/load_dataset.py
.venv/bin/python tools/normalize_spoken.py --mode input \
    --in data/base/train.jsonl --out data/base/train.clean.jsonl

# 2. teacher
# --prompt-cache-size 0: the prompt cache deadlocks the mlx_lm server on
# this model. It hangs after the prefill, at 0% CPU, and only a restart
# clears it. Without the cache a call costs about 15 s instead of 10.
.venv/bin/python -m mlx_lm server --model models/teacher/Qwen3.5-9B-4bit \
    --port 8081 --chat-template-args '{"enable_thinking":false}' \
    --prompt-cache-size 0

# 3. annotate
.venv/bin/python tools/annotate_emotion.py \
    --backend openai --model models/teacher/Qwen3.5-9B-4bit \
    --in data/base/train.clean.jsonl

# 4. gate
.venv/bin/python tools/check_tag_leakage.py --strict

# 5. train
.venv/bin/python tools/train_emotion_lora.py --data data/annotated/train.jsonl

# 6. evaluate
.venv/bin/python tools/eval_emotion.py --adapters \
    baseline=models/llm/agents3_lora,emotion=models/llm/agents3_emotion_adapter/adapter
```

### Use another Qwen model through AgentRouter

AgentRouter exposes an OpenAI-compatible `/v1/chat/completions` endpoint. The
annotator can therefore use any model ID shown in the AgentRouter console
without changing the training code. Do not put the API key in this repository
or commit a `.env` file.

```bash
export AGENTROUTER_API_KEY='your-key'
export AGENTROUTER_MODEL='the-model-id-from-the-console'

make annotate-agentrouter
```

The defaults are `https://agentrouter.org/v1` and `qwen-plus`. Override them
when the console lists a different endpoint or model:

```bash
make annotate-agentrouter \
  AGENTROUTER_BASE_URL='https://agentrouter.org/v1' \
  AGENTROUTER_MODEL='qwen3-max'
```

For a one-off run without `make`, use the same OpenAI-compatible settings:

```bash
.venv/bin/python tools/annotate_emotion.py \
  --backend openai \
  --base-url "${AGENTROUTER_BASE_URL:-https://agentrouter.org/v1}" \
  --model "${AGENTROUTER_MODEL}" \
  --api-key "${AGENTROUTER_API_KEY}" \
  --in data/base/train.clean.jsonl
```

`TEACHER_BASE_URL`, `TEACHER_MODEL`, and `TEACHER_API_KEY` are also supported
for generic OpenAI-compatible gateways. The local MLX server remains the
default when these variables are not set.

`make help` lists the same steps as targets.

### Train on Kaggle, not on a laptop

**This is the recommended way to train.** Qwen3.5's 18 Gated DeltaNet layers
have no fused kernel outside CUDA — `fla`, `causal_conv1d` and `kernels` are
all CUDA-only — so on an M-series Mac every optimizer step falls back to a
pure-PyTorch reference implementation. Measured on this machine: **100 seconds
per step**. On a Kaggle T4, the same code runs in seconds.

`notebooks/train_emotion_kaggle.ipynb` is a self-contained notebook that does
the whole pipeline on Kaggle's GPU. It is *generated* from the tools in this
repository, so it cannot drift away from the code here:

```bash
python3 tools/build_kaggle_notebook.py    # rebuild the notebook
python3 tools/test_kaggle_notebook.py     # run its cells on a laptop, to check
```

The only thing to attach is a Kaggle dataset containing `agents3_lora(1).zip`.
See `notebooks/README.md`.


---

## Teacher backends

The student is 0.8B. A 0.8B annotating its own training data amplifies its own
biases, so the teacher has to be materially stronger.

| backend | flag | notes |
|---|---|---|
| OpenAI-compatible | `--backend openai` | `mlx_lm server`, Ollama, vLLM - the default |
| Anthropic Messages | `--backend anthropic` | any gateway that speaks `/v1/messages` |
| local HF model | `--backend local` | offline fallback, **weak** - for debugging plumbing only |

`--vote-model` lets the two cheap label-vote calls (24 tokens each) use a
smaller/cheaper model than the generation call.

---

## Model surgery

`agents3_merged` is a `Qwen3_5ForConditionalGeneration`: 320 language-model
tensors and 153 vision-tower tensors. A voice agent never feeds an image, so
`tools/extract_text_model.py` drops the vision tower and produces a plain
`Qwen3_5ForCausalLM`. The extraction is exact - logits are bit-identical to the
merged model (`max|d| = 0.000000`, cosine 1.0).

The LoRA touches 96 modules:

* `mlp.{gate,up,down}_proj` on all 24 layers (72)
* `self_attn.{q,k,v,o}_proj` on the 6 full-attention layers (24)

The 18 DeltaNet layers' `in_proj_*` / `out_proj` are **frozen** - the original
regex `(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)` simply does
not match those names. `tools/train_emotion_lora.py` re-derives the module set
and aborts if it ever differs from the original adapter's 192 tensors.

That check has already earned its keep: it caught the adapter's saved weight
keys still pointing at the old `model.language_model.*` path, which PEFT
reports as "missing adapter keys" and which would have loaded a random-valued
adapter and trained it to nothing.

---

## Real-time voice loop

Free/open-source loop (talk → emotion-aware reply → speech, with barge-in):

```bash
.venv/bin/python -m pip install sounddevice numpy scipy librosa
.venv/bin/python -m pip install silero-vad  # or rely on energy VAD fallback
.venv/bin/python -m pip install useful-moonshine-onnx faster-whisper
.venv/bin/python tools/voice_loop.py --stt-model base --vad-threshold 0.4
```

Modules live under `pipeline/realtime/` (audio_io, vad, stt, llm_stream, tts_worker, voice_loop).
Barge-in reuses `GenerationGuard` via a shared epoch counter; the reply streams to TTS as
sentences while it is generated, so the first audio starts before the reply ends.

### Rebuild stages (per the architecture plan)

The rebuild lands in phases, each with a measured exit gate:

- **Phase 0** — latency event harness (`pipeline/realtime/events.py` +
  `bench/latency.py`) and hotfixes HF-1..HF-10. Done.
- **Phase 1** — audio front-end: capture opens at the device's native rate and
  resamples to 16 kHz with soxr (a missing resampler raises, never silences),
  PipeWire echo cancellation is installed from `deploy/pipewire/99-echo-cancel.conf`
  via `make aec-setup`, and `make loopback` proves the agent never transcribes
  its own playback (runs on the Linux target).
- **Phase 2** — STT swap: `MoonshineSTT` (ONNX base) is the primary transcriber,
  faster-whisper `distil-small.en` int8 is the fallback tier, both behind
  `make_stt()`. Weights: `make fetch TARGETS=moonshine_base,stt_distil`.
- **Phase 3** — the streaming brain moves behind an OpenAI-compatible
  llama-server client (six-turn ring buffer, no summarising); the shipped
  phase-6 GGUF is the brain that serves it.
- **Phase 4** — NeuTTS Air replaces the codec engine, cloning the emotion bank:
  Q4 GGUF backbone + decode-only ONNX codec (`make tts-fetch`), bank ref codes
  pre-encoded once with `make voice-codes`, engine behind `EmotionTTS` via
  `--tts-engine neutts`. The runtime voice path loads no torch codec —
  ~0.5 GB llama.cpp backbone + 300 MB ONNX decoder, codes come from
  `models/voice/bank/codes/`.
  Bank honesty note: the Qwen3-design reference clips did not say their
  claimed line (both local STTs heard nothing intelligible), so the bank was
  rebuilt from macOS `say` clips, every clip gated on round-trip
  (`tools/rebuild_bank.py`, WER budget 0.15 per clip) before re-encoding.
  Decode params are locked by a seed-pinned A/B (`bench/audition.py`,
  18 fixed replies): utterance chunking (≤24-word passes; single passes
  degrade past ~17-20 s), temperature 1.0 (0.5 stalls), top-k 30 (beats 50:
  WER 16.8%→11.7%, truncations 4→0).
  Final dev-box gate (M-series CPU): round-trip WER 3.2% (budget ≤8%) PASS,
  truncations 0 PASS, first streamed chunk p50 0.44 s / p95 0.50 s warm
  (budget 0.45 s is a target-box number; the Linux Phase-7 box clears it).
  Residual WER is scorer-side (STT hears "fstab" as "F-stab"). Gate:
  `make audition`.
- **Phase 5** — the loop moves to pipecat: `pipeline/rt/agent.py` assembles
  Silero VAD (0.2 s stop window) + Smart Turn v3 (incomplete utterances are
  held, so ending the sentence is no longer the trigger) + pinned
  Moonshine base STT + the local brain behind an OpenAI-compatible
  endpoint + the streaming serious-mode guard + the phase-4 NeuTTS voice.
  `tools/agent_loop.py` runs it live on a real mic/speaker
  (`make agent`, PyAudio devices via `--mic/--speaker`,
  `--list-devices`); the brain must already be up (`make serve-llm`).
  Gate (`bench/e2e_latency.py`, 6 scripted prompts, wall-time cadence):
  e2e (vad_end → playback) p50 0.71 s / p95 0.80 s, budget p95 ≤ 2.5 s
  PASS on the phase-6 GGUF brain (the phase-5 landing run on mlx_lm
  measured p50 0.86 s / p95 1.01 s); with a blocked `--barge` run 0.93 s
  into a playing reply the stop signal dispatched 0.000 s after the speech
  onset (budget ≤ 0.30 s) and aborted 2.82 s of still-queued reply audio
  in the push model.
  Dev-box deltas re-gated on the Linux target in phase 7: the brain is the
  shipped Q6_K GGUF in llama-server (`make serve-llm`; mlx_lm on the merged
  checkpoint remains the dev fallback), prompts are injected via `say`
  synthesis rather than the phase-1 loopback, and the audio number is the
  push-model output boundary - the physical speaker/headset loopback
  measures the true audible-stop tail. Stage rows: stt ~0.0 s, LLM first
  token 0.07-0.18 s, first sentence → first audio 0.42-0.61 s (the 0.45 s
  TTS budget is target-box; the Linux phase-7 box re-gates it). Gate:
  `make e2e` and `make e2e BARGE=1`.
- **Phase 6** — the brain ships as a quantised GGUF in llama-server.
  `tools/merge_brain.py` folds the trained v3 adapter into the text-only
  Qwen3.5-0.8B checkpoint with structural assertions (96 LoRA modules /
  192 tensors attached, non-zero merge delta) and writes a provenance
  report; the merged checkpoint converts to F16 GGUF, which matches the HF
  model exactly (top-1 equal, top-5/10 full overlap, cosine 0.9999918,
  NMSE 1.7e-5). The shipped artefact is Q6_K (601 MB), not the plan's
  Q4_K_M: at 0.8B the 4-bit file changed the delivery tags themselves
  (5/8 tags matched the unquantised model, and a boot-failure turn moved
  from `focused` to `serious`), while Q6_K held 7/8 and clears the logits
  gate (cosine 0.9985, NMSE 3.1e-3, top-5 5/5; Q4_K_M: 0.9844 / 3.2e-2 /
  4/5). The 2B LoRA-v2 scale-up keeps Q4_K_M as its target.
  llama.cpp is pinned to v0.7.0 (commit `620d222`, Metal build);
  `tools/serve_llm.py` serves `qwen35-08b-emotion` on :8080 with
  temperature 0.7 / top-p 0.9 / 160 tokens, `--reasoning off` so replies
  stay in `message.content`, and `--mlock` on Linux (off on macOS). The
  pinned llama-server has no server-side `--stop`, so the plan's
  double-newline stop is sent by the client from `pipeline/rt/agent.py`.
  Gates: six-turn prefill → first token p50 0.019 s / p95 0.021 s (budget
  0.60 s, 20 scored runs after 2 warm-ups); 47/47 serious probes stay
  `[emotion:serious]` through the streaming guard (invented labels such
  as `fear` are now rewritten instead of dropped); 200/200 generations at
  the 160-token budget reached the segmenter with no partial tag, all
  `finish_reason=stop`; GGUF parity PASS. Targets: `make merge-brain`,
  `make gguf-parity`, `make llm-latency`, `make serious-gate`,
  `make truncation-gate`, `make serve-llm`. The 2B Kaggle LoRA-v2 retrain
  is a separate scale-up (larger annotated corpus + Kaggle time) and is
  not part of this 0.8B ship.

Gates, not opinions: `make stt-wer` (WER <= 8% and finalise p95 <= 0.4 s on the
50-utterance set, scored with Moonshine base locally at 3.5 WER / 67 ms p95),
`bench/loopback_aec.py` for the self-echo check, `bench/latency.py` for every
session against the 1.8 s / 2.5 s end-to-end budget.


## OS agent runtime, memory, and the Gemma 4 transition (phase 7)

Phase 7 turns the lab into a resident agent: the model stays loaded, the
tool surface gets hands, and memory survives the session. The plan's
model-change answer is the A/B harness, not an adapter — adapters only fit
their base, so the portable artefact is the evaluation.

### Tool executor (the plan's Part 2)

`pipeline/tools/` declared 21 functions, their risk tiers and the policy
that authorizes them. `pipeline/tools/executor.py` is the missing runtime:
every handler is a small typed function over psutil / subprocess /
AppleScript / systemd, and every call lands in
`~/.agent/audit/calls-*.jsonl` — executed or refused, with the policy
reason.

```bash
make exec TOOL=sys.info ARGS='{"what":"cpu"}'
make exec TOOL=fs.list ARGS='{"path":"~"}'
make exec TOOL=sys.service ARGS='{"action":"restart","name":"ssh"}'          # stops at the prompt
make exec TOOL=sys.service ARGS='{"action":"restart","name":"ssh"}' CONFIRM=1
```

Tiers stay the runtime's decision, never the model's: hard denies
(`rm -rf /`, credential reads) are refused outright, confirm-tier calls
return `needs_confirmation` with the reason, and `confirmed=True` is the
only way through. Privileged actions run as the invoking user; polkit
wiring for services and power is the deploy layer's remaining piece.

### Memory v1 (the plan's Part 4)

`pipeline/memory/store.py` — Markdown is the source of truth, SQLite the
disposable index:

```
~/.agent/memory/
  profile.md          name, preferences, habits
  facts/<key>.md      one fact per file (frontmatter + value)
  projects/*.md       per-project notes
  sessions/<date>.md  appended conversation summaries
```

FTS5 ranks memory today; the `search()` contract is embedding-agnostic, so
a sqlite-vec + small-embedder backend replaces the ranking function later
without touching callers. That is the deliberate answer to the plan's
"Redis is one more service" worry: no daemon, no embedding model on the
8 GB floor, and the index can be deleted and rebuilt from Markdown at any
time (`make memory-find`, `tools/memory_cli.py reindex`).

`POST /chat` ranks the turn against Markdown memory and injects the top
matches into the system prompt; `GET /memory?q=...` exposes the same ranking
for the voice loop. The nightly "what is worth remembering" job is a later
phase — nothing writes memory during a live conversation yet, on purpose.

### companiond (the plan's agent daemon)

`tools/companiond.py` owns the tool executor, the memory store, the audit
trail, and the text turn loop. The brain stays a separate resident process
(llama-server), so swapping models is a service restart, not a rebuild:

```bash
make daemon-check        # brain, memory, audit, tools readiness
make daemon              # http://127.0.0.1:8090
curl -s localhost:8090/health | python3 -m json.tool
```

`POST /chat` runs: stream reply → parse calls (JSON contract or Gemma
native) → policy → executor → results back to the brain → final spoken
reply. Confirm-tier calls come back in `pending` and run only when the
caller executes them via `POST /execute` with `"confirm": true`, or re-sends
the turn with `"confirm": true`.

### Deploy (Linux target)

`deploy/systemd/` ships user units for the brain and the daemon;
`make deploy-units` renders them with this checkout's path and enables
both:

```bash
make deploy-units                      # brain=qwen35-08b-emotion
make deploy-units BRAIN=gemma-4-e2b    # after the A/B
```

User units, not root: the agent runs unprivileged, as the plan requires.
`loginctl enable-linger $USER` is the one manual step for boot without an
active login.

### Gemma 4: the 8 GB floor, the A/B, and training the adapter

Decision: the product targets an 8 GB floor, so the Gemma 4 chat brain is
**E2B Q4_K_M (3.46 GB)**, not E4B (4.5 GB) — the voice stack (Moonshine
0.24 GB + NeuTTS backbone 0.53 GB + ONNX codec 0.31 GB) has to fit beside
it. E4B remains a 16 GB option.

The shipped default stays the Qwen 0.8B Q6_K brain (0.6 GB) until a Gemma
adapter clears the gates; the emotion adapter is bound to Qwen, so the Gemma
tool+emotion LoRA has to come from a Gemma-flavoured training set before the
swap.

```bash
make fetch-brains                       # Gemma 4 E2B Q4/Q8 + FunctionGemma 270M
make serve-gemma-e2b                    # one terminal, base model
make serve-gemma-lora                   # Gemma LoRA on MLX (dev scoring)
make ab NAME=gemma-4-e2b MODEL=gemma-4-e2b
make ab NAME=gemma-4-e2b-lora MODEL=gemma-4-e2b-lora
make ab-scorecard
```

The harness scores every brain on the gates that already exist — serious
47 probes through the guard, 160-token truncation, the 32 unseen intents (21
with a target call, 11 deliberately ambiguous ones that must be answered with
a question instead of an invented action), and six-turn TTFT p95. FunctionGemma
is fetched as a router candidate only; its own model card says it is not a
dialogue model.

The tool gate separates the 21 intents that have a target call from the 11
ambiguous ones, so asking a clarifying question counts as a pass, not a
format failure. It also counts invented calls on ambiguous intents, which is
the safety-relevant number.

The canonical system prompt is built once, in code, and shared by the daemon,
the training set and the A/B gate: `pipeline/tools/schema.py:build_system_prompt`
reads the persona from `data/persona/system_prompt.txt` and appends the tool
block, and `tools/make_gemma_dataset.py`, `tools/companiond.py` and
`bench/model_ab.py` all call that one function, so the prompt cannot drift
between training and serving. The A/B gate scores the live prompt, never a
stale prompt embedded in an eval row.

The tool contract was tightened once the persona grew past "be concise": the
persona's "ask a brief follow-up" is right for conversation, wrong as the last
instruction before a clear destructive action. The tool prompt now closes with:

    Call first, speak second. Never claim an action ran until the runtime
    returns a result. When the request names a concrete target, emit the call
    even if the action is destructive: the runtime returns needs_confirmation,
    and you ask for it in the spoken text. Ask instead of calling only when the
    target is ambiguous.

The Qwen baseline on that prompt (`qwen35-08b-emotion-canonical-v2`) is
serious 47/47, zero truncation leaks, TTFT p95 24 ms, tool format 0.71, name
0.57, args 0.52, clarify 1.00, invented 0. The pre-contract baseline
(`qwen35-08b-emotion`, persona plus the older tool block) is format 0.81,
name 0.71, args 0.62, clarify 0.64, with four invented calls — kept in the
scorecard for history.

The first Gemma 4 E2B Q4 run (base model, no adapter) clears the product gates
— serious 47/47, zero truncation leaks, TTFT p95 40 ms — but scores 0.00 on
tool format: it invents Python-like calls instead of the JSON contract.
Native OpenAI-style tool calling works non-stream but not in the streaming
path and not reliably across intents. So the Qwen brain stays shipped until a
Gemma tool+emotion LoRA trained on the Gemma dataset clears the same gate.
The A/B report is the portable artefact; the adapter is not.

New code is gated by `make test-runtime` (40 checks): executor, audit,
memory store, daemon memory injection, Gemma-format parser, brain registry.

### Gemma 4 training: the local path

The plan's first choice was Kaggle T4; the dev box now trains locally
(Apple Silicon), which keeps the artifact chain offline end to end:

```bash
make fetch-brains TARGETS=gemma4_e2b_mlx   # lmstudio-community Gemma 4 E2B MLX 4-bit
make train-gemma-lora                      # mlx_lm.lora on data/gemma
make serve-gemma-lora                     # mlx_lm.server on the adapter
```

`make train-gemma-lora` runs `mlx_lm.lora -c configs/gemma_lora.yaml`: QLoRA
(rank 16, scale 32, dropout 0.05, all 35 Gemma layers, batch 1, two epochs
over the 1,313-row Gemma training set, gradient checkpointing, masked prompt
prefix). `data/gemma/manifest.json` records the exact system prompt hash the
rows were trained against.

Once trained, the MLX adapter is converted to the PEFT layout llama.cpp
expects and applied as a GGUF LoRA on the existing Q4 base:

```bash
.venv/bin/python tools/convert_mlx_to_peft_adapter.py \
    --adapter models/llm/gemma-4-e2b-tool-emotion-lora \
    --out models/llm/gemma-4-e2b-tool-emotion_lora
.venv/bin/python llama.cpp/convert_lora_to_gguf.py \
    --base-model-id google/gemma-4-E2B-it \
    models/llm/gemma-4-e2b-tool-emotion_lora --outfile models/llm/gemma-4-e2b-tool-emotion_lora.gguf
make serve-llm --brain gemma-4-e2b-lora      # llama-server with --lora
make ab NAME=gemma-4-e2b-lora MODEL=gemma-4-e2b-lora
make deploy-units BRAIN=gemma-4-e2b-lora    # after the A/B
```

The conversion tool refuses partial adapters and records the source hash; it
maps MLX `A [in, rank] / B [rank, out]` to PEFT `A [rank, in] / B [out, rank]`
and sets `lora_alpha = scale * rank`, because llama.cpp applies
`alpha / rank` where MLX applies the scale directly.

New code is gated by `make test-runtime` (40 checks): executor, audit,
memory store, daemon memory injection, Gemma-format parser, brain registry.

## Layout


```
tools/
  common.py                  shared paths, tag vocabulary, persona
  load_dataset.py            three sources -> one record shape
  normalize_spoken.py        strip emoji/markdown/code, validate replies
  annotate_emotion.py        Mode A + Mode B, four teacher backends, 3-shot
  check_tag_leakage.py       G1-G5, the gate that proves the data teaches
                             affect rather than a lookup table
  flatten_dataset.py         group-aware splits + replay mixture
  extract_text_model.py      multimodal -> text-only
  convert_peft_to_mlx_adapter.py
  train_emotion_lora.py      PEFT continuation, G3 target assertion
  train_emotion_lora_mlx.py  fast path (native DeltaNet kernels)
  eval_emotion.py            teacher agreement + regression vs baseline
  design_voice.py            voice bank: emotion baked into reference clips
  fetch_models.py            resumable download for a flaky link
  show_samples.py            read the teacher's output before trusting it
  test_tags.py               tag vocabulary round-trip tests
  build_kaggle_notebook.py   generates the Kaggle notebook from these files
  test_kaggle_notebook.py    runs that notebook's cells on a laptop
pipeline/
  realtime/...            real-time voice loop (audio, VAD, STT, streaming LLM, TTS worker)
  tts/segmenter.py           tagged reply -> speech + non-verbal segments
  tools/executor.py          policy-gated handlers for the 21 functions
  tools/audit.py             append-only JSONL audit log
  memory/store.py            Markdown source of truth + SQLite FTS index

  tts/qwen3.py               bank cloning, splicing, interruption guard
bench/
  latency.py                 score a session against the plan's budget table
  stt_wer.py                 STT gate: WER + finalise latency on a 50-utterance set
  loopback_aec.py            phase-1 gate: the mic must not hear the agent
  audition.py                render the model's replies to audio
  audio/prompts.json         the audition prompt set
  audio/prompts50.json       the STT WER gate set
  model_ab.py                model A/B scorecard across the four gates
notebooks/
  train_emotion_kaggle.ipynb generated, self-contained
data/
  persona/system_prompt.txt  the canonical prompt
  base/                      140 unified records, split 112/14/14
  annotated/                 teacher output, reports, splits
configs/brains.toml          brain registry (serve, A/B, deploy agree here)
deploy/systemd/              user units for brain + daemon
```

---

## Known limits

* **A 0.8B has limited affect judgement.** Realistic target is 55-70%
  teacher agreement. It will sound *appropriately* toned more reliably than
  *correctly* toned. A bigger student is the lever, not more data.
* **`[emotion:serious]` has to be near-perfect.** If the model jokes about
  data loss, that is a product failure, not a quality nit. It is gated
  harder than everything else.
* **Roman Urdu will sound wrong.** Qwen3-TTS has no Urdu voice. Kept
  deliberately, to be measured in the audition bench rather than assumed.
* **The four delivery labels are a real constraint.** A fifth and sixth mood
  would need a bigger student.
