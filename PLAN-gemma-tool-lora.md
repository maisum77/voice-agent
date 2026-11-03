# Plan: Gemma 4 tool LoRA -> shipped conversational brain

Goal: a Gemma 4 E2B + LoRA brain that clears every `make ab` gate at or above the
Qwen line, then becomes the default brain on the 8 GB floor. Qwen
(`qwen35-08b-emotion`) stays shipped until that happens.

Gate bar (Qwen canonical-v2 baseline, README lines 539-544):

| gate | bar |
|---|---|
| serious | 47/47 |
| truncation leaks | 0 (tag rate 1.0) |
| tools format_valid | >= 0.71 |
| tools function_match | >= 0.57 |
| tools args_exact | >= 0.52 |
| clarify_ok | >= 1.00 |
| invented_calls | 0 |
| TTFT p95 | <= 0.60 s on the dev box, re-checked on the Linux target |

## Status (2026-11-03)

- [x] P0 housekeeping: stale `:8080` server stopped (was PID 39878)
- [x] P1 notebook patched: tokenizer-sized window, prompt/completion + `completion_only_loss`, rank 16 / alpha 32, mask assert, per-checkpoint call-sanity gate (marker check fixed; call-bearing valid rows only)
- [x] P2 dataset audit: `make audit-gate` added; 0/32 gate probes leaked; 1 conflicting label resolved (`proc.list` vs `shell.run`)
- [x] P3 training: the supplied zip is a **completed 2-epoch run** (328 steps, eval token accuracy 0.945), not the interrupted 410-step local run
- [x] P4 conversion: `make convert-gemma-lora` -> 410 tensors, 48.3 MB; adapter template hash recorded
- [x] P5 gate round 1: serious 47/47, truncation clean, TTFT p95 0.056 s, tools **format 1.00 / name 0.86 / args 0.81**
- [ ] P5 round 2: clarify gate is **0.727 with 3 invented calls** (`delete the temporary files`, `install the dependencies`, `restart the service`); dataset v5 adds 71 targeted ambiguity rows (70 kept after dedupe) across service/package/delete/open/settings, with `make audit-gate` PASS (1,381 train / 28 valid; 967 call / 442 clarify)
- [ ] P5 round 2: warm-start retrain on the v5 set (~191 steps), then re-run replay + `make ab`

## Diagnosis from round 1 (evidence)

| # | Finding | Evidence |
|---|---------|----------|
| 1 | Dataset is **not** the problem | 967/1,312 rows in `data/gemma/train.jsonl` lead with the OPEN marker + JSON call + CLOSE + spoken text; 371 are deliberate clarify/no-call contrasts, all with `[emotion:tag]`. The wire markers and schema live once in `pipeline/tools/schema.py:TOOL_PROMPT` -- copy them from there, never retype. |
| 2 | Window was fine, in fact | Real Gemma tokenizer over the rows: p50 818, p95 837, p99 844, max 856 tokens -- all under the old `MAX_SEQ=1024`. The auto length audit stays as a guard for future data growth, but truncation was not the cause. |
| 3 | Masking unpinned | TRL `SFTTrainer` defaults for `messages` datasets drifted across versions; the notebook never asserted which tokens are labelled. Fixed with prompt/completion pairs + an explicit mask assert. |
| 4 | Hyperparameter provenance mismatch | Notebook had `LORA_ALPHA=512`; the shipped adapter is `rank=16, alpha=32` (the MLX export). The adopted weights came from an unrecorded run; round 2 pins 16/32 in both places. |
| 5 | **Undertrained weights (prime cause)** | The local MLX run stopped at 410/2,626 steps (16%); only 200/400 checkpoints existed. The shipped adapter's `rank=16, alpha=32` matches that run, not this notebook. The evaluated GGUF therefore came from an interrupted schedule. |
| 6 | No pre-conversion sanity gate | The first tool-call check happened at `make ab`, after GPU time and GGUF conversion. Round 2 adds a per-checkpoint sampler that requires the call marker on held-out rows. |
| 7 | Clarify coverage gap | The old set had zero ambiguity examples for restart/service and open/file families, so the model guessed a target (`sshd`, `dependencies`, `~/tmp`) on exactly those three gate probes. Fixed with `data/tool/ambiguity.jsonl` (71 rows) merged by the builder. |

What round 1 proved works: the adapter loads and steers output (emotion match
0.0 -> 0.53 on the live gate), serving via llama-server `--lora` is sound, and
the failure is specific: 0 tool calls on 21 intents, 0 invented (it never
attempts a call), and it verbalizes actions ("Copying the file.") that never ran.
That is the worst failure mode for an agent and is exactly what an adapter that
never finished its schedule looks like.

## Loop policy

One loop = patch notebook -> train on Colab/Kaggle -> convert -> serve -> `make ab`.
Loops are cheap (about 1.5-2 h each). Budget: max 3 loops, then take the
escalation in phase 6. Never train locally again on this 8 GB-class dev box.

## P0 - Housekeeping (done)

- [x] Stop the stale LoRA server: `kill 39878` (superseded weights).
- [x] Keep `qwen35-08b-emotion` as the interim runtime brain; the swap in P6 is the point of this plan.
- [x] Keep `bench/model_ab/gemma-4-e2b-lora/report.json` as the round-1 record.

## P1 - Patch the training notebook (done)

File: `notebooks/train_gemma_colab.ipynb`.

1. New cell before training: tokenize the assembled rows with the real Gemma
   tokenizer, print p50/p95/max, set `MAX_SEQ = p99 + 64` (measured: ~908).
   Replace the hardcoded 1024.
2. `SFTConfig`: `max_seq_length=MAX_SEQ`, `completion_only_loss=True` explicitly,
   `packing=False` unchanged, `gradient_checkpointing=True` unchanged.
3. Pin hyperparameters as constants with a provenance comment:
   `LORA_RANK=16`, `LORA_ALPHA=32`, `LR=1e-4`, `EPOCHS=2`, `SEED=20261101`.
   These must equal the shipped `adapter_config.json` by construction.
4. New assert cell: decode one training batch and assert labels contain the
   full assistant target once and that system-prompt tokens are -100.
5. New checkpoint hook (eval_steps): sample 5 rows from `valid.jsonl`; if fewer
   than 3 completions start with the OPEN marker, print a loud warning. This is
   the pre-conversion gate; do not convert a failing checkpoint.
6. Freeze and print the exact chat template used to build training text; store
   its sha256 in the notebook output so serving can be compared later.

Validated locally against the real Gemma tokenizer: 0/1,313 template prefix
mismatches and max row 856 tokens, so prompt/completion pairs are sound.

## P2 - Dataset and contamination audit (done)

- [x] `python tools/make_gemma_dataset.py --out data/gemma` -> 1,381 train /
      28 valid (v5: tool + emotion + 71 ambiguity rows); 1 conflicting label
      resolved (`proc.list` preferred over `shell.run`).
- [x] `make audit-gate` -> PASS: 0/32 gate probes leaked into train/valid, the
      live prompt hash matches the manifest, 967 call / 442 clarify rows, all
      embedded calls valid.
- [x] Do not "fix" the no-call rows -- they are the clarify contrast set.

## P3 - Train round 2 (warm start, ~15-25 min on Colab T4)

- [ ] Open the **updated** notebook from the repo (not the stale Colab tab),
      then upload `data/gemma/train.jsonl`, `valid.jsonl` (v5: 1,381 / 28
      rows; the upload cell hard-fails on an older set).
- [ ] The warm-start cell auto-detects last night's adapter on Drive and
      trains 1 epoch at LR 3e-5 with the 70 kept ambiguity rows repeated 3x
      (1,521 rows, ~191 steps). If the Drive copy is missing it falls back
      to a fresh 2-epoch run.
- [ ] Pre-conversion gate: sanity 3/5 or better emitting the call marker at
      step 100 and again after training, mask assert green. Do not convert a
      failing checkpoint.

## P4 - Convert PEFT -> GGUF (20 min)

- [ ] `make convert-gemma-lora` (asserts rank 16 / alpha 32 before converting).
- [ ] Smoke test before serving: `llama-cli` on one training row rendered raw;
      the completion must start with the OPEN marker.
- [ ] Record in the report dir: adapter dir sha, `adapter_config.json`
      (rank/alpha must say 16/32), GGUF sha256, base GGUF sha256.

## P5 - Serve and gate (10 min)

- [ ] `make serve-llm --brain gemma-4-e2b-lora` (llama-server with `--lora`).
- [ ] `make replay-row ROW=84` -- raw `/completion` must start with the call
      marker, otherwise stop: the checkpoint never learned the target.
- [ ] `make ab NAME=gemma-4-e2b-lora MODEL=gemma-4-e2b-lora`
- [ ] Evaluate against the bar table above. All green -> P6. Any tool gate at
      0.00 -> run the 10-minute serving-vs-weights split below before retraining.
- [ ] `make ab-scorecard` for the record.

Serving-vs-weights split (only when tools are 0.00):

1. Replay one training row verbatim as a raw `/completion` prompt (no chat
   template). If the call appears, the weights are fine and llama.cpp's chat
   template is the bug -> serve with the model's own template (`--jinja` with
   the HF chat template), then re-run `make ab`.
2. If raw replay also fails, the checkpoint never learned the target -> P1 again.

## P6 - Ship or escalate

Ship (all gates green):

- [ ] `configs/brains.toml`: default brain -> `gemma-4-e2b-lora`; note the gate
      numbers in the entry.
- [ ] `make deploy-units BRAIN=gemma-4-e2b-lora` on the Linux target, then
      re-run `make ab` there (phase-7 rule: dev-box gates do not transfer).
- [ ] `make daemon-check` + one end-to-end `POST /chat` where a tool actually
      executes and the spoken reply reflects the real result.
- [ ] Update README phase-7 section with the swap and the final scorecard.

Escalate (after 2 consecutive failed loops, or tools still 0.00 after the
serving split):

- [ ] Loop 3: rank 32, 3 epochs, lr 5e-5, oversample call-bearing rows 2:1.
- [ ] Still failing: park the JSON contract for Gemma. Either gate a
      Gemma-native-wire variant (parse already supports it per `brains.toml`),
      or keep Qwen shipped and revisit on a 16 GB target with E4B.
- [ ] Never ship a brain that verbalizes actions it did not take.

## P7 - Make the pipeline repeatable (post-ship, 1 h)

- [ ] Codify the loop as `tools/train_tool_lora.py --base <model>`: canonical
      prompt assembly + masking + length audit + conversion + `make ab`.
      The dataset (`data/gemma/train.jsonl`) and the A/B report are the portable
      artefacts; adapters are not.
- [ ] Keep FunctionGemma 270M as an optional router candidate only -- not a
      dialogue model, not part of this gate.

## Out of scope (already built, do not rebuild)

Tool executor with tiers + audit (`pipeline/tools/executor.py`), memory v1
(Markdown + SQLite FTS5), companiond daemon with streaming and parse/exec loop,
systemd user units, voice pipeline. The frontier is the brain and the final
end-to-end gate, not new infrastructure.

## Artifacts produced per loop

`notebooks/train_gemma_colab.ipynb` (patched), adapter dir + config,
`models/llm/gemma-4-e2b-tool-emotion_lora.gguf`, hash/provenance note,
`bench/model_ab/gemma-4-e2b-lora/report.json`, one-paragraph decision note in
the report dir.
