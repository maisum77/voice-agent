PY      := .venv/bin/python
PORT    ?= 8081
TEACHER := models/teacher/Qwen3.5-9B-4bit
MLXBASE := models/llm/qwen35_08b_mlx_bf16
AGENTROUTER_BASE_URL ?= https://agentrouter.org/v1
AGENTROUTER_MODEL ?= qwen-plus

.DEFAULT_GOAL := help
.PHONY: help fetch data clean persona teacher annotate annotate-agentrouter gate flatten train eval all smoke test clean-models stt-wer loopback aec-setup tts-fetch voice-codes audition serve-llm serve-mlx e2e agent merge-brain gguf-parity llm-latency serious-gate truncation-gate fetch-brains serve-gemma-e2b serve-gemma-e2b-q8 serve-router ab ab-scorecard test-runtime exec daemon daemon-check memory-find memory-add memory-reindex memory-stats deploy-units train-gemma-lora serve-gemma-lora voice-budget voice-barge voice-length voice-eval

help: ## show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

test: ## run the tag vocabulary round-trip tests
	$(PY) tools/test_tags.py

self-audio-gate: ## P0 gate: replies never cut after one word (underrun echo gate)
	$(PY) tools/test_self_audio_guard.py

echo-gate: ## live loop gate: the bot must not interrupt itself (pipecat self-echo)
	$(PY) tools/test_echo_gate.py

backchannel-gate: ## cues gate: active listening offends nothing (policy + mask + filler)
	$(PY) tools/test_backchannel.py

TARGETS ?= moonshine_base,stt_distil

fetch: ## fetch model weights: make fetch TARGETS=moonshine_base,stt_distil,teacher
	$(PY) tools/fetch_models.py --targets "$(TARGETS)"

stt-wer: ## STT gate: WER <=8% and finalise p95 <=0.4s on the 50-utterance set
	$(PY) bench/stt_wer.py --engine say

loopback: ## phase-1 gate: the agent must not transcribe its own playback
	$(PY) bench/loopback_aec.py --bank models/voice/bank

aec-setup: ## install the PipeWire echo-cancel config on the Linux target
	bash tools/setup_pipewire_aec.sh

tts-fetch: ## fetch the NeuTTS Air weights (gated: HF_TOKEN) into models/
	$(PY) tools/fetch_models.py --targets tts_neutts_air,tts_neucodec_decoder,tts_neucodec_bin,w2v_bert

voice-codes: ## pre-encode the voice bank's ref codes (run once per bank)
	$(PY) tools/encode_voice_bank.py --stamp

audition: ## phase-4 gate: render replies, round-trip WER / truncation / first chunk
	$(PY) bench/audition.py --engine neutts --skip-reply

serve-llm: ## phase-6 brain: llama-server with the shipped Q6_K GGUF (primary)
	$(PY) tools/serve_llm.py

serve-mlx: ## dev fallback: serve the merged checkpoint with mlx_lm on :8080
	$(PY) -m mlx_lm server --model models/llm/agents3_merged --port 8080 \
	  --host 127.0.0.1 --prompt-cache-size 0 \
	  --chat-template-args '{"enable_thinking":false}'

merge-brain: ## merge the v3 adapter into the text-only base (GGUF input)
	$(PY) tools/merge_brain.py

gguf-parity: ## phase-6 gate: shipped quant logits vs the F16 conversion
	$(PY) bench/gguf_parity.py

llm-latency: ## phase-6 gate: six-turn prefill -> first token p95 <= 0.6 s
	$(PY) bench/llm_latency.py --runs 20 --out bench/llm_latency/report.json

serious-gate: ## phase-6 gate: every serious probe stays serious through the guard
	$(PY) bench/serious_gate.py --out bench/serious_gate/report.json

truncation-gate: ## phase-6 gate: 200 generations, no partial tag reaches the segmenter
	$(PY) bench/truncation_gate.py --out bench/truncation_gate/report.json

e2e: ## phase-5 gate: e2e p95 <= 2.5 s (pass BARGE=1 to test barge-in)
	$(PY) bench/e2e_latency.py --turns 6 $(if $(BARGE),--barge --barge-turn 3,)

agent: ## live loop: real mic + speaker over the phase-5 pipeline (needs the brain up)
	$(PY) tools/agent_loop.py

fetch-brains: TARGETS = gemma4_e2b_q4,gemma4_e2b_q8,router_functiongemma
fetch-brains: ## fetch the Gemma 4 GGUFs: make fetch-brains TARGETS=gemma4_e2b_q4,router_functiongemma
	$(PY) tools/fetch_models.py --targets $(TARGETS)

serve-gemma-e2b: ## serve the Gemma 4 E2B Q4 brain (8 GB-floor candidate)
	$(PY) tools/serve_llm.py --brain gemma-4-e2b

serve-gemma-e2b-q8: ## serve the Gemma 4 E2B Q8 quality reference
	$(PY) tools/serve_llm.py --brain gemma-4-e2b-q8

serve-router: ## serve FunctionGemma 270M (router experiments, not a chat brain)
	$(PY) tools/serve_llm.py --brain functiongemma-270m

train-gemma-lora: ## train the Gemma 4 tool + emotion LoRA locally (MLX QLoRA)
	$(PY) -m mlx_lm lora -c configs/gemma_lora.yaml

serve-gemma-lora: ## serve the Gemma 4 MLX LoRA for A/B on :8080
	$(PY) -m mlx_lm server --model models/llm/gemma-4-E2B-it-MLX-4bit \
	  --adapter-path models/llm/gemma-4-e2b-tool-emotion-lora \
	  --port 8080 --host 127.0.0.1

convert-gemma-lora: ## PEFT adapter -> GGUF LoRA (ADAPTER=dir OUT=file)
	@$(PY) -c "import json;d=json.load(open('$(if $(ADAPTER),$(ADAPTER),models/llm/gemma-4-e2b-tool-emotion-lora-peft)/adapter_config.json'));print('adapter r/alpha:',d.get('r'),d.get('lora_alpha'));assert d.get('r')==16 and d.get('lora_alpha')==32,'adapter hyperparameters drifted from rank 16 / alpha 32'"
	$(PY) llama.cpp/convert_lora_to_gguf.py "$(if $(ADAPTER),$(ADAPTER),models/llm/gemma-4-e2b-tool-emotion-lora-peft)" --base-model-id google/gemma-4-E2B-it --outfile "$(if $(OUT),$(OUT),models/llm/gemma-4-e2b-tool-emotion_lora.gguf)" --outtype f16
	@echo "next: make serve-llm --brain gemma-4-e2b-lora && make replay-row ROW=84"

ab: ## model A/B: score the running brain (NAME=..., MODEL=... defaults to NAME)
	$(PY) bench/model_ab.py --name "$(if $(NAME),$(NAME),qwen35-08b-emotion)" \
	  --model "$(if $(MODEL),$(MODEL),$(if $(NAME),$(NAME),qwen35-08b-emotion))"

ab-scorecard: ## compare every stored model A/B report
	$(PY) bench/model_ab.py --scorecard

audit-gate: ## dataset audit before training: gate leakage, prompt hash, call coverage
	$(PY) tools/audit_gate_overlap.py

replay-row: ## weights-vs-template split: replay a training row (ROW=0)
	$(PY) tools/replay_training_row.py --row "$(if $(ROW),$(ROW),0)"

test-runtime: ## executor + policy + memory + parser round-trip tests
	$(PY) tools/test_runtime.py

exec: ## one policy-checked tool call: make exec TOOL=sys.info ARGS='{"what":"cpu"}'
	$(PY) tools/exec_cli.py --tool "$(TOOL)" --args '$(ARGS)' $(if $(CONFIRM),--confirm,)

daemon: ## run the OS agent daemon (tools + memory + text turns)
	$(PY) tools/companiond.py

daemon-check: ## daemon readiness: brain, memory, audit, tools
	$(PY) tools/companiond.py --check

memory-find: ## search persistent memory: make memory-find Q="backup"
	$(PY) tools/memory_cli.py find "$(Q)"

memory-add: ## save a fact: make memory-add K=name V="Maisum"
	$(PY) tools/memory_cli.py add "$(K)" "$(V)"

memory-reindex: ## rebuild the memory index from Markdown (source of truth)
	$(PY) tools/memory_cli.py reindex

memory-stats: ## memory files, indexed rows, FTS availability
	$(PY) tools/memory_cli.py stats

deploy-units: ## install brain + daemon as systemd user units (Linux target)
	bash deploy/install_user_units.sh "$(if $(BRAIN),$(BRAIN),qwen35-08b-emotion)"

data: ## unify the three dataset sources and split them
	$(PY) tools/load_dataset.py
	$(PY) tools/normalize_spoken.py --mode input \
	  --in data/base/train.jsonl --out data/base/train.clean.jsonl
	$(PY) tools/normalize_spoken.py --mode input \
	  --in data/base/valid.jsonl --out data/base/valid.clean.jsonl
	$(PY) tools/normalize_spoken.py --mode input \
	  --in data/base/test.jsonl --out data/base/test.clean.jsonl

teacher: ## serve the teacher model (leave running in another terminal)
	$(PY) -m mlx_lm server --model $(TEACHER) --port $(PORT) \
	  --chat-template-args '{"enable_thinking":false}' --temp 0.7 \
	  --prompt-cache-size 0

sample: ## annotate 20 examples so they can be reviewed before spending the rest
	$(PY) tools/annotate_emotion.py \
	  --backend openai --model $(TEACHER) \
	  --in data/base/train.clean.jsonl \
	  --out data/annotated/sample.jsonl \
	  --report data/annotated/sample_report.json \
	  --limit 20 --affects frustrated,delighted
	$(PY) tools/show_samples.py --in data/annotated/sample.jsonl --n 20

review: ## show the annotated samples for review
	$(PY) tools/show_samples.py --in data/annotated/annotated.jsonl --n 30

annotate: ## run the teacher over the dataset
	$(PY) tools/annotate_emotion.py \
	  --backend openai --model $(TEACHER) \
	  --in data/base/train.clean.jsonl \
	  --affects frustrated,delighted

annotate-agentrouter: ## run annotation through an AgentRouter OpenAI-compatible model
	@test -n "$$AGENTROUTER_API_KEY" || (echo "Set AGENTROUTER_API_KEY first" >&2; exit 1)
	$(PY) tools/annotate_emotion.py \
	  --backend openai \
	  --base-url "$(AGENTROUTER_BASE_URL)" \
	  --model "$(AGENTROUTER_MODEL)" \
	  --api-key "$$AGENTROUTER_API_KEY" \
	  --in data/base/train.clean.jsonl \
	  --affects frustrated,delighted

gate: ## G1-G4: is the data going to teach emotion, or a lookup table?
	$(PY) tools/check_tag_leakage.py --strict

flatten: ## annotated -> train/valid/test with a replay mixture
	$(PY) tools/flatten_dataset.py

train: ## continue training the LoRA on the emotion data
	$(PY) tools/train_emotion_lora.py \
	  --data data/annotated/train.jsonl \
	  --valid-data data/annotated/valid.jsonl \
	  --out models/llm/agents3_emotion_adapter

eval: ## teacher agreement + regression against the baseline
	$(PY) tools/eval_emotion.py --adapters \
	  baseline=models/llm/agents3_lora,emotion=models/llm/agents3_emotion_adapter/adapter

extract: ## multimodal merged checkpoint -> text-only
	$(PY) tools/extract_text_model.py

mlx-adapter: ## PEFT adapter -> MLX adapter format
	$(PY) tools/convert_peft_to_mlx_adapter.py

train-mlx: ## continue training under MLX (native DeltaNet kernels, much faster)
	$(PY) tools/train_emotion_lora_mlx.py --data data/annotated/train.jsonl \
	  --out models/llm/agents3_emotion_adapter_mlx

voice-bank: ## design the voice and render the emotion reference clips
	$(PY) tools/design_voice.py --model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign

voice-budget: ## hermetic voice prompt+bundle+memory budget check (tools <= 900 tokens, memory <= 600)
	$(PY) bench/voice_budget.py

voice-barge: ## barge-in gate: scripted cuts, backchannels, coughs, explicit stop
	$(PY) bench/barge_suite.py

voice-length: ## reply-length gate: 20 prompts x 4 levels, answer-first shape
	$(PY) bench/voice_length.py

voice-eval: ## command eval: tool name, args, step count and spoken form
	$(PY) bench/voice_eval.py

smoke: ## end-to-end plumbing check with the local (weak) teacher
	$(PY) tools/load_dataset.py
	$(PY) tools/annotate_emotion.py --backend local \
	  --model models/llm/agents3_text_base \
	  --in data/base/train.jsonl --limit 4 --workers 1

all: data annotate gate flatten train eval ## the whole thing

clean-models: ## remove every downloaded model
	rm -rf models/teacher models/llm/qwen35_08b_mlx_bf16 \
	       models/llm/agents3_text_base models/llm/agents3_text_base_mlx
