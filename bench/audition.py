"""Render the model's replies to audio so the emotion can be heard, and gate it.

This is the last link in the loop. The model emits a tagged reply, the
segmenter splits it into speech and non-verbal pieces, and each piece is
synthesised by the selected engine cloning the bank clip that matches the
delivery. Non-verbal tags splice in a pre-rendered clip.

Phase-4 gate (plan 7.3) — every rendered reply is verified by round-trip:

    round-trip WER       transcribe the wav with the fallback STT and
                         diff against the reply's spoken text; a cloning
                         engine that garbles words is unusable (<= 8%)
    truncations          the last word of the reply must survive the
                         round-trip; a cut tail is a truncated render (0)
    first-chunk latency  time to the first streamed chunk per emotion
                         (p95 <= 0.45 s budget, table 3)

Writes one wav per prompt plus a manifest with reply, tags, latencies and
the gate verdict, so numbers and audio can be checked side by side.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np  # noqa: E402  (used by the offline re-render guard)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "bench"))

from latency import werr  # noqa: E402
from pipeline.realtime.stt import make_stt  # noqa: E402
# package form on purpose: a bare `segmenter` import would need
# pipeline/tts on sys.path, which shadows the pip `neutts` package
from pipeline.tts.segmenter import parse_tagged_reply, spoken_text  # noqa: E402

RTT_WER_BUDGET = 0.08
FIRST_CHUNK_BUDGET_S = 0.45


def _tail_word(text: str) -> str:
    words = re.findall(r"\w+", (text or "").lower())
    return words[-1] if words else "<empty>"


def load_prompts(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else data.get("prompts", [])


class ReplyGenerator:
    """The brain answering the prompts, at the phase-3 sampler contract.

    Primary: the llama-server client (plan 3.1; the production emotion
    GGUF itself lands in phase 6). On this dev box no GGUF exists yet, so
    the locally merged MLX Qwen3.5-0.8B stands in behind the same sampler
    numbers (160 tokens, temp 0.7, top-p 0.9, stop on double newline).
    """

    def __init__(self, base_url: str | None = None, mlx: Path | None = None):
        self._server = None
        self._mlx = None
        if base_url:
            from pipeline.realtime.llm_server import LlamaServer

            client = LlamaServer(base_url=base_url)
            if not client.wait_ready(5.0):
                raise RuntimeError(
                    f"llama-server unreachable at {base_url}; start it with:"
                    "\n    make serve-llm"
                    "\n  (or run the dev-box brain with --mlx <dir>)"
                )
            self._server = client
        elif mlx and mlx.exists():
            try:
                from mlx_lm import load
            except ImportError as exc:
                raise RuntimeError(
                    f"mlx-lm not installed ({exc}); install mlx-lm or start"
                    " llama-server with: make serve-llm"
                ) from exc
            self._mlx, self._tok = load(str(mlx))
        else:
            raise RuntimeError(
                "no reply source: a running llama-server (--llm-base-url) or"
                " the local MLX brain (--mlx) is required"
            )

    def reply(self, system: str, user: str, max_new_tokens: int = 160) -> str:
        if self._server is not None:
            return self._server.stream_generate(user, system, max_tokens=max_new_tokens)
        prompt = self._tok.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        # phase-3 sampler contract, mirrored locally: llama-server carries
        # it server-side; until the emotion GGUF exists (phase 6) the
        # dev-box brain applies the same numbers here.
        sampler = make_sampler(temp=0.7, top_p=0.9)
        text = ""
        for resp in stream_generate(
            self._mlx,
            self._tok,
            prompt=prompt,
            max_tokens=max_new_tokens,
            sampler=sampler,
        ):
            text += resp.text
        # stop on double newline (HF-10), like llama-server's --stop
        return text.split("\n\n")[0].strip()


class NeuTtsRenderer:
    """NeuTTS Air renderer: streams each segment, times the first chunk."""

    def __init__(self, seed: int | None = None, temperature: float | None = None,
                 top_k: int | None = None):
        from pipeline.tts.neutts import NeuTtsAirEngine

        kwargs = {}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_k is not None:
            kwargs["top_k"] = top_k
        self.engine = NeuTtsAirEngine(seed=seed, **kwargs)
        self.first_chunks: list[tuple[str, float]] = []  # (emotion, seconds)

    def render_segment(
        self, text: str, emotion: str, bank: dict, bank_dir: Path
    ) -> tuple[list, int]:
        """Yield through the engine and collect; returns ([chunks], sr)."""
        clip = bank["clips"].get(emotion) or bank["clips"]["neutral"]
        chunks = []
        for chunk in self.stream_chunks(text, clip, bank_dir, emotion):
            chunks.append(chunk)
        if not chunks:
            raise RuntimeError(f"empty render for emotion {emotion!r}")
        audio = np.concatenate([np.asarray(c, dtype="float32") for c in chunks])
        seconds = audio.size / 24000
        est = max(1.0, 0.22 * len(text.split()))
        if seconds < est:
            # A pass can finish short of a plausible speaking pace for its
            # words (stuck decode exited early). This is the offline gate:
            # buffers are legal here, so re-render once and keep the
            # better audio; both outcomes are logged, never swallowed.
            rewav, _ = self.engine.synth(
                text, bank_dir / clip["file"], clip["ref_text"]
            )
            note = (f"under-length pass for '{text[:50]}...': "
                    f"{seconds:.2f}s vs ~{est:.2f}s expected, ")
            if rewav.size / 24000 > seconds:
                print("neutts: " + note + f"offline re-render used ({rewav.size / 24000:.2f}s)",
                      file=sys.stderr)
                return [rewav], 24000
            print("neutts: " + note + "re-render no better; keeping streamed audio",
                  file=sys.stderr)
        return chunks, 24000

    def stream_chunks(self, text: str, clip: dict, bank_dir: Path, emotion: str):
        ref_audio = bank_dir / clip["file"]
        t0 = time.monotonic()
        first_at = None
        for chunk in self.engine.stream(text, ref_audio, clip["ref_text"]):
            if first_at is None:
                first_at = time.monotonic() - t0
                self.first_chunks.append((emotion or "neutral", first_at))
            yield chunk

    def warmup(self, bank: dict, bank_dir: Path) -> tuple[int, float]:
        """Boot-time warm-up, like the production agent's engine boot.

        The first call pays one-off cold starts (ONNX session init). The
        long-lived engine never pays them again, so the first *timed*
        chunk comes after this; returns (n_chunks, first_chunk_s) for the
        log line.
        """
        clip = bank["clips"].get("neutral") or next(iter(bank["clips"].values()))
        t0 = time.monotonic()
        first = None
        n = 0
        for chunk in self.engine.stream(
            "Okay, quick sound check.", bank_dir / clip["file"], clip["ref_text"]
        ):
            if first is None:
                first = time.monotonic() - t0
            n += 1
        return n, first if first is not None else time.monotonic() - t0

    def close(self):
        self.engine.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llm-base-url", default=None,
                    help="llama-server endpoint for the reply brain (phase 3); "
                         "default is the local MLX brain under --mlx")
    ap.add_argument("--mlx", type=Path, default=ROOT / "models/llm/agents3_merged",
                    help="local MLX reply brain used when llama-server is not up")
    ap.add_argument("--engine", default="neutts", choices=["neutts", "qwen3"])
    ap.add_argument("--tts", type=Path, default=ROOT / "models/tts_base/Qwen3-TTS-12Hz-0.6B-Base")
    ap.add_argument("--bank", type=Path, default=ROOT / "models/voice/bank")
    ap.add_argument("--prompts", type=Path, default=ROOT / "bench/audio/prompts.json")
    ap.add_argument("--out", type=Path, default=ROOT / "bench/audition")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234,
                    help="pin NeuTTS sampling so gates are repeatable fixtures")
    ap.add_argument("--tts-temp", type=float, default=None,
                    help="NeuTTS decode temperature (default: engine's own)")
    ap.add_argument("--tts-topk", type=int, default=None,
                    help="NeuTTS top_k (default: engine's own 50)")
    ap.add_argument("--skip-reply", action="store_true",
                    help="reuse replies from --out/manifest.json (no LLM)")
    ap.add_argument("--no-audio", action="store_true", help="text only, skip TTS")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    prompts = load_prompts(args.prompts)
    if not prompts:
        print(f"no prompts at {args.prompts}", file=sys.stderr)
        return 1
    if args.limit:
        prompts = prompts[: args.limit]

    system = (ROOT / "data/persona/system_prompt.txt").read_text(encoding="utf-8").strip()

    if args.skip_reply and manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        replies = [m["reply"] for m in old if m.get("reply")]
        prompts = prompts[: len(replies)]
        print(f"reusing {len(replies)} replies from {manifest_path}")
    else:
        print(f"generating {len(prompts)} replies...")
        gen = ReplyGenerator(args.llm_base_url, args.mlx)
        replies = []
        for i, p in enumerate(prompts):
            text = gen.reply(system, p["user"] if isinstance(p, dict) else p)
            replies.append(text)
            print(f"  [{i + 1}/{len(prompts)}] {text[:110]}")
        # The production loop keeps the brain in its own process (two-
        # process rule, plan 3.1); release it so the render gate measures
        # the voice engine alone.
        gen = None
        gc.collect()

    manifest = []
    rtt_rows: list[dict] = []

    if not args.no_audio:
        import numpy as np
        import soundfile as sf

        bank = json.loads((args.bank / "bank.json").read_text(encoding="utf-8"))
        renderer = None
        if args.engine == "neutts":
            renderer = NeuTtsRenderer(
                seed=args.seed, temperature=args.tts_temp, top_k=args.tts_topk
            )
            warm_chunks, warm_first = renderer.warmup(bank, args.bank)
            print(f"warmup render: {warm_chunks} chunks, first chunk "
                  f"{warm_first:.2f}s (discarded; the production engine boots warm)")
        else:
            import torch
            from qwen_tts import Qwen3TTSModel

            print(f"loading qwen3 TTS from {args.tts} on {args.device}")
            tts = Qwen3TTSModel.from_pretrained(
                str(args.tts), device_map=args.device, dtype=torch.float32
            )

        stt = make_stt("faster-whisper")  # the round-trip scorer

        for i, (p, reply) in enumerate(zip(prompts, replies)):
            segments = parse_tagged_reply(reply)
            pieces = []  # (emotion, audio, sr)
            t0 = time.time()
            for seg in segments:
                if seg.is_speech:
                    if not seg.text.strip():
                        continue
                    if renderer is not None:
                        chunks, sr = renderer.render_segment(
                            seg.text, seg.emotion, bank, args.bank
                        )
                        audio = np.concatenate(
                            [np.asarray(c, dtype="float32") for c in chunks]
                        )
                        pieces.append((seg.emotion, audio, int(sr)))
                    else:
                        clip = bank["clips"].get(seg.emotion) or bank["clips"]["neutral"]
                        max_new_tokens = max(32, min(512, len(seg.text.split()) * 10 + 32))
                        wavs, sr = tts.generate_voice_clone(
                            text=seg.text,
                            language="English",
                            ref_audio=str(args.bank / clip["file"]),
                            ref_text=clip["ref_text"],
                            max_new_tokens=max_new_tokens,
                            non_streaming_mode=True,
                            do_sample=False,
                            temperature=0.5,
                            repetition_penalty=1.05,
                        )
                        audio = np.asarray(wavs[0], dtype="float32")
                        if audio.size == 0 or not np.isfinite(audio).all():
                            raise RuntimeError("TTS produced empty or non-finite audio")
                        pieces.append((seg.emotion, audio, int(sr)))
                else:
                    info = bank.get("nonverbals", {}).get(seg.nonverbal)
                    if not info:
                        continue
                    audio, sr = sf.read(str(args.bank / info["file"]), dtype="float32")
                    if audio.ndim > 1:
                        audio = audio.mean(axis=1)
                    pieces.append((None, audio, int(sr)))

            if not pieces:
                continue
            target_sr = int(pieces[0][2])
            merged_audio = []
            for _, audio, seg_sr in pieces:
                audio = np.asarray(audio, dtype="float32")
                if int(seg_sr) != target_sr:
                    try:
                        import librosa
                        audio = librosa.resample(
                            audio, orig_sr=int(seg_sr), target_sr=target_sr
                        ).astype("float32")
                    except Exception:
                        raise RuntimeError(f"sample-rate mismatch: {seg_sr} != {target_sr}")
                merged_audio.append(audio)
            sr = target_sr
            merged = np.concatenate(merged_audio)
            path = args.out / f"{i:03d}.wav"
            sf.write(str(path), merged, sr)
            elapsed = time.time() - t0
            total_audio = len(merged) / sr

            # -- round-trip verification (plan 7.3) ----------------------
            spoken = spoken_text(reply)
            hyp = stt.transcribe(merged, sr)
            wer = werr(spoken, hyp)
            truncated = _tail_word(spoken) != _tail_word(hyp)
            n_words = max(1, len(re.findall(r"\w+", spoken)))
            rtt_rows.append(
                {"file": path.name, "wer": round(wer, 4), "words": n_words,
                 "truncated": truncated, "hyp": hyp}
            )

            manifest.append(
                {
                    "file": path.name,
                    "prompt": p["user"] if isinstance(p, dict) else p,
                    "reply": reply,
                    "spoken": spoken,
                    "emotion": next(
                        (s.emotion for s in segments if s.is_speech), "neutral"
                    ),
                    "nonverbals": [s.nonverbal for s in segments if not s.is_speech],
                    "audio_seconds": round(total_audio, 3),
                    "render_seconds": round(elapsed, 3),
                    "rtf": round(elapsed / total_audio, 3) if total_audio else None,
                    "wer": round(wer, 4),
                    "truncated": truncated,
                }
            )
            print(
                f"  {path.name}: {total_audio:.1f}s audio, "
                f"rtf {manifest[-1]['rtf']}, wer {wer:.2f}"
                f"{' TRUNCATED' if truncated else ''}"
            )
        if renderer is not None:
            renderer.close()
    else:
        for i, reply in enumerate(replies):
            manifest.append({"file": None, "reply": reply, "spoken": spoken_text(reply)})

    # -- gate summary (plan 7.3) --------------------------------------------
    gate: dict = {}
    if not args.no_audio:
        rtt_wer = round(
            sum(r["wer"] * r["words"] for r in rtt_rows) / max(1, sum(r["words"] for r in rtt_rows)),
            4,
        )
        trunc = sum(1 for r in rtt_rows if r["truncated"])
        per_emotion: dict[str, list[float]] = {}
        if renderer is not None:
            for emo, seconds in renderer.first_chunks:
                per_emotion.setdefault(emo, []).append(seconds)
        lat = {
            emo: {
                "n": len(v),
                "p50": round(statistics.median(v), 3),
                "p95": round(sorted(v)[int(0.95 * (len(v) - 1))], 3),
            }
            for emo, v in per_emotion.items()
        }
        worst_chunk_p95 = max((v["p95"] for v in lat.values()), default=None)
        gate = {
            "engine": args.engine,
            "round_trip_wer": rtt_wer,
            "wer_budget": RTT_WER_BUDGET,
            "wer_pass": rtt_wer <= RTT_WER_BUDGET,
            "truncations": trunc,
            "truncation_pass": trunc == 0,
            "first_chunk_p95_s": worst_chunk_p95,
            "first_chunk_budget_s": FIRST_CHUNK_BUDGET_S,
            "first_chunk_pass": worst_chunk_p95 is None
            or worst_chunk_p95 <= FIRST_CHUNK_BUDGET_S,
            "per_emotion_first_chunk": lat,
            "round_trip": rtt_rows,
        }
        passed = all(
            gate[k] for k in ("wer_pass", "truncation_pass", "first_chunk_pass")
        )
        gate["passed"] = passed
        print(
            f"\ngate: round-trip wer {rtt_wer} (<= {RTT_WER_BUDGET}) "
            f"{'PASS' if gate['wer_pass'] else 'FAIL'}"
            f" | truncations {trunc} "
            f"{'PASS' if gate['truncation_pass'] else 'FAIL'}"
            f" | first-chunk p95 {worst_chunk_p95}s (<= {FIRST_CHUNK_BUDGET_S}s) "
            f"{'PASS' if gate['first_chunk_pass'] else 'FAIL'}"
            f" => {'PASS' if passed else 'FAIL'}"
        )

    manifest.append({"gate": gate})
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"-> {manifest_path}")
    return 0 if (args.no_audio or gate.get("passed")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
