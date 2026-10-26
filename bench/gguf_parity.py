#!/usr/bin/env python3
"""Phase-6 gate: the shipped quantised GGUF still computes the same brain.

The plan's risk register asks for a logits-parity spot check before the
converted model ships (Table 11: "GGUF conversion of the merged 2B
diverges -> logits-parity spot check"). The reference is the F16 GGUF,
which was itself checked against the merged HF checkpoint (top-1 equal,
top-5/10 full overlap, cosine 0.99999, NMSE 1.7e-5); this tool checks the
quantised artefact against that reference on the canonical persona
prompt, where a quantisation regression shows up before it reaches TTS.

The prompt is plain text, never a chat template: llama-debug's `-p` path
does not parse special tokens, so `<|im_start|>` would be split into
pieces and the comparison would measure tokenisation, not weights.

    .venv/bin/python bench/gguf_parity.py
    make gguf-parity

Exit 1 if cosine < 0.995, top-5 overlap < 4/5, or NMSE > 0.02 - the
thresholds the Q6_K ship clears (0.9985 / 5/5 / 0.0031) and Q4_K_M does
not (0.9844 / 4/5 / 0.0321), which is why the 0.8B tier ships Q6_K.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LLAMA_DEBUG = ROOT / "llama.cpp/build/bin/llama-debug"
DEFAULT_PROMPT = ROOT / "data/persona/system_prompt.txt"
DEFAULT_F16 = ROOT / "models/qwen35-08b-emotion-f16.gguf"
DEFAULT_QUANT = ROOT / "models/qwen35-08b-emotion-q6_k.gguf"

# Ship thresholds. F16-vs-HF is stricter (top-1 exact); the quantised file
# only has to stay inside the band where the emotion tags and tool calls
# survive (7/8 tag agreement on the behavioural probe, vs 5/8 for Q4).
MIN_COS = 0.995
MIN_TOP5 = 4
MAX_NMSE = 0.02


def save_logits(binary: Path, gguf: Path, prompt: Path, out_dir: Path) -> tuple[Path, Path]:
    cmd = [
        str(binary),
        "-m", str(gguf),
        "-p", prompt.read_text(encoding="utf-8"),
        "--save-logits",
        "--logits-output-dir", str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"llama-debug failed for {gguf.name}:\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}"
        )
    stem = gguf.stem
    logits = out_dir / f"llamacpp-{stem}.bin"
    tokens = out_dir / f"llamacpp-{stem}-tokens.bin"
    if not logits.exists() or not tokens.exists():
        raise RuntimeError(
            f"llama-debug wrote no logits for {gguf.name} in {out_dir}: "
            f"{sorted(p.name for p in out_dir.iterdir())}"
        )
    return logits, tokens


def compare(ref: np.ndarray, got: np.ndarray) -> dict:
    diff = ref - got
    cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got)))
    nmse = float(np.sum(diff * diff) / np.sum(ref * ref))
    top1 = int(np.argmax(ref)) == int(np.argmax(got))
    top5 = len(set(np.argsort(ref)[-5:]) & set(np.argsort(got)[-5:]))
    return {
        "cosine": cos,
        "nmse": nmse,
        "max_abs": float(np.abs(diff).max()),
        "top1_match": top1,
        "top5_overlap": int(top5),
        "ref_top1": int(np.argmax(ref)),
        "got_top1": int(np.argmax(got)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--f16", type=Path, default=DEFAULT_F16)
    ap.add_argument("--quant", type=Path, default=DEFAULT_QUANT)
    ap.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    ap.add_argument("--llama-debug", type=Path, default=DEFAULT_LLAMA_DEBUG)
    ap.add_argument("--min-cos", type=float, default=MIN_COS)
    ap.add_argument("--min-top5", type=int, default=MIN_TOP5)
    ap.add_argument("--max-nmse", type=float, default=MAX_NMSE)
    ap.add_argument("--out", type=Path, help="write the JSON report here")
    args = ap.parse_args()

    for path in (args.f16, args.quant, args.prompt, args.llama_debug):
        if not path.exists():
            raise SystemExit(f"missing: {path}")

    with tempfile.TemporaryDirectory(prefix="gguf-parity-") as tmp:
        tmp_dir = Path(tmp)
        ref_path, ref_toks = save_logits(args.llama_debug, args.f16, args.prompt, tmp_dir)
        got_path, got_toks = save_logits(args.llama_debug, args.quant, args.prompt, tmp_dir)
        ref = np.fromfile(ref_path, dtype=np.float32)
        got = np.fromfile(got_path, dtype=np.float32)
        ref_ids = np.fromfile(ref_toks, dtype=np.int32)
        got_ids = np.fromfile(got_toks, dtype=np.int32)

    if ref.shape != got.shape:
        raise SystemExit(f"logit shape mismatch: {ref.shape} vs {got.shape}")
    if not np.array_equal(ref_ids, got_ids):
        raise SystemExit("the two GGUFs tokenised the probe differently")

    metrics = compare(ref, got)
    checks = {
        "cosine": metrics["cosine"] >= args.min_cos,
        "top5": metrics["top5_overlap"] >= args.min_top5,
        "nmse": metrics["nmse"] <= args.max_nmse,
    }
    passed = all(checks.values())

    print(f"[gguf-parity] {args.quant.name} vs {args.f16.name}")
    print(f"  prompt tokens      {len(got_ids)}")
    print(f"  cosine             {metrics['cosine']:.6f}  (>= {args.min_cos})")
    print(f"  NMSE               {metrics['nmse']:.4e}  (<= {args.max_nmse})")
    print(f"  max |logit| diff   {metrics['max_abs']:.3f}")
    print(f"  top-1              {'match' if metrics['top1_match'] else 'differs'} "
          f"({metrics['ref_top1']} vs {metrics['got_top1']})")
    print(f"  top-5 overlap      {metrics['top5_overlap']}/5  (>= {args.min_top5})")
    print(f"  {'PASS' if passed else 'FAIL'}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "f16": str(args.f16),
            "quant": str(args.quant),
            "prompt": str(args.prompt),
            "thresholds": {
                "min_cos": args.min_cos,
                "min_top5": args.min_top5,
                "max_nmse": args.max_nmse,
            },
            "metrics": metrics,
            "passed": passed,
        }, indent=2), encoding="utf-8")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
