#!/usr/bin/env python3
"""Start llama-server with the plan's runtime flags (appendix B.2).

    llama-server -m models/<gguf> --port 8080 --host 127.0.0.1 \\
        -c 4096 -fa on -t $((NPROC-2)) --mlock \\
        --temp 0.7 --top-p 0.9 -n 160 --stop '\n\n'

The GGUF carries the merged emotion LoRA v2 (Qwen3.5-2B Q4_K_M by
default). Build it per plan chapter 6 / B.1:

    python tools/extract_text_model.py --src Qwen/Qwen3.5-2B --out models/qwen35-2b-text
    python tools/train_emotion_lora.py --student 2b --data data/v4/train.jsonl
    # merge_and_unload, then:
    llama.cpp/convert_hf_to_gguf.py models/qwen35-2b-text-merged \\
        --outfile models/qwen35-2b-emotion-q4_k_m.gguf --outtype q4_k_m

Usage:
    python tools/serve_llm.py                       # run llama-server
    python tools/serve_llm.py --dry-run             # print the command
    python tools/serve_llm.py --gguf models/... --port 8081 --threads 4
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_GGUF = ROOT / "models/qwen35-2b-emotion-q4_k_m.gguf"


def find_llama_server() -> str | None:
    exe = shutil.which("llama-server")
    if exe:
        return exe
    local = ROOT / "llama.cpp" / "llama-server"
    if local.exists() and os.access(str(local), os.X_OK):
        return str(local)
    return None


def build_command(args: argparse.Namespace, binpath: str) -> list[str]:
    threads = args.threads if args.threads > 0 else max(1, (os.cpu_count() or 4) - 2)
    cmd = [
        binpath,
        "-m", str(args.gguf),
        "--port", str(args.port),
        "--host", args.host,
        "-c", str(args.context),
        "-fa", "on",
        "-t", str(threads),
    ]
    if args.mlock:
        cmd += ["--mlock"]
    cmd += [
        "--temp", str(args.temperature),
        "--top-p", str(args.top_p),
        "-n", str(args.max_tokens),
        "--stop", "\n\n",
    ]
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=0, help="0 = cores-2")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=160,
                    help="160 with the double-newline stop (plan HF-10)")
    ap.add_argument("--no-mlock", dest="mlock", action="store_true",
                    help="disable --mlock (e.g. low-RAM trial boots)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.gguf.exists():
        print(f"error: GGUF missing: {args.gguf}\n"
              f"  build it per plan B.1 (extract, train, merge, convert) or point "
              f"--gguf at another brain (0.8B fallback, 4B upgrade).", file=sys.stderr)
        return 1
    binpath = find_llama_server()
    if binpath is None:
        print("error: llama-server binary not found. Build llama.cpp and put "
              "the binary on PATH or at llama.cpp/llama-server.", file=sys.stderr)
        return 1

    cmd = build_command(args, binpath)
    print("[serve-llm]", " ".join(cmd))
    if args.dry_run:
        return 0
    try:
        proc = subprocess.run(cmd)
        return proc.returncode
    except KeyboardInterrupt:
        print("\n[serve-llm] stopped")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
