#!/usr/bin/env python3
"""Start llama-server with the runtime brain and the plan's flags.

    llama-server -m models/qwen35-08b-emotion-q6_k.gguf --port 8080 \\
        --host 127.0.0.1 -c 4096 -fa on -t $((NPROC-2)) --mlock \\
        --temp 0.7 --top-p 0.9 -n 160 --reasoning off \\
        --alias qwen35-08b-emotion

The shipped GGUF is the text-only Qwen3.5-0.8B merged with the v3 adapter
(persona + emotion tags + tool calls) and quantised to Q6_K. It is built by:

    python tools/merge_brain.py
    python llama.cpp/convert_hf_to_gguf.py models/llm/agents3_text_merged_v3 \\
        --outfile models/qwen35-08b-emotion-f16.gguf --outtype f16
    llama.cpp/build/bin/llama-quantize models/qwen35-08b-emotion-f16.gguf \\
        models/qwen35-08b-emotion-q6_k.gguf Q6_K

Q6_K, not the plan's Q4_K_M: at 0.8B the 4-bit quantisation is audible in
the tags themselves (5/8 emotion tags matched the unquantised model, vs
7/8 for Q6_K; 601 MB still fits the 1.3 GB 2B-Q4 budget). The 2B scale-up
keeps the plan's Q4_K_M target.

llama-server has no server-side ``--stop`` in this build; the double-newline
stop (plan HF-10) is sent by the client, and the GGUF's own EOS
(``<|im_end|>``) still ends the turn. Thinking is off because the voice loop
consumes ``message.content`` directly.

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
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_GGUF = ROOT / "models/qwen35-08b-emotion-q6_k.gguf"
DEFAULT_ALIAS = "qwen35-08b-emotion"

# Named brains live in one registry (configs/brains.toml) so the server, the
# A/B harness and the deploy units cannot disagree about what a brain is.
BRAIN_CONFIG = ROOT / "configs" / "brains.toml"


def load_brain(name: str) -> dict:
    if not BRAIN_CONFIG.exists():
        raise SystemExit(f"brain registry missing: {BRAIN_CONFIG}")
    with BRAIN_CONFIG.open("rb") as fh:
        brains = tomllib.load(fh).get("brains", {})
    if name not in brains:
        raise SystemExit(
            f"unknown brain {name!r}; available: {', '.join(sorted(brains))}"
        )
    return brains[name]


def find_llama_server() -> str | None:
    exe = shutil.which("llama-server")
    if exe:
        return exe
    for candidate in (
        ROOT / "llama.cpp/build/bin/llama-server",
        ROOT / "llama.cpp/llama-server",
    ):
        if candidate.exists() and os.access(str(candidate), os.X_OK):
            return str(candidate)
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
        "--alias", args.alias,
    ]
    if args.reasoning != "auto":
        cmd += ["--reasoning", args.reasoning]
    if args.lora is not None:
        cmd += ["--lora", str(args.lora)]
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--brain", default=None,
                    help="named brain from configs/brains.toml; explicit flags still win")
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=0, help="0 = cores-2")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=160,
                    help="160 with the client-side double-newline stop (plan HF-10)")
    ap.add_argument("--alias", default=DEFAULT_ALIAS)
    ap.add_argument("--reasoning", choices=("on", "off", "auto"), default="off",
                    help="off keeps the reply in message.content (voice loop)")
    ap.add_argument("--mlock", action=argparse.BooleanOptionalAction, default=None,
                    help="pin weights; default on Linux (target), off on macOS")
    ap.add_argument("--lora", type=Path, default=None,
                    help="LoRA adapter GGUF (GGUF ADAPTER) to apply on top of --gguf")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.brain:
        spec = load_brain(args.brain)
        # A flag left at its default is treated as unset; an explicit value wins.
        if args.gguf == DEFAULT_GGUF and spec.get("gguf"):
            raw = Path(str(spec["gguf"]))
            args.gguf = raw if raw.is_absolute() else ROOT / raw
        if args.alias == DEFAULT_ALIAS and spec.get("alias"):
            args.alias = str(spec["alias"])
        if args.context == 4096 and spec.get("context"):
            args.context = int(spec["context"])
        if args.temperature == 0.7 and spec.get("temperature") is not None:
            args.temperature = float(spec["temperature"])
        if args.top_p == 0.9 and spec.get("top_p") is not None:
            args.top_p = float(spec["top_p"])
        if args.max_tokens == 160 and spec.get("max_tokens"):
            args.max_tokens = int(spec["max_tokens"])
        if args.lora is None and spec.get("lora"):
            args.lora = Path(str(spec["lora"]))
        print(f"[serve-llm] brain={args.brain} "
              f"reply_format={spec.get('reply_format', '?')} "
              f"({str(spec.get('note', ''))[:100]})")

    if args.mlock is None:
        args.mlock = sys.platform.startswith("linux")

    if args.lora is not None and not args.lora.exists():
        print(f"error: LoRA adapter missing: {args.lora}", file=sys.stderr)
        return 1
    if not args.gguf.exists():
        print(f"error: GGUF missing: {args.gguf}\n"
              f"  build it with tools/merge_brain.py + llama.cpp conversion, or "
              f"point --gguf at another brain (0.8B fallback, 2B scale-up).",
              file=sys.stderr)
        return 1
    binpath = find_llama_server()
    if binpath is None:
        print("error: llama-server binary not found. Build llama.cpp (pin v0.7.0):\n"
              "    git clone --depth 1 --branch v0.7.0 "
              "https://github.com/ggml-org/llama.cpp.git llama.cpp\n"
              "    cmake -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release "
              "-DLLAMA_CURL=OFF -DGGML_METAL=ON\n"
              "    cmake --build llama.cpp/build --config Release -j $(nproc)",
              file=sys.stderr)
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
