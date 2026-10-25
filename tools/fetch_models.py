"""Fetch model files from HuggingFace over a flaky link.

The standard ``huggingface_hub`` downloader stalls on this network: its
read timeouts abort a multi-gigabyte transfer part-way and the retry logic
then re-resolves the CDN URL instead of resuming the bytes it already has.
``curl -C -`` resumes from the byte offset, which is exactly what a throttled
and dropping connection needs.

For every file we know the expected size from the Hub API, so the loop can
tell "done" from "still going" and keep going until the size matches.

Targets cover the plan's model manifest (table 6):

    make fetch-models TARGETS=moonshine_base,stt_distil
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# target -> (repo, subfolder, only_exact_files, dest_subdir)
#   subfolder None  -> every file of the repo is fetched
#   only None       -> every matching file under subfolder is fetched
TARGETS = {
    # --- STT (chapter 4.3): Moonshine primary, distil fallback ------------
    "moonshine_base": (
        "moonshine-ai/moonshine", "onnx/merged/base/float",
        ("encoder_model.onnx", "decoder_model_merged.onnx"),
        "models/moonshine/base",
    ),
    # Low-RAM tier for constrained devices.
    "moonshine_tiny": (
        "moonshine-ai/moonshine", "onnx/merged/tiny/float",
        ("encoder_model.onnx", "decoder_model_merged.onnx"),
        "models/moonshine/tiny",
    ),
    "stt_distil": (
        "Systran/faster-distil-whisper-small.en", None, None,
        "models/stt/distil-small.en",
    ),
    # --- LLM brain (chapter 4.4): converted to GGUF before serving --------
    "llm_qwen35_2b": (
        "Qwen/Qwen3.5-2B", None, None,
        "models/llm/qwen35_2b",
    ),
    # --- The voice (chapter 4.5): NeuTTS Air + NeuCodec ------------------
    "tts_neutts_air": (
        "neuphonic/neutts-air", None,
        ("neutss-air-BF16.gguf", "config.json", "generation_config.json",
         "tokenizer.json", "tokenizer_config.json", "vocab.json"),
        "models/neutts-air",
    ),
    "tts_neucodec": (
        "neuphonic/neucodec", None, None,
        "models/neucodec",
    ),
    # --- Legacy targets kept for the v1 / teacher path --------------------
    "teacher": (
        "mlx-community/Qwen3.5-9B-4bit", None, None,
        "models/teacher/Qwen3.5-9B-4bit",
    ),
    "mlx_base": (
        "mlx-community/Qwen3.5-0.8B-MLX-bf16", None, None,
        "models/mlx_base/Qwen3.5-0.8B-MLX-bf16",
    ),
    # Runtime TTS: clones the voice from the bank clips.
    "tts_base": (
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base", None, None,
        "models/tts_base/Qwen3-TTS-12Hz-0.6B-Base",
    ),
    # Build-time only: renders the emotion reference clips. Never shipped.
    "tts_design": (
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", None, None,
        "models/tts_design/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    ),
}

# Small files we never need to bother resuming.
SKIP_PATTERNS = (".gitattributes", ".md")


def repo_files(repo: str, subfolder: str | None, only: tuple | None) -> list[dict]:
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    out = []
    for sib in data.get("siblings", []):
        name = sib["rfilename"]
        if subfolder:
            if not name.startswith(f"{subfolder}/"):
                continue
            name = name[len(subfolder) + 1:]
        if any(name == p or name.endswith(p) for p in SKIP_PATTERNS):
            continue
        if only and name not in only:
            continue
        size = sib.get("size")
        if size is None:
            try:
                req = urllib.request.Request(
                    f"https://huggingface.co/{repo}/resolve/main/{subfolder + '/' if subfolder else ''}{name}",
                    method="HEAD",
                    headers={"User-Agent": "curl/8"},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    size = int(resp.headers.get("Content-Length", 0))
            except Exception:
                size = 0
        out.append({"name": name, "size": size or 0})
    return out


def fetch(repo: str, name: str, dest: Path, expected: int, attempts: int = 60) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/main/{name}"
    for attempt in range(attempts):
        if dest.exists() and expected and dest.stat().st_size >= expected:
            return True
        cmd = [
            # HTTP/1.1 rather than HTTP/2: the CDN keeps cancelling HTTP/2
            # streams on this link, and each cancel costs a reconnect.
            "curl", "--http1.1", "-L", "-C", "-", "--fail", "--silent",
            "--show-error", "--connect-timeout", "30", "--max-time", "7200",
            "-o", str(dest), url,
        ]
        # No --speed-limit: on a slow but steady link, aborting for being slow
        # just throws away the connection and the bytes already transferred.
        subprocess.run(cmd, check=False)
        have = dest.stat().st_size if dest.exists() else 0
        if expected and have >= expected:
            return True
        if not expected and have > 0:
            return True
        print(f"    retry {attempt + 1}/{attempts}: {name} at {have / 1e6:.1f} MB")
        time.sleep(2)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=None, help="explicit repo id")
    ap.add_argument("--dest", type=Path, default=None)
    ap.add_argument(
        "--targets", default="moonshine_base,stt_distil",
        help=f"named targets (available: {', '.join(TARGETS)})",
    )
    args = ap.parse_args()

    jobs = (
        [(args.repo, args.dest)]
        if args.repo
        else [(TARGETS[t], t) for t in args.targets.split(",") if t in TARGETS]
    )

    for job, target in jobs:
        if isinstance(job, tuple):
            repo, subfolder, only, dest = job
            dest = Path(dest)
        else:
            repo, dest = job, Path("models") / target / job.split("/")[-1]
            subfolder, only = None, None
        print(f"== {repo} -> {dest}")
        files = repo_files(repo, subfolder, only)
        total = sum(f["size"] for f in files)
        print(f"   {len(files)} files, {total / 1e9:.2f} GB")
        t0 = time.time()
        for f in sorted(files, key=lambda x: -x["size"]):
            name = f["name"]
            rel = f"{subfolder}/{name}" if subfolder else name
            target = dest / name
            if target.exists() and f["size"] and target.stat().st_size >= f["size"]:
                print(f"   have {name} ({target.stat().st_size / 1e6:.1f} MB)")
                continue
            print(f"   get  {name} ({f['size'] / 1e6:.1f} MB)")
            ok = fetch(repo, rel, target, f["size"])
            if not ok:
                print(f"   FAILED {name}")
                return 1
            el = time.time() - t0
            got = sum(x.stat().st_size for x in dest.rglob("*") if x.is_file())
            print(f"        {el / 60:.1f}m elapsed, {got / 1e6:.0f} MB total, "
                  f"{got / 1e6 / max(el, 1):.2f} MB/s")
        print(f"   done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
