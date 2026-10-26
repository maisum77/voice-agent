"""Merge the trained emotion LoRA into the text-only brain for GGUF export.

The runtime brain is the text-only Qwen3.5-0.8B checkpoint plus the v3
adapter (persona + emotion tags + tool calls). llama.cpp cannot consume a
PEFT adapter, so the adapter is folded into the base weights once here and
the merged checkpoint becomes the single artefact that converts to GGUF.

Why a dedicated tool
--------------------
The merge is silent when it goes wrong: PEFT happily loads an adapter whose
keys do not match and leaves the base weights untouched. The v3 adapter was
trained against the text-only layout (``model.layers``), while the shipped
adapter file names were written in the multimodal layout
(``model.language_model.layers``) in earlier versions. So this tool:

  * asserts the adapter resolves to exactly the expected 96 LoRA modules,
  * asserts every one of the 192 adapter tensors lands on a real module,
  * asserts the merge actually changed the weights (not a no-op),
  * records the adapter hash and module set so the GGUF is traceable.

Usage:
    python tools/merge_brain.py
    python tools/merge_brain.py --out models/llm/agents3_text_merged_v3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import TEXT_BASE_DIR, write_json  # noqa: E402

DEFAULT_ADAPTER = (
    Path(__file__).resolve().parent.parent
    / "models/llm/v3_upload/agents3_emotion_adapter/adapter"
)
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "models/llm/agents3_text_merged_v3"

ADAPTER_RE = re.compile(
    r"^base_model\.model\.model\.(?:language_model\.)?layers\.(\d+)\.(.+)\.lora_(A|B)\.weight$"
)
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_modules(adapter_dir: Path) -> tuple[set[tuple[int, str]], int, int]:
    """The (layer, module) set the adapter file actually carries."""
    from safetensors import safe_open

    adapter_file = adapter_dir / "adapter_model.safetensors"
    if not adapter_file.exists():
        raise SystemExit(f"adapter weights missing: {adapter_file}")

    modules: set[tuple[int, str]] = set()
    tensors = 0
    with safe_open(str(adapter_file), framework="pt") as fh:
        for key in fh.keys():
            m = ADAPTER_RE.match(key)
            if not m:
                raise SystemExit(f"unexpected adapter key layout: {key}")
            modules.add((int(m.group(1)), m.group(2)))
            tensors += 1

    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    return modules, tensors, int(config["r"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=TEXT_BASE_DIR,
                    help="text-only base checkpoint (no adapter yet)")
    ap.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--expect-modules", type=int, default=96,
                    help="fail unless the adapter resolves to this many modules")
    ap.add_argument("--device", default="cpu",
                    help="cpu is plenty: merge is pure weight arithmetic")
    args = ap.parse_args()

    if not (args.base / "config.json").exists():
        raise SystemExit(f"base checkpoint missing: {args.base}")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(
            f"output already exists and is non-empty: {args.out}\n"
            "remove it first; refusing to merge into a stale directory"
        )

    modules, tensors, rank = adapter_modules(args.adapter)
    if len(modules) != args.expect_modules:
        raise SystemExit(
            f"adapter resolves to {len(modules)} modules, expected "
            f"{args.expect_modules}: refusing to merge a partial adapter"
        )
    expected_tensors = 2 * args.expect_modules
    if tensors != expected_tensors:
        raise SystemExit(
            f"adapter has {tensors} tensors, expected {expected_tensors}"
        )

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[merge] base     {args.base}")
    print(f"[merge] adapter  {args.adapter} (rank {rank}, {len(modules)} modules)")
    model = AutoModelForCausalLM.from_pretrained(
        str(args.base), dtype=torch.bfloat16, device_map=args.device,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(args.base))

    model = PeftModel.from_pretrained(model, str(args.adapter))

    # 1. The modules PEFT actually attached must be exactly the adapter's set.
    attached: set[tuple[int, str]] = set()
    for name, module in model.named_modules():
        if hasattr(module, "lora_A"):
            m = re.match(r"^.*\.layers\.(\d+)\.(.+)$", name)
            if m is None:
                raise SystemExit(f"LoRA attached to an unexpected module: {name}")
            attached.add((int(m.group(1)), m.group(2)))
    if attached != modules:
        missing = sorted(modules - attached)
        extra = sorted(attached - modules)
        raise SystemExit(
            "PEFT attached a different module set than the adapter file:\n"
            f"  missing={missing[:5]} ({len(missing)})\n"
            f"  extra={extra[:5]} ({len(extra)})"
        )

    # 2. The merge must actually change weights. A zero-init adapter or a
    #    silently skipped merge leaves the base untouched; catch it here.
    probe_name = "model.layers.0.mlp.down_proj"
    probe_before = model.get_base_model().get_submodule(probe_name).weight.detach().clone()
    model = model.merge_and_unload()
    probe_after = model.get_submodule(probe_name).weight.detach()
    delta = (probe_after.float() - probe_before.float()).abs()
    if float(delta.max()) == 0.0:
        raise SystemExit("merge was a no-op on the probe module: adapter did not apply")
    print(f"[merge] probe delta max={float(delta.max()):.3e} mean={float(delta.mean()):.3e}")

    # 3. Save the merged text-only checkpoint plus its tokenizer.
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out), safe_serialization=True)
    tokenizer.save_pretrained(str(args.out))
    for name in TOKENIZER_FILES:
        src = args.base / name
        dst = args.out / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    weight_files = sorted(args.out.glob("*.safetensors"))
    if not weight_files:
        raise SystemExit(f"no safetensors written to {args.out}")

    report = {
        "base": str(args.base),
        "adapter": str(args.adapter),
        "adapter_sha256": sha256(args.adapter / "adapter_model.safetensors"),
        "adapter_rank": rank,
        "modules": len(modules),
        "tensors": tensors,
        "probe_delta_max": float(delta.max()),
        "probe_delta_mean": float(delta.mean()),
        "out": str(args.out),
        "weights": {p.name: p.stat().st_size for p in weight_files},
    }
    write_json(args.out / "merge_report.json", report)
    print(f"[merge] wrote {args.out} ({sum(report['weights'].values())/1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
