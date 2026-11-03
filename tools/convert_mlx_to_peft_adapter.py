#!/usr/bin/env python3
"""Convert an MLX LoRA adapter to the PEFT layout llama.cpp can consume.

Why this exists
---------------
Training runs on Apple Silicon through ``mlx_lm.lora`` because the PyTorch
path cannot run Gemma 4's Gated DeltaNet layers efficiently on macOS. The
deployment path is llama.cpp, and ``convert_lora_to_gguf.py`` only understands
PEFT adapters. The two layouts differ in two ways that are easy to get wrong:

  * MLX stores A as ``[in, rank]`` and B as ``[rank, out]``; PEFT stores
    A as ``[rank, in]`` and B as ``[out, rank]``. Both are transposes.
  * MLX calls the *direct* multiplier ``scale``. PEFT stores ``lora_alpha``
    and llama.cpp applies ``alpha / rank``. So the faithful conversion is
    ``lora_alpha = scale * rank``, not ``alpha = scale``.

The tool refuses to write a partial adapter: every A must have a B, every
tensor must map to a known Gemma 4 text name, and the rank must agree on both
sides. It records the source hash and the conversion in ``report.json``.

Usage::

    python tools/convert_mlx_to_peft_adapter.py \
        --adapter models/llm/gemma-4-e2b-tool-emotion-lora \
        --out models/llm/gemma-4-e2b-tool-emotion-lora-peft
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE = "google/gemma-4-E2B-it"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hf_base_name(mlx_name: str) -> str:
    """Map an MLX module path to the Hugging Face Gemma 4 text path."""
    if mlx_name.startswith("language_model.model."):
        return "model.language_model." + mlx_name[len("language_model.model."):]
    if mlx_name.startswith("model.language_model."):
        return mlx_name
    if mlx_name.startswith("language_model."):
        return "model.language_model." + mlx_name[len("language_model."):]
    raise ValueError(
        f"unexpected MLX module path {mlx_name!r}; expected language_model.model.*"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", type=Path, required=True,
                    help="MLX adapter directory (adapters.safetensors + adapter_config.json)")
    ap.add_argument("--out", type=Path, required=True,
                    help="output directory for the PEFT adapter")
    ap.add_argument("--base-model-id", default=DEFAULT_BASE,
                    help=f"HF base model id for adapter_config.json (default: {DEFAULT_BASE})")
    args = ap.parse_args()

    weights_path = args.adapter / "adapters.safetensors"
    config_path = args.adapter / "adapter_config.json"
    for path in (weights_path, config_path):
        if not path.exists():
            raise SystemExit(f"missing adapter file: {path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    params = config.get("lora_parameters") or {}
    rank = int(params.get("rank", 0))
    scale = float(params.get("scale", 0.0))
    dropout = float(params.get("dropout", 0.0))
    if rank <= 0 or scale <= 0:
        raise SystemExit(
            "adapter_config.json has no usable lora_parameters.rank/scale; "
            "was this produced by mlx_lm.lora?"
        )

    tensors = load_file(str(weights_path))
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in tensors.items():
        if name.endswith(".lora_a"):
            base = name[: -len(".lora_a")]
            pairs.setdefault(base, {})["a"] = tensor
        elif name.endswith(".lora_b"):
            base = name[: -len(".lora_b")]
            pairs.setdefault(base, {})["b"] = tensor
        else:
            # mlx_lm.lora normally saves only A/B, but keep a loud failure
            # rather than silently dropping a tensor.
            raise SystemExit(f"unexpected adapter tensor {name!r}; expected .lora_a/.lora_b")

    if not pairs:
        raise SystemExit("adapter contains no LoRA pairs")

    out_tensors: dict[str, torch.Tensor] = {}
    modules: list[str] = []
    for base, pair in sorted(pairs.items()):
        if set(pair) != {"a", "b"}:
            raise SystemExit(f"{base}: missing {'B' if 'a' in pair else 'A'} half")
        a, b = pair["a"], pair["b"]
        if a.ndim != 2 or b.ndim != 2:
            raise SystemExit(f"{base}: expected 2-D LoRA tensors, got {tuple(a.shape)}/{tuple(b.shape)}")
        if a.shape[1] != rank or b.shape[0] != rank:
            raise SystemExit(
                f"{base}: rank mismatch: A{a.shape} B{b.shape}, config rank={rank}"
            )
        hf_base = hf_base_name(base)
        peft_a = "base_model.model." + hf_base + ".lora_A.weight"
        peft_b = "base_model.model." + hf_base + ".lora_B.weight"
        out_tensors[peft_a] = a.T.contiguous().to(torch.float32)
        out_tensors[peft_b] = b.T.contiguous().to(torch.float32)
        modules.append(hf_base.rsplit(".", 1)[-1])

    args.out.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, str(args.out / "adapter_model.safetensors"))

    # llama.cpp applies alpha / rank. MLX applies scale directly.
    alpha = scale * rank
    peft_config = {
        "base_model_name_or_path": args.base_model_id,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": rank,
        "target_modules": sorted(set(modules)),
        "task_type": "CAUSAL_LM",
    }
    (args.out / "adapter_config.json").write_text(
        json.dumps(peft_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report = {
        "source": str(args.adapter),
        "source_sha256": sha256(weights_path),
        "out": str(args.out),
        "base_model_id": args.base_model_id,
        "modules": len(pairs),
        "tensors": len(out_tensors),
        "rank": rank,
        "mlx_scale": scale,
        "lora_alpha": alpha,
        "dropout": dropout,
        "target_modules": sorted(set(modules)),
    }
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"converted {len(pairs)} modules ({len(out_tensors)} tensors), rank {rank}")
    print(f"MLX scale {scale} -> PEFT lora_alpha {alpha} (llama.cpp applies {alpha}/{rank})")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
