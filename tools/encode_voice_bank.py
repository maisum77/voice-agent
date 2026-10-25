#!/usr/bin/env python3
"""Pre-encode the voice bank's reference clips into NeuCodec ref codes.

The runtime voice path runs the GGUF backbone plus the decode-only ONNX
codec, and must never load the torch codec. So the codes are produced
once, at build time, next to the bank:

    .venv/bin/python tools/encode_voice_bank.py --codec models/neucodec
    .venv/bin/python tools/encode_voice_bank.py --bank models/voice/bank --stamp

writes ``<bank>/codes/<clip>.npy`` (int codes, ~50 frames per second at
24 kHz). The engine wrapper loads them by clip stem; a missing file is a
hard error whose message points here.

Offline layout (no hub calls once fetched):
    models/neucodec/        neucodec pytorch_model.bin + preprocessed config
    models/w2v-bert-2.0/    the semantic backbone of the codec encoder

Same clip geometry as neutts.encode_reference: the wav is loaded at
16 kHz mono through librosa before encoding, so a re-encode reproduces
the codes bit for bit.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_CODEC = ROOT / "models/neucodec"
DEFAULT_W2V = ROOT / "models/w2v-bert-2.0"


def build_local_neucodec(codec_dir: Path, w2v_dir: Path):
    """Build the pip neucodec NeuCodec without touching the hub.

    The package's ``from_pretrained`` only accepts hub ids, and the
    constructor hardcodes the hub id of the semantic backbone. So instead:
    point both backbone and feature extractor at the local w2v-bert
    directory, construct the module tree, then load the package's own
    checkpoint (``pytorch_model.bin``) over it — the file the hub loader
    itself fetches.
    """
    import torch
    import transformers
    import neucodec.model as ncmodel

    for required, label in ((codec_dir, "neucodec"), (w2v_dir, "w2v-bert-2.0")):
        expected = "pytorch_model.bin" if label == "neucodec" else "model.safetensors"
        if not (required / expected).exists():
            target = "tts_neucodec_bin" if label == "neucodec" else "w2v_bert"
            raise RuntimeError(
                f"{label} weights missing under {required}\n"
                f"    fetch with: make fetch TARGETS={target}"
            )

    # Capture the bound classmethods first, then patch. The wrappers call
    # the captured objects directly (cls already bound), so no None-cls
    # gymnastics and no signature drift across transformers versions.
    real_semantic = ncmodel.Wav2Vec2BertModel.from_pretrained
    real_feature = ncmodel.AutoFeatureExtractor.from_pretrained

    def local_semantic(*args, **kwargs):
        kwargs.setdefault("output_hidden_states", True)
        return real_semantic(str(w2v_dir), **kwargs)

    def local_feature(*args, **kwargs):
        return real_feature(str(w2v_dir), **kwargs)

    try:
        ncmodel.Wav2Vec2BertModel.from_pretrained = local_semantic
        ncmodel.AutoFeatureExtractor.from_pretrained = local_feature
        codec = ncmodel.NeuCodec(24_000, 480)
    finally:
        ncmodel.Wav2Vec2BertModel.from_pretrained = real_semantic
        ncmodel.AutoFeatureExtractor.from_pretrained = real_feature

    state = torch.load(str(codec_dir / "pytorch_model.bin"), map_location="cpu")
    # mirrors neucodec.NeuCodec._from_pretrained: the checkpoint is saved
    # full-model; the hub loader drops the training-only tails, otherwise
    # fc_post_* mismatches pollute strict-free loading.
    ignore_keys = ("fc_post_s", "SemanticDecoder")
    state = {k: v.float() for k, v in state.items() if not any(i in k for i in ignore_keys)}
    result = codec.load_state_dict(state, strict=False)
    # The checkpoint carries stale weight-norm g/v keys alongside the plain
    # `weight` tensors every gated module actually uses (old-API artifacts,
    # dropped silently by upstream's strict=False). Tolerate them only with
    # proof: the key must be weight_g/weight_v and its sibling plain `weight`
    # must exist in the checkpoint. Anything else is a real mismatch.
    stale = {
        k for k in result.unexpected_keys
        if k.rsplit(".", 1)[-1] in ("weight_g", "weight_v")
        and ".".join((*k.rsplit(".", 1)[:-1], "weight")) in state
    }
    fresh = [k for k in result.unexpected_keys if k not in stale]
    if fresh:
        raise RuntimeError(
            f"neucodec checkpoint key mismatch: {len(fresh)} unexpected "
            f"keys, e.g. {sorted(fresh)[:4]}"
        )
    if stale:
        print(f"  note: {len(stale)} stale weight_norm g/v keys skipped "
              f"(module uses the checkpoint's plain `weight` tensors)")
    # The semantic backbone was already weight-loaded from the local w2v
    # dir, so the only tolerable gaps are semantic_model.* ones; an audio
    # path tensor absent from the checkpoint means a broken render.
    bad_missing = [k for k in result.missing_keys
                   if not k.startswith("semantic_model.")]
    if bad_missing:
        raise RuntimeError(
            f"neucodec checkpoint does not cover audio-path weights: "
            f"{len(bad_missing)} keys, e.g. {sorted(bad_missing)[:4]}"
        )
    if result.missing_keys:
        print(f"  note: {len(result.missing_keys)} semantic_model.* keys "
              f"taken from the local w2v-bert preload as intended")
    codec.eval()
    print(f"  neucodec loaded from {codec_dir / 'pytorch_model.bin'} "
          f"({len(state)} tensors)")
    return codec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank", type=Path, default=ROOT / "models/voice/bank")
    ap.add_argument("--codec", type=Path, default=DEFAULT_CODEC,
                    help="local neucodec dir (safetensors)")
    ap.add_argument("--w2v", type=Path, default=DEFAULT_W2V,
                    help="local w2v-bert-2.0 dir (codec's semantic backbone)")
    ap.add_argument("--device", default="cpu", help="cpu / mps / cuda")
    ap.add_argument("--clip", default=None,
                    help="encode a single wav instead of the whole bank")
    ap.add_argument("--stamp", action="store_true",
                    help="save an mtime stamp per codes file (verification)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import librosa
    import numpy as np
    import torch

    codec = build_local_neucodec(args.codec, args.w2v)
    codec.to(args.device)

    if args.clip:
        wavs = [(Path(args.clip).stem, Path(args.clip))]
    else:
        manifest = json.loads((args.bank / "bank.json").read_text(encoding="utf-8"))
        wavs = [
            (Path(info["file"]).stem, args.bank / info["file"])
            for info in manifest.get("clips", {}).values()
        ]

    def encode(path: Path) -> np.ndarray:
        wav, _ = librosa.load(str(path), sr=16000, mono=True)
        tensor = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            codes = codec.encode_code(audio_or_path=tensor)
        return np.asarray(codes.detach().cpu()).reshape(-1).astype(np.int64)

    out_dir = args.bank / "codes"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for stem, clip in wavs:
        codes_path = out_dir / f"{stem}.npy"
        if codes_path.exists() and not args.force:
            print(f"  have {stem}: {codes_path.name} "
                  f"({codes_path.stat().st_size} bytes) -- use --force to re-encode")
            continue
        if not clip.exists():
            print(f"  SKIP {stem}: clip file missing ({clip.name})", file=sys.stderr)
            continue
        codes = encode(clip)
        if codes.size == 0:
            print(f"  FAIL {stem}: codec returned zero codes", file=sys.stderr)
            return 1
        np.save(codes_path, codes)
        if args.stamp:
            (out_dir / f"{stem}.stamp.json").write_text(json.dumps(
                {"clip_mtime": clip.stat().st_mtime,
                 "codec": str(args.codec), "w2v": str(args.w2v),
                 "n_frames": int(codes.size)}, indent=2))
        seconds = codes.size / 50.0  # ~50 frames per second
        results.append((stem, codes.size, seconds))
        print(f"  encode {stem}: {codes.size} frames (~{seconds:.2f}s) -> {codes_path.name}")

    if not results:
        print("nothing to do (all codes present; use --force to re-encode)")
        return 0
    print(f"-> {out_dir} ({len(results)} clips)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
