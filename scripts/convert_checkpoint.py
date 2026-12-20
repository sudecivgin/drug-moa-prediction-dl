"""Convert an old-format PyTorch checkpoint to .safetensors, after checking its hash.

    python scripts/convert_checkpoint.py weights/resnet50_a1_0-14fe96d1.pth
    # -> weights/resnet50_a1_0-14fe96d1.safetensors, for `cellmoa features --weights`

Why: timm's ResNet-50 weights (``resnet50.a1_in1k``) are also published on the
pytorch-image-models GitHub releases, which helps where the Hugging Face hub is not
reachable:

    https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth

That file uses the pre-1.6 pickle format, which current PyTorch refuses to load safely
(``weights_only=True``), because unpickling can run code. timm names its files with the
first 8 hex digits of their SHA-256, so this script checks the hash against the name
first and refuses to unpickle a file whose hash does not match. The .safetensors output
holds tensors only and loads without unpickling.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--sha256", help="expected hash (or prefix); default: the 8 hex digits at the end of the name")
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    expected = args.sha256
    if expected is None:
        m = re.search(r"-([0-9a-f]{8})$", args.checkpoint.stem)
        if not m:
            sys.exit("no hash in the file name; pass --sha256 with the published hash")
        expected = m.group(1)
    actual = sha256(args.checkpoint)
    if not actual.startswith(expected.lower()):
        sys.exit(f"hash mismatch: expected {expected}..., got {actual}. Not loading this file.")
    print(f"sha256 ok: {actual}")

    import torch
    from safetensors.torch import save_file

    # Safe only because the hash matched the published file above.
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    tensors = {k: v.contiguous() for k, v in state.items() if isinstance(v, torch.Tensor)}
    if len(tensors) != len(state):
        sys.exit(f"{len(state) - len(tensors)} entries are not tensors; not a plain state dict")
    out = args.out or args.checkpoint.with_suffix(".safetensors")
    save_file(tensors, str(out))
    print(f"{len(tensors)} tensors -> {out}")


if __name__ == "__main__":
    main()
