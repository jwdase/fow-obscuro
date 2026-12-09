"""Export selected PyTorch priors to CRC-checked native C++ float32 tensors.

Run through Slurm on the training environment. Outputs/checkpoints stay out of Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

from training.board_belief.common import atomic_bytes, write_json


def encode_model(state: dict, kind: int) -> bytes:
    import torch
    payload = bytearray(b"FOWPR001" + struct.pack("<II", kind, len(state)))
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous().to(torch.float32)
        if not torch.isfinite(tensor).all():
            raise ValueError("non-finite checkpoint tensor")
        encoded = name.encode("ascii")
        payload.extend(struct.pack("<I", len(encoded)) + encoded)
        payload.extend(struct.pack("<I", tensor.ndim))
        payload.extend(struct.pack("<" + "I" * tensor.ndim, *tensor.shape))
        payload.extend(tensor.numpy().astype("<f4", copy=False).tobytes())
    payload.extend(struct.pack("<I", zlib.crc32(payload)))
    return bytes(payload)


def main():
    import torch
    from training.board_belief.model import BoardRanker
    from training.move_policy.model import ObservationPolicy
    from training.move_policy.data import ACTIONS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--board", type=Path)
    ap.add_argument("--action", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not args.board and not args.action:
        ap.error("provide at least one checkpoint")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"format": "FOWPR001", "models": {}}
    for name, path, kind, cls in (("board", args.board, 1, BoardRanker), ("action", args.action, 2, ObservationPolicy)):
        if not path:
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if name == "board" and (checkpoint["protocol"]["mode"] != "full-history" or checkpoint["model_config"] != {"hidden": 96, "embedding": 8}):
            raise ValueError("native board inference requires the full-history 96/8 architecture")
        if name == "action" and (checkpoint["actions"] != ACTIONS or checkpoint["model_config"] != {"embedding": 16, "hidden": 256, "dropout": 0.1}):
            raise ValueError("native action inference requires the frozen 16/256 architecture/vocabulary")
        model = cls(**checkpoint["model_config"]).eval()
        model.load_state_dict(checkpoint["model"], strict=True)
        payload = encode_model(model.state_dict(), kind)
        output = args.out / f"{name}.fowmodel"
        atomic_bytes(output, payload)
        manifest["models"][name] = {"file": output.name, "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(), "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "epoch": checkpoint["epoch"], "model_config": checkpoint["model_config"], "protocol": checkpoint["protocol"]}
    write_json(args.out / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
