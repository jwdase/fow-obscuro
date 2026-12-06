"""Replay each player's information through the C++ tracker; never inject truth."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from .common import digest, player_history, read_replay, write_json


def split_games(ids: list[str], seed: int) -> dict[str, str]:
    if len(ids) < 5 or len(set(ids)) != len(ids):
        raise ValueError("need at least five distinct games")
    order = sorted(ids, key=lambda game: digest(f"{seed}:{game}"))
    n = max(1, len(order) // 5)
    return {game: ("validation" if i < n else "test" if i < 2 * n else "train")
            for i, game in enumerate(order)}


def examples(replay: dict, binary: Path, cap: int, seed: int, max_plies: int,
             stride: int = 1) -> list[dict]:
    rows = []
    # The final frame is a terminal position, not another decision example.
    stop = min(max_plies, len(replay["frames"]) - 1)
    for side in (0, 1):
        history = player_history(replay, side, stop - 1)
        emit = [ply % 2 == side and (ply // 2) % stride == 0 for ply in range(stop)]
        protocol = "".join(f"{step['observation']} {step['own_move'] or '-'} {int(emit[ply])}\n"
                           for ply, step in enumerate(history))
        rng_seed = int(digest(f"{seed}:{replay['id']}:{side}")[:16], 16)
        result = subprocess.run([str(binary.resolve()), ("white", "black")[side], str(cap), str(rng_seed)],
                                input=protocol, text=True, capture_output=True, timeout=180, check=True)
        outputs = [json.loads(line) for line in result.stdout.splitlines()]
        if len(outputs) != stop:
            raise ValueError("tracker emitted an unexpected number of steps")
        for ply, output in enumerate(outputs):
            if output["ply"] != ply:
                raise ValueError("tracker step mismatch")
            if not emit[ply]:
                continue
            boards = output.pop("boards")
            truth = replay["frames"][ply]["board"]
            # Truth is used only AFTER candidate generation. Missing targets stay missing.
            target = boards.index(truth) if truth in boards else -1
            rows.append({"schema": 1, "game_id": replay["id"], "ply": ply, "side": side,
                         "history": history[:ply + 1], "candidates": boards, "target": target,
                         "tracker": output})
    return sorted(rows, key=lambda row: row["ply"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replays", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--binary", type=Path, default=Path("build/belief_candidates"))
    ap.add_argument("--cap", type=int, default=2048)
    ap.add_argument("--max-plies", type=int, default=40)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    if args.max_plies < 2 or args.stride < 1 or not 512 <= args.cap <= 60000:
        ap.error("invalid max-plies, stride or cap")
    paths = sorted(args.replays.glob("*.json.gz")) + sorted(args.replays.glob("*.json"))
    replays = [read_replay(path) for path in paths]
    splits = split_games([replay["id"] for replay in replays], args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "dataset.json").exists():
        raise FileExistsError("dataset already exists; select a new output directory")
    write_json(args.out / "splits.json", splits)
    counts = {name: Counter() for name in ("train", "validation", "test")}
    streams = {name: gzip.open(args.out / f"{name}.jsonl.gz.tmp", "wt") for name in counts}
    try:
        for replay in replays:
            name = splits[replay["id"]]
            counts[name]["games"] += 1
            for row in examples(replay, args.binary, args.cap, args.seed, args.max_plies, args.stride):
                streams[name].write(json.dumps(row, separators=(",", ":")) + "\n")
                count = counts[name]
                count["examples"] += 1
                count["covered"] += row["target"] >= 0
                count["ambiguous"] += len(row["candidates"]) > 1
                count["covered_ambiguous"] += row["target"] >= 0 and len(row["candidates"]) > 1
                count["recovered"] += row["tracker"]["recovered"]
                count["approximate"] += row["tracker"]["approximate"]
                count["candidate_boards"] += len(row["candidates"])
            print(json.dumps({"game": replay["id"], "split": name, "totals": dict(counts[name])}), flush=True)
    finally:
        for stream in streams.values():
            stream.close()
    for name in streams:
        (args.out / f"{name}.jsonl.gz.tmp").replace(args.out / f"{name}.jsonl.gz")
    metadata = {"schema": 1, "seed": args.seed, "cap": args.cap, "max_plies": args.max_plies,
                "stride": args.stride, "counts": {k: dict(v) for k, v in counts.items()},
                "raw_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                "target": "board placement, with rights/en-passant variants merged",
                "missing_truth": "retained as target=-1; excluded from conditional ranking loss"}
    write_json(args.out / "dataset.json", metadata)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
