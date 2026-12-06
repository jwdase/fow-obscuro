"""Per-game uint8 candidate shards and bounded-memory training access."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from .common import BOARD_CHARS, digest, player_history, read_replay, write_json

ASCII_TO_TOKEN = np.full(256, 255, dtype=np.uint8)
for index, char in enumerate(BOARD_CHARS):
    ASCII_TO_TOKEN[ord(char)] = index


def encode_candidates(boards: list[str]) -> np.ndarray:
    if any(len(board) != 64 for board in boards):
        raise ValueError("candidate must contain 64 squares")
    raw = np.frombuffer("".join(boards).encode("ascii"), dtype=np.uint8)
    result = ASCII_TO_TOKEN[raw].reshape(-1, 64)
    if np.any(result == 255):
        raise ValueError("invalid candidate piece")
    return result


def grouped_splits(replays: list[dict], seed: int, forced_train: set[str]) -> tuple[dict, dict]:
    """Keep duplicate move sequences together; inspected games cannot be holdouts."""
    groups = {}
    for replay in replays:
        sequence = digest(" ".join(frame["move"] for frame in replay["frames"][1:]))
        groups.setdefault(sequence, []).append(replay["id"])
    forced_groups = {group for group, ids in groups.items() if set(ids) & forced_train}
    order = sorted(set(groups) - forced_groups, key=lambda group: digest(f"{seed}:{group}"))
    target = max(1, len(replays) // 5)
    splits = {game: "train" for group in forced_groups for game in groups[group]}
    counts = {"validation": 0, "test": 0}
    for group in order:
        split = "validation" if counts["validation"] < target else "test" if counts["test"] < target else "train"
        for game in groups[group]:
            splits[game] = split
        if split != "train":
            counts[split] += len(groups[group])
    if not all(counts.values()) or not any(value == "train" for value in splits.values()):
        raise ValueError("not enough independent groups for train/validation/test")
    return splits, {"sequence_groups": groups, "forced_training_ids": sorted(forced_train),
                    "forced_training_groups": sorted(forced_groups), "requested_holdout_games": target}


def prepare_game(replay: dict, args, fingerprint: str, raw_hash: str) -> dict:
    game = replay["id"]
    meta_path = args.out / "shards" / f"{game}.json"
    binary_path = meta_path.with_suffix(".bin")
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text())
        if (metadata["fingerprint"] != fingerprint or metadata["raw_sha256"] != raw_hash
                or binary_path.stat().st_size != metadata["binary_bytes"]):
            raise ValueError(f"incompatible cached shard: {game}")
        return {"game_id": game, "cached": True, "binary_bytes": metadata["binary_bytes"]}
    if shutil.disk_usage(args.out).free < args.min_free_gb * 2**30:
        raise RuntimeError("free storage is below the preprocessing reserve")
    stop = min(args.max_plies, len(replay["frames"]) - 1)
    histories = [player_history(replay, side, stop - 1) for side in (0, 1)]
    metadata = {"schema": 1, "game_id": game, "raw_sha256": raw_hash,
                "fingerprint": fingerprint, "histories": histories, "rows": []}
    temporary = binary_path.with_suffix(".bin.tmp")
    binary_hash = hashlib.sha256()
    offset = 0
    with temporary.open("wb") as output, tempfile.TemporaryDirectory(prefix="fow-shard-") as directory:
        for side in (0, 1):
            protocol = "".join(f"{step['observation']} {step['own_move'] or '-'} {int(ply % 2 == side)}\n"
                               for ply, step in enumerate(histories[side]))
            inputs = Path(directory) / "input.txt"
            inputs.write_text(protocol)
            rng_seed = int(digest(f"{args.tracker_seed}:{game}:{side}")[:16], 16)
            with inputs.open() as stdin, (Path(directory) / "stderr.txt").open("w+") as stderr:
                process = subprocess.Popen([str(args.binary.resolve()), ("white", "black")[side],
                                            str(args.cap), str(rng_seed)],
                                           stdin=stdin, stdout=subprocess.PIPE, stderr=stderr, text=True)
                try:
                    count = 0
                    for line in process.stdout:
                        row = json.loads(line)
                        if row["ply"] != count:
                            raise ValueError("non-contiguous candidate output")
                        if count % 2 == side:
                            boards = row.pop("boards")
                            truth = replay["frames"][count]["board"]
                            target = boards.index(truth) if truth in boards else -1
                            payload = encode_candidates(boards).tobytes()
                            output.write(payload)
                            binary_hash.update(payload)
                            metadata["rows"].append({"ply": count, "side": side, "offset": offset,
                                                     "count": len(boards), "target": target,
                                                     "approximate": row["approximate"],
                                                     "recovered": row["recovered"]})
                            offset += len(boards)
                        count += 1
                    code = process.wait(timeout=30)
                    if code or count != stop:
                        stderr.seek(0)
                        raise RuntimeError(f"tracker failed for {game}/{side}: {code}, {stderr.read()[-2000:]}")
                finally:
                    if process.poll() is None:
                        process.kill()
                    process.wait()
                    process.stdout.close()
    metadata["rows"].sort(key=lambda row: row["ply"])
    metadata["binary_bytes"] = offset * 64
    metadata["binary_sha256"] = binary_hash.hexdigest()
    temporary.replace(binary_path)
    write_json(meta_path, metadata)
    return {"game_id": game, "cached": False, "binary_bytes": metadata["binary_bytes"],
            "examples": len(metadata["rows"]),
            "covered": sum(row["target"] >= 0 for row in metadata["rows"])}


class CandidateDataset:
    """Read small row/history metadata; memory-map at most `cache_games` board files."""
    def __init__(self, root: Path, split: str, cache_games: int = 8):
        from .model import encode_history
        import torch
        self.root = root
        self.metadata = json.loads((root / "dataset.json").read_text())
        self.cache_games = cache_games
        self.maps = OrderedDict()
        self.histories = {}
        self.rows = []
        for game, game_split in self.metadata["splits"].items():
            if game_split != split:
                continue
            shard = json.loads((root / "shards" / f"{game}.json").read_text())
            self.histories[game] = [torch.tensor(encode_history(h), dtype=torch.long) for h in shard["histories"]]
            self.rows.extend({**row, "game_id": game} for row in shard["rows"])
        self.eligible = [i for i, row in enumerate(self.rows) if row["target"] >= 0 and row["count"] > 1]

    def __len__(self):
        return len(self.rows)

    def history(self, row: dict, mode: str):
        import torch
        source = self.histories[row["game_id"]][row["side"]]
        if mode == "full-history":
            return source[:row["ply"] + 1]
        if mode == "current-observation":
            current = source[row["ply"]:row["ply"] + 1].clone()
            current[:, 64:] = 0  # No previous own move or other history feature.
            return current
        raise ValueError(f"unknown history mode: {mode}")

    def candidates(self, row: dict):
        game = row["game_id"]
        if game not in self.maps:
            if len(self.maps) >= self.cache_games:
                _, old = self.maps.popitem(last=False)
                old._mmap.close()
            path = self.root / "shards" / f"{game}.bin"
            self.maps[game] = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, 64)
        self.maps.move_to_end(game)
        return self.maps[game][row["offset"]:row["offset"] + row["count"]]

    def close(self):
        for value in self.maps.values():
            value._mmap.close()
        self.maps.clear()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replays", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--binary", type=Path, default=Path("build/belief_candidates"))
    ap.add_argument("--cap", type=int, default=60000)
    ap.add_argument("--tracker-seed", type=int, default=17)
    ap.add_argument("--split-seed", type=int, default=17)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-plies", type=int, default=10000)
    ap.add_argument("--exclude-holdout-config", type=Path)
    ap.add_argument("--splits", type=Path, help="honor a frozen split map, e.g. from diverse_download")
    ap.add_argument("--min-free-gb", type=float, default=8)
    args = ap.parse_args()
    if not 512 <= args.cap <= 60000 or min(args.workers, args.max_plies) < 1:
        ap.error("invalid preparation settings")
    paths = sorted(args.replays.glob("*.json.gz")) + sorted(args.replays.glob("*.json"))
    replays = [read_replay(path) for path in paths]
    if len(replays) < 5 or len({r["id"] for r in replays}) != len(replays):
        raise ValueError("need at least five distinct replays")
    raw_hashes = {replay["id"]: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path, replay in zip(paths, replays)}
    forced = set()
    if args.exclude_holdout_config:
        audit = json.loads(args.exclude_holdout_config.read_text())
        forced = {name.split(".")[0] for name in audit["raw_sha256"]}
        if not forced <= set(raw_hashes):
            raise ValueError("inspected games are missing from the input corpus")
    splits, grouping = grouped_splits(replays, args.split_seed, forced)
    if args.splits:
        frozen = json.loads(args.splits.read_text())
        if set(frozen) != set(raw_hashes) or set(frozen.values()) != {"train", "validation", "test"}:
            raise ValueError("frozen splits must cover exactly the input games and all three partitions")
        if any(frozen[game] != "train" for game in forced):
            raise ValueError("an inspected game was assigned to a holdout")
        for ids in grouping["sequence_groups"].values():
            if len({frozen[game] for game in ids}) != 1:
                raise ValueError("duplicate move sequences cross frozen splits")
        splits = frozen
        grouping["split_policy"] = "externally frozen"
        grouping.pop("requested_holdout_games", None)
        grouping["frozen_split_counts"] = {name: sum(value == name for value in splits.values())
                                           for name in ("train", "validation", "test")}
    config = {"schema": 2, "format": "per-game-uint8", "cap": args.cap,
              "tracker_seed": args.tracker_seed, "split_seed": args.split_seed,
              "max_plies": args.max_plies, "raw_sha256": raw_hashes, "splits": splits,
              "grouping": grouping, "board_vocab": BOARD_CHARS,
              "preprocess_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest()}
    config["fingerprint"] = digest(json.dumps(config, sort_keys=True))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "shards").mkdir(exist_ok=True)
    if (args.out / "config.json").exists() and json.loads((args.out / "config.json").read_text()) != config:
        raise ValueError("dataset output directory has different provenance")
    write_json(args.out / "config.json", config)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(prepare_game, replay, args, config["fingerprint"], raw_hashes[replay["id"]])
                   for replay in replays]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)
    counts = {split: {"games": 0, "examples": 0, "covered": 0, "ambiguous": 0, "covered_ambiguous": 0,
                      "candidate_bytes": 0} for split in ("train", "validation", "test")}
    for game, split in splits.items():
        shard = json.loads((args.out / "shards" / f"{game}.json").read_text())
        count = counts[split]
        count["games"] += 1
        count["candidate_bytes"] += shard["binary_bytes"]
        for row in shard["rows"]:
            count["examples"] += 1
            count["covered"] += row["target"] >= 0
            count["ambiguous"] += row["count"] > 1
            count["covered_ambiguous"] += row["target"] >= 0 and row["count"] > 1
    config["counts"] = counts
    write_json(args.out / "dataset.json", config)
    print(json.dumps({"counts": counts, "fingerprint": config["fingerprint"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
