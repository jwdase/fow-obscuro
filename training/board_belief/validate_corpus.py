"""Verify a mirrored corpus from raw bytes, exclusions and chronological splits."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from .common import validate_replay, write_json
from .diverse_download import actors, sequence_hash, timestamp


def validate(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    protocol, games = manifest["protocol"], manifest["games"]
    splits = json.loads((root / "splits.json").read_text())
    ids = {game["id"] for game in games}
    if len(games) != protocol["games"] or len(ids) != len(games) or set(splits) != ids:
        raise ValueError("manifest count, unique IDs or splits do not match")
    if {path.name.removesuffix(".json.gz") for path in (root / "raw").glob("*.json.gz")} != ids:
        raise ValueError("raw replay files do not match the manifest")
    excluded_ids, excluded_sequences = set(protocol["excluded_ids"]), set(protocol["excluded_sequences"])
    sequences, teams, known_pairs, dates = set(), set(), set(), {}
    unknown_versions = total_raw = total_compressed = 0
    for game in games:
        path = root / "raw" / f"{game['id']}.json.gz"
        compressed = path.read_bytes()
        raw = gzip.decompress(compressed)
        if hashlib.sha256(raw).hexdigest() != game["sha256"] or len(compressed) != game["compressed_bytes"]:
            raise ValueError(f"replay checksum/size mismatch: {game['id']}")
        replay = json.loads(raw)
        validate_replay(replay)
        sequence = sequence_hash(replay)
        if (replay["id"] != game["id"] or game["id"] in excluded_ids or sequence in excluded_sequences
                or sequence in sequences or sequence != game["sequence_sha256"]):
            raise ValueError("duplicate, previous-game contamination, or sequence mismatch")
        sequences.add(sequence)
        if len(replay["frames"]) - 1 != game["plies"]:
            raise ValueError("game-length metadata mismatch")
        for side in ("white", "black"):
            for key in (f"{side}PlayerId", f"{side}Version"):
                if key in replay and replay[key] != game.get(key):
                    raise ValueError("actor/version metadata mismatch")
        for player, version, _ in actors(game):
            teams.add(player)
            if version > 0:
                known_pairs.add((player, version))
            else:
                unknown_versions += 1
        dates[game["id"]] = timestamp(game)
        total_raw += len(raw)
        total_compressed += len(compressed)
    counts = Counter(splits.values())
    holdout = max(1, len(games) // 10)
    if counts != {"train": len(games) - 2 * holdout, "validation": holdout, "test": holdout}:
        raise ValueError("unexpected chronological split sizes")
    partitions = {name: [dates[game] for game, split in splits.items() if split == name] for name in counts}
    if max(partitions["train"]) > min(partitions["validation"]) or max(partitions["validation"]) > min(partitions["test"]):
        raise ValueError("time ordering is violated across partitions")
    return {"passed": True, "games": len(games), "unique_sequences": len(sequences),
            "previous_game_overlap": 0, "previous_sequence_overlap": 0,
            "distinct_teams": len(teams), "known_team_version_pairs": len(known_pairs),
            "unknown_version_appearances": unknown_versions, "splits": dict(counts),
            "raw_json_bytes": total_raw, "compressed_replay_bytes": total_compressed,
            "manifest_sha256": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    result = validate(args.root)
    write_json(args.root / "integrity.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
