"""Independent checks of shard offsets, causal histories, labels and audit parity."""
import argparse
import gzip
import json
from pathlib import Path

from .common import BOARD_CHARS, player_history, read_replay, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--replays", type=Path, required=True)
    ap.add_argument("--audit", type=Path)
    args = ap.parse_args()
    metadata = json.loads((args.data / "dataset.json").read_text())
    audited = {}
    if args.audit:
        for path in (args.audit / "traces").glob("*-17.jsonl.gz"):
            with gzip.open(path, "rt") as stream:
                rows = [json.loads(line) for line in stream]
            header = rows[0]
            for row in rows[1:-1]:
                if row["decision"]:
                    audited[header["game_id"], header["side"], row["ply"]] = row
    labels_checked = parity_checked = examples = 0
    for game in metadata["splits"]:
        path = args.replays / f"{game}.json.gz"
        if not path.exists():
            path = args.replays / f"{game}.json"
        replay = read_replay(path)
        shard = json.loads((args.data / "shards" / f"{game}.json").read_text())
        stop = min(metadata["max_plies"], len(replay["frames"]) - 1)
        if len(shard["rows"]) != stop or shard["fingerprint"] != metadata["fingerprint"]:
            raise ValueError("shard provenance/row count mismatch")
        for side in (0, 1):
            if shard["histories"][side] != player_history(replay, side, stop - 1):
                raise ValueError("causal history mismatch")
        with (args.data / "shards" / f"{game}.bin").open("rb") as binary:
            for row in shard["rows"]:
                if row["side"] != row["ply"] % 2 or not -1 <= row["target"] < row["count"]:
                    raise ValueError("invalid decision/target index")
                if (row["offset"] + row["count"]) * 64 > shard["binary_bytes"]:
                    raise ValueError("candidate offset is outside the shard")
                if row["target"] >= 0:
                    binary.seek((row["offset"] + row["target"]) * 64)
                    board = "".join(BOARD_CHARS[token] for token in binary.read(64))
                    if board != replay["frames"][row["ply"]]["board"]:
                        raise ValueError("numeric target does not match the replay board")
                    labels_checked += 1
                key = game, row["side"], row["ply"]
                if key in audited:
                    original = audited[key]
                    if (row["count"] != original["candidate_boards"]
                            or (row["target"] >= 0) != original["audit_present"]):
                        raise ValueError("candidate generation differs from the frozen audit")
                    parity_checked += 1
                examples += 1
    result = {"games": len(metadata["splits"]), "examples": examples,
              "numeric_labels_checked": labels_checked, "audit_prefix_checks": parity_checked,
              "passed": True, "dataset_fingerprint": metadata["fingerprint"]}
    write_json(args.data / "validation.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
