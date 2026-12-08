"""Frozen, causal move examples and training-only demonstrator selection."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

from training.board_belief.common import OBS_CHARS, atomic_bytes, digest, read_replay, write_json

SQUARES = [f"{file}{rank}" for rank in "12345678" for file in "abcdefgh"]
# Ordinary moves plus all geometrically possible promotions, including underpromotions.
ACTIONS = [a + b for a in SQUARES for b in SQUARES if a != b]
ACTIONS += [SQUARES[a] + SQUARES[b] + promotion
            for a in range(64) for b in range(64)
            if (a // 8, b // 8) in ((6, 7), (1, 0)) and abs(a % 8 - b % 8) <= 1
            for promotion in "qrbn"]
ACTION_ID = {move: index for index, move in enumerate(ACTIONS)}
VOCAB_HASH = digest("\n".join(ACTIONS))


def actor(game: dict, side: int) -> str:
    color = ("white", "black")[side]
    return json.dumps([game[color + "PlayerId"], game[color + "Version"]], separators=(",", ":"))


def select_experts(games: list[dict], splits: dict, fraction: float, min_games: int,
                   regularization: float = 2.0) -> dict:
    """L2-regularized Bradley-Terry strength fitted exclusively to training results.

    Treat team/version pairs as distinct actors. Draws are half points. Shrink
    sparse records toward zero; eligibility additionally requires min_games.
    These are corpus-relative estimates, not server Elo or a guarantee of skill.
    """
    if not 0 < fraction <= 1 or min_games < 1 or regularization <= 0:
        raise ValueError("invalid expert selection settings")
    matches, names, counts = [], {}, Counter()
    for game in games:
        if splits[game["id"]] != "train":
            continue
        a, b = actor(game, 0), actor(game, 1)
        names[a], names[b] = game["white"], game["black"]
        if a == b:
            continue
        result = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[game["result"]]
        matches.append((a, b, result))
        counts.update((a, b))
    scores = {name: 0.0 for name in counts}
    for _ in range(300):
        gradient = {k: regularization * value for k, value in scores.items()}
        curvature = {k: regularization for k in scores}
        for a, b, target in matches:
            probability = 1 / (1 + math.exp(scores[b] - scores[a]))
            error = probability - target
            gradient[a] += error
            gradient[b] -= error
            curvature[a] += probability * (1 - probability)
            curvature[b] += probability * (1 - probability)
        changes = {k: 0.5 * gradient[k] / curvature[k] for k in scores}
        for k in scores:
            scores[k] -= changes[k]
        if max(map(abs, changes.values()), default=0) < 1e-10:
            break
    eligible = sorted((k for k in scores if counts[k] >= min_games), key=lambda k: (-scores[k], k))
    if not eligible:
        raise ValueError("no demonstrator versions have enough training matches")
    selected = eligible[:max(1, math.ceil(len(eligible) * fraction))]
    return {"method": "training-only regularized Bradley-Terry", "fraction": fraction,
            "min_games": min_games, "regularization": regularization, "selected": selected,
            "training_matches": len(matches), "eligible_versions": len(eligible),
            "actors": {k: {"name": names[k], "score": scores[k], "games": counts[k]} for k in sorted(scores)}}


def examples(replay: dict, selected: set[str]):
    for ply, frame in enumerate(replay["frames"][:-1]):
        side = ply % 2
        observation = frame[("white", "black")[side]]
        move = replay["frames"][ply + 1]["move"]
        if move not in ACTION_ID:
            raise ValueError(f"move outside fixed vocabulary: {move}")
        if len(observation) != 64 or set(observation) - set(OBS_CHARS):
            raise ValueError("invalid observation")
        origin = SQUARES.index(move[:2])
        if observation[origin] not in ("PNBRQK", "pnbrqk")[side]:
            raise ValueError("move origin is not a visible own piece")
        # Only observation and side are network inputs. IDs and expert flags are
        # bookkeeping; next move is the target. No full board or legal-move mask.
        yield {"game_id": replay["id"], "ply": ply, "side": side, "observation": observation,
               "target": ACTION_ID[move], "expert": actor(replay, side) in selected}


def load_rows(root: Path, split: str):
    with gzip.open(root / f"{split}.jsonl.gz", "rt") as stream:
        return [json.loads(line) for line in stream]


def validate(root: Path, corpus: Path):
    metadata = json.loads((root / "dataset.json").read_text())
    selected = set(metadata["experts"]["selected"])
    manifest = json.loads((corpus / "manifest.json").read_text())
    if hashlib.sha256((corpus / "manifest.json").read_bytes()).hexdigest() != metadata["config"]["manifest_sha256"]:
        raise ValueError("corpus manifest changed")
    splits = json.loads((corpus / "splits.json").read_text())
    if splits != metadata["config"]["splits"]:
        raise ValueError("frozen split mismatch")
    if select_experts(manifest["games"], splits, metadata["config"]["expert_fraction"],
                      metadata["config"]["min_games"]) != metadata["experts"]:
        raise ValueError("expert selection differs from the frozen training results")
    by_id = {g["id"]: g for g in manifest["games"]}
    checked = 0
    for split in ("train", "validation", "test"):
        path = root / f"{split}.jsonl.gz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["files"][path.name]:
            raise ValueError("policy examples checksum mismatch")
        actual = iter(load_rows(root, split))
        for game in sorted(k for k, s in splits.items() if s == split):
            raw = gzip.decompress((corpus / "raw" / f"{game}.json.gz").read_bytes())
            if hashlib.sha256(raw).hexdigest() != by_id[game]["sha256"]:
                raise ValueError("raw replay checksum mismatch")
            for expected in examples(json.loads(raw), selected):
                if next(actual, None) != expected:
                    raise ValueError("observation/action alignment or split mismatch")
                checked += 1
        if next(actual, None) is not None:
            raise ValueError("extra policy examples")
    result = {"passed": True, "examples_checked": checked, "fingerprint": metadata["fingerprint"]}
    write_json(root / "validation.json", result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expert-fraction", type=float, default=0.25)
    ap.add_argument("--min-games", type=int, default=5)
    args = ap.parse_args()
    manifest = json.loads((args.corpus / "manifest.json").read_text())
    splits = json.loads((args.corpus / "splits.json").read_text())
    games = manifest["games"]
    if len(splits) != len(games) or set(splits) != {g["id"] for g in games}:
        raise ValueError("frozen split does not match corpus")
    groups = {}
    for game in games:
        groups.setdefault(game["sequence_sha256"], set()).add(splits[game["id"]])
    if any(len(s) != 1 for s in groups.values()):
        raise ValueError("duplicate move sequences cross splits")
    experts = select_experts(games, splits, args.expert_fraction, args.min_games)
    config = {"schema": 1, "input": "current-observation-and-side", "vocab_sha256": VOCAB_HASH,
              "manifest_sha256": hashlib.sha256((args.corpus / "manifest.json").read_bytes()).hexdigest(),
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "splits": splits, "expert_fraction": args.expert_fraction, "min_games": args.min_games}
    fingerprint = digest(json.dumps(config, sort_keys=True))
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "dataset.json").exists():
        existing = json.loads((args.out / "dataset.json").read_text())
        if existing["fingerprint"] != fingerprint:
            raise ValueError("output already belongs to another policy dataset")
        print(json.dumps(validate(args.out, args.corpus)), flush=True)
        return
    selected = set(experts["selected"])
    rows = {s: [] for s in ("train", "validation", "test")}
    for game in sorted(games, key=lambda g: g["id"]):
        replay = read_replay(args.corpus / "raw" / f"{game['id']}.json.gz")
        for side in (0, 1):
            if actor(replay, side) != actor(game, side):
                raise ValueError("actor/version identity differs from manifest")
        rows[splits[game["id"]]].extend(examples(replay, selected))
    counts, files = {}, {}
    for split, values in rows.items():
        expert_rows = [r for r in values if r["expert"]]
        counts[split] = {"games": len({r["game_id"] for r in values}), "examples": len(values),
                         "expert_games": len({r["game_id"] for r in expert_rows}), "expert_examples": len(expert_rows)}
        if len({r["game_id"] for r in expert_rows}) < 5:
            raise ValueError("fewer than five expert games in a partition")
        path = args.out / f"{split}.jsonl.gz"
        payload = gzip.compress("".join(json.dumps(r) + "\n" for r in values).encode(), mtime=0)
        atomic_bytes(path, payload)
        files[path.name] = hashlib.sha256(payload).hexdigest()
    frequencies = Counter(r["target"] for r in rows["train"] if r["expert"])
    write_json(args.out / "dataset.json", {"config": config, "fingerprint": fingerprint,
               "experts": experts, "counts": counts, "files": files, "actions": ACTIONS,
               "training_action_counts": [frequencies[i] for i in range(len(ACTIONS))]})
    print(json.dumps({"counts": counts, "selected_versions": len(selected),
                      "validation": validate(args.out, args.corpus)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
