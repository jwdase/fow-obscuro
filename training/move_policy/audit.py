"""Compare action preferences with a uniform observation-geometry baseline.

The action set uses only the current observation, like the policy. Castling
rights and exact en-passant history are unknown, so this is a plausible-move
superset, not an oracle or a replacement for the solver's legal-move generator.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

from training.board_belief.common import write_json
from .data import ACTIONS, ACTION_ID, SQUARES, load_rows


def plausible_actions(observation: str, side: int) -> list[int]:
    if len(observation) != 64 or side not in (0, 1):
        raise ValueError("invalid observation/side")
    own, enemy = ("PNBRQK", "pnbrqk") if side == 0 else ("pnbrqk", "PNBRQK")
    moves = set()

    def add(source, target):
        prefix = SQUARES[source] + SQUARES[target]
        if observation[source].lower() == "p" and target // 8 in (0, 7):
            moves.update(ACTION_ID[prefix + promotion] for promotion in "qrbn")
        else:
            moves.add(ACTION_ID[prefix])

    diagonal = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    straight = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    knight = [(1, 2), (2, 1), (1, -2), (2, -1), (-1, 2), (-2, 1), (-1, -2), (-2, -1)]
    for source, piece in enumerate(observation):
        if piece not in own:
            continue
        file, rank = source % 8, source // 8
        kind = piece.lower()
        if kind == "p":
            step = 1 if side == 0 else -1
            target_rank = rank + step
            if not 0 <= target_rank < 8:
                continue
            target = target_rank * 8 + file
            if observation[target] == "-":
                add(source, target)
                if rank == (1 if side == 0 else 6) and observation[source + 16 * step] == "-":
                    add(source, source + 16 * step)
            for df in (-1, 1):
                if not 0 <= file + df < 8:
                    continue
                target = target_rank * 8 + file + df
                ep = (rank == (4 if side == 0 else 3) and observation[target] == "-"
                      and observation[source + df] == ("p" if side == 0 else "P"))
                if observation[target] in enemy or ep:
                    add(source, target)
            continue
        directions = knight if kind == "n" else diagonal if kind == "b" else straight if kind == "r" else diagonal + straight
        for df, dr in directions:
            x, y = file + df, rank + dr
            while 0 <= x < 8 and 0 <= y < 8:
                target = y * 8 + x
                occupant = observation[target]
                if occupant == "?" or occupant in own:
                    break
                add(source, target)
                if occupant != "-" or kind in ("n", "k"):
                    break
                x, y = x + df, y + dr
        home = 0 if side == 0 else 56
        if kind == "k" and source == home + 4:
            rook = "R" if side == 0 else "r"
            for rook_file, dest, path in ((7, 6, (5, 6)), (0, 2, (1, 2, 3))):
                if observation[home + rook_file] == rook and all(observation[home + f] == "-" for f in path):
                    add(source, home + dest)
    return sorted(moves)


def summarize(records):
    covered = [r for r in records if r["covered"]]
    games = defaultdict(lambda: [0., 0])
    for row in covered:
        games[row["game_id"]][0] += row["nll"] - row["uniform_nll"]
        games[row["game_id"]][1] += 1
    rng = random.Random(20261208)
    values = list(games.values())
    samples = []
    for _ in range(2000):
        picked = [values[rng.randrange(len(values))] for _ in values]
        samples.append(sum(v[0] for v in picked) / sum(v[1] for v in picked))
    samples.sort()
    n = len(covered)
    return {"examples": len(records), "games": len({r["game_id"] for r in records}),
            "target_coverage": n / len(records), "mean_actions": sum(r["actions"] for r in records) / len(records),
            **{key: sum(r[key] for r in covered) / n for key in ("nll", "uniform_nll", "top1", "uniform_top1", "top5")},
            "game_bootstrap_nll_delta_95": [samples[49], samples[1949]]}


def main():
    import torch
    from .model import ObservationPolicy
    from .train import tensors
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    metadata = json.loads((args.data / "dataset.json").read_text())
    checkpoint = torch.load(args.run / "best.pt", map_location="cpu", weights_only=False)
    if checkpoint["protocol"]["dataset"] != metadata["fingerprint"] or checkpoint["actions"] != ACTIONS:
        raise ValueError("checkpoint/dataset mismatch")
    model = ObservationPolicy(**checkpoint["model_config"]).eval()
    model.load_state_dict(checkpoint["model"])
    rows = load_rows(args.data, "test")
    records = []
    with torch.no_grad():
        for start in range(0, len(rows), 256):
            batch = rows[start:start + 256]
            inputs = tensors(batch)
            logits = model(inputs["observation"], inputs["side"])
            for row, scores in zip(batch, logits):
                actions = plausible_actions(row["observation"], row["side"])
                record = {"game_id": row["game_id"], "ply": row["ply"], "expert": row["expert"],
                          "actions": len(actions), "covered": row["target"] in actions}
                if record["covered"]:
                    selected = scores[actions]
                    target = scores[row["target"]]
                    greater, tied = int((selected > target).sum()), int((selected == target).sum())
                    record.update(nll=float(selected.logsumexp(0) - target), uniform_nll=math.log(len(actions)),
                                  top1=1 / tied if greater == 0 else 0., uniform_top1=1 / len(actions),
                                  top5=min(1., max(0., (5 - greater) / tied)))
                records.append(record)
    result = {"note": "Both distributions restricted to observation-only plausible actions; castling/EP may be supersets.",
              "selected_epoch": checkpoint["epoch"],
              "all": summarize(records), "expert": summarize([r for r in records if r["expert"]]),
              "all_ply_ge_20": summarize([r for r in records if r["ply"] >= 20]),
              "expert_ply_ge_20": summarize([r for r in records if r["expert"] and r["ply"] >= 20])}
    write_json(args.run / "geometry_audit.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
