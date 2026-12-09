"""Verify native inference against selected PyTorch checkpoints over real histories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

import torch

from training.board_belief.common import player_history, read_replay, write_json
from training.board_belief.model import BoardRanker, encode_board, encode_history
from training.move_policy.model import ObservationPolicy, TOKENS
from training.move_policy.data import ACTIONS, ACTION_ID


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--board", type=Path, required=True)
    ap.add_argument("--action", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--replays", type=Path, required=True)
    ap.add_argument("--probe", type=Path, default=Path("build/prior_probe"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    bc = torch.load(args.board, map_location="cpu", weights_only=False)
    ac = torch.load(args.action, map_location="cpu", weights_only=False)
    bm, am = BoardRanker(**bc["model_config"]).eval(), ObservationPolicy(**ac["model_config"]).eval()
    bm.load_state_dict(bc["model"]); am.load_state_dict(ac["model"])
    commands, expected = [], []
    for path in sorted(args.replays.glob("*.json.gz"))[:3]:
        game = read_replay(path)
        for side in (0, 1):
            commands.append(f"reset {side}"); expected.append(("reset", None))
            history = player_history(game, side, min(80, len(game["frames"]) - 1))
            for ply, step in enumerate(history):
                commands.append(f"observe {step['observation']} {step['own_move'] or '-'}")
                encoded = torch.tensor([encode_history(history[:ply + 1])])
                with torch.no_grad():
                    query = bm.encode(encoded, torch.tensor([ply + 1]), torch.tensor([side]))
                expected.append(("query", query[0].tolist()))
                if ply in (0, 1, 5, 15, 40, 80) or ply == len(history) - 1:
                    for board in (game["frames"][ply]["board"], game["frames"][0]["board"]):
                        commands.append(f"board {board}")
                        with torch.no_grad(): value = float(bm.score(query, torch.tensor([[encode_board(board)]]))[0, 0])
                        expected.append(("board", [value]))
                    # Include both promotion colors and all underpromotions, regardless
                    # of legality: parity tests the complete head indexing, not play.
                    moves = ["e2e4", "e7e5", "e1g1", "e8c8", "a7a8q", "a7b8n", "h2g1r", "b2a1b"]
                    commands.append(f"policy {side} {step['observation']} " + " ".join(moves))
                    with torch.no_grad(): logits = am(torch.tensor([[TOKENS[c] for c in step['observation']]]), torch.tensor([side]))[0]
                    expected.append(("policy", [float(logits[ACTION_ID[m]]) for m in moves]))
            commands.append("sampling"); expected.append(("sampling", None))
    started = time.monotonic()
    result = subprocess.run([str(args.probe.resolve()), str(args.models / "board.fowmodel"), str(args.models / "action.fowmodel")],
                            input="\n".join(commands) + "\n", text=True, capture_output=True, timeout=60, check=True)
    lines = result.stdout.splitlines()
    if len(lines) != len(expected): raise ValueError("native probe output length mismatch")
    errors = {name: 0.0 for name in ("query", "board", "policy")}
    for line, (kind, values) in zip(lines, expected):
        if values is None:
            if line != ("ok" if kind == "reset" else "sampling ok"): raise ValueError(line)
            continue
        actual = [float(v) for v in line.split()[1:]]
        if len(actual) != len(values): raise ValueError("native output shape mismatch")
        error = max(abs(a - b) for a, b in zip(actual, values))
        errors[kind] = max(errors[kind], error)
        torch.testing.assert_close(torch.tensor(actual), torch.tensor(values), rtol=5e-4, atol=5e-4)
    # Serialized bytes must also detect corruption and reject the other model kind.
    corrupt = args.models / "corrupt-test.fowmodel"
    try:
        payload = bytearray((args.models / "board.fowmodel").read_bytes()); payload[-10] ^= 1; corrupt.write_bytes(payload)
        for board, action in ((corrupt, args.models / "action.fowmodel"), (args.models / "action.fowmodel", args.models / "board.fowmodel")):
            bad = subprocess.run([str(args.probe.resolve()), str(board), str(action)], capture_output=True)
            if bad.returncode == 0: raise ValueError("invalid model accepted")
    finally:
        corrupt.unlink(missing_ok=True)
    output = {"passed": True, "commands": len(commands), "max_absolute_errors": errors,
              "native_seconds": time.monotonic() - started, "histories": 6,
              "checks": ["causal incremental GRU", "both player colors", "board scores", "action/promotion indexing",
                         "sampling deadline", "board-state variants", "uniform floor", "corrupt/wrong-type rejection"]}
    write_json(args.models / "parity.json", output)
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
