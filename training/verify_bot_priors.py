"""Short referee games exercising default, board, action and combined native modes.

These are integration checks with a short search budget, not an Elo experiment.
Run through Slurm using the isolated referee environment.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import zipfile

from training.board_belief.common import write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bot", type=Path, default=Path("bot/fow_bot"))
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.out.mkdir(parents=True, exist_ok=True)
    base = [str(args.bot.resolve()), "--eval", "material", "--budget", "0.08", "--mem-mb", "192",
            "--node-cap", "12000", "--min-infoset", "32", "--max-depth", "4", "--seed", "17"]
    board = ["--belief-model", str((args.models / "board.fowmodel").resolve())]
    action = ["--action-model", str((args.models / "action.fowmodel").resolve())]
    modes = {"default": [], "board": board, "action": action, "both": board + action}
    results = []
    started = time.monotonic()
    # Each mode plays as both colors against exactly the same prior-disabled bot.
    # Referee owns all hidden boards; only its FoW protocol reaches the bots.
    for mode, flags in modes.items():
        for color in ("white", "black"):
            game = f"{mode}-{color}"
            ours, opponent = shlex.join(base + flags), shlex.join(base + ["--seed", "31"])
            white, black = (ours, opponent) if color == "white" else (opponent, ours)
            output = args.out / f"{game}.json"
            result = subprocess.run([sys.executable, str(root / "referee/referee.py"), "--trusted-local",
                "--white", white, "--black", black, "--base-time", "30", "--increment", "0.1",
                "--max-plies", "160", "--output", str(output)], cwd=root, capture_output=True, text=True, timeout=90)
            (args.out / f"{game}.stdout").write_text(result.stdout)
            (args.out / f"{game}.stderr").write_text(result.stderr)
            if result.returncode or not output.exists(): raise ValueError(f"referee failed: {game}: {result.stderr[-1000:]}")
            replay = json.loads(output.read_text())
            reason = replay["reason"]
            if replay["result"] == "*" or any(word in reason.lower() for word in ("startup", "invalid", "illegal", "clock", "time", "output", "exited", "infrastructure")):
                raise ValueError(f"protocol/game failure: {game}: {reason}")
            results.append({"mode": mode, "color": color, "result": replay["result"], "reason": reason,
                            "plies": len(replay["frames"]) - 1})
            print(json.dumps(results[-1]), flush=True)
    # Also check the actual deployable archive, including its auto-enabled entry point.
    package = args.out / "fow-priors.zip"
    subprocess.run([sys.executable, "scripts/package.py", "--belief-model", str(args.models / "board.fowmodel"),
                    "--action-model", str(args.models / "action.fowmodel"), "--out", str(package)], cwd=root, check=True)
    with zipfile.ZipFile(package) as archive:
        assert {"models/board.fowmodel", "models/action.fowmodel"} <= set(archive.namelist())
        entry = archive.read("run.sh").decode()
        assert "--belief-model models/board.fowmodel" in entry and "--action-model models/action.fowmodel" in entry
        assert archive.read("models/board.fowmodel") == (args.models / "board.fowmodel").read_bytes()
    report = {"passed": True, "note": "short-budget protocol smoke games, no Elo claim", "games": results,
              "seconds": time.monotonic() - started, "package": str(package)}
    write_json(args.out / "integration.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
