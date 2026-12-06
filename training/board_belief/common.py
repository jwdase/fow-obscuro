"""Replay validation and atomic, reproducible file helpers (standard library only)."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import re

BOARD_CHARS = "-PNBRQKpnbrqk"
OBS_CHARS = BOARD_CHARS + "?"
START = "RNBQKBNRPPPPPPPP" + "-" * 32 + "pppppppprnbqkbnr"
GAME_ID = re.compile(r"^[a-z0-9]{8}$")
MOVE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def write_json(path: Path, value) -> None:
    atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def read_replay(path: Path) -> dict:
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    replay = json.loads(raw)
    validate_replay(replay)
    return replay


def validate_replay(replay: dict) -> None:
    if not GAME_ID.fullmatch(replay.get("id", "")):
        raise ValueError("invalid replay ID")
    frames = replay.get("frames")
    if not isinstance(frames, list) or not 2 <= len(frames) <= 10001:
        raise ValueError("invalid frame count")
    if frames[0].get("board") != START:
        raise ValueError("only standard starting positions are supported")
    if replay.get("rulesVersion", "fow-v1") != "fow-v1":
        raise ValueError("unsupported rules version")
    for ply, frame in enumerate(frames):
        if frame.get("ply") != ply:
            raise ValueError("non-contiguous replay")
        for key, alphabet in (("board", BOARD_CHARS), ("white", OBS_CHARS), ("black", OBS_CHARS)):
            text = frame.get(key, "")
            if len(text) != 64 or set(text) - set(alphabet):
                raise ValueError(f"invalid {key} at ply {ply}")
        for side in ("white", "black"):
            if any(o != "?" and o != b for o, b in zip(frame[side], frame["board"])):
                raise ValueError("observation contradicts the board")
        if ply and not MOVE.fullmatch(frame.get("move") or ""):
            raise ValueError("invalid recorded move")


def player_history(replay: dict, side: int, end: int) -> list[dict]:
    """Only information available to this player through observation `end`."""
    key = ("white", "black")[side]
    return [{"observation": frame[key],
             "own_move": frame["move"] if ply and (ply - 1) % 2 == side else None}
            for ply, frame in enumerate(replay["frames"][:end + 1])]
