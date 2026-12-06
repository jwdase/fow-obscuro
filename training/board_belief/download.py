"""Rate-limited, resumable download of a bounded server replay sample."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

from .common import GAME_ID, atomic_bytes, validate_replay, write_json


class Client:
    def __init__(self, base: str, interval: float):
        self.base = base.rstrip("/")
        self.interval = interval
        self.last_request = 0.0

    def get(self, path: str) -> bytes:
        for attempt in range(5):
            time.sleep(max(0.0, self.interval - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            try:
                request = urllib.request.Request(self.base + path,
                                                 headers={"User-Agent": "fow-obscuro-belief-pilot/0.1"})
                with urllib.request.urlopen(request, timeout=30) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                    raise
                retry = error.headers.get("Retry-After", "")
                time.sleep(min(60.0, float(retry)) if retry.isdigit() else 2 ** attempt)
            except (urllib.error.URLError, TimeoutError):
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("request retry limit reached")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--min-plies", type=int, default=20)
    ap.add_argument("--interval", type=float, default=0.3)
    ap.add_argument("--server", default="https://6s890.lids.mit.edu")
    args = ap.parse_args()
    if args.games < 5 or args.interval < 0 or args.min_plies < 1:
        ap.error("need at least five games, a positive min-plies, and a nonnegative interval")
    manifest_path = args.out / "manifest.json"
    manifest = (json.loads(manifest_path.read_text()) if manifest_path.exists() else
                {"schema": 1, "server": args.server.rstrip("/"), "min_plies": args.min_plies,
                 "games": [], "next_cursor": None, "archive_started": False})
    if manifest["server"] != args.server.rstrip("/") or manifest["min_plies"] != args.min_plies:
        raise ValueError("existing manifest has different selection settings; choose another output directory")
    client = Client(args.server, args.interval)
    while len(manifest["games"]) < args.games:
        if manifest["archive_started"] and not manifest["next_cursor"]:
            raise RuntimeError("archive exhausted before the requested sample was collected")
        params = dict(limit=50, sort="played", order="desc")
        if manifest["next_cursor"]:
            params["cursor"] = manifest["next_cursor"]
        page = json.loads(client.get("/api/games?" + urllib.parse.urlencode(params)))
        seen = {game["id"] for game in manifest["games"]}
        for game in page["games"]:
            if (GAME_ID.fullmatch(game.get("id", "")) and game["id"] not in seen
                    and game.get("plies", 0) >= args.min_plies):
                manifest["games"].append(game)
                seen.add(game["id"])
        manifest["next_cursor"] = page.get("nextCursor")
        manifest["archive_started"] = True
        manifest["archive_summary"] = page.get("summary")
        write_json(manifest_path, manifest)
    # Keep the page's extra IDs in the manifest for reproducible later expansion.
    for game in manifest["games"][:args.games]:
        path = args.out / "raw" / f"{game['id']}.json.gz"
        raw = gzip.decompress(path.read_bytes()) if path.exists() else client.get(f"/api/games/{game['id']}")
        replay = json.loads(raw)
        validate_replay(replay)
        if replay["id"] != game["id"]:
            raise ValueError("server returned the wrong game")
        checksum = hashlib.sha256(raw).hexdigest()
        if game.get("sha256") and game["sha256"] != checksum:
            raise ValueError(f"cached replay checksum mismatch: {game['id']}")
        if not path.exists():
            atomic_bytes(path, gzip.compress(raw, mtime=0))
        game["sha256"] = checksum
        write_json(manifest_path, manifest)
        print(json.dumps({"game": game["id"], "plies": len(replay["frames"]) - 1,
                          "file": str(path)}), flush=True)


if __name__ == "__main__":
    main()
