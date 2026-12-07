"""Collect a bounded, team/version/time-balanced corpus of unique server games."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import urllib.error
import urllib.parse

from .common import GAME_ID, atomic_bytes, digest, read_replay, validate_replay, write_json
from .download import Client


def sequence_hash(replay: dict) -> str:
    return digest(" ".join(frame["move"] for frame in replay["frames"][1:]))


def timestamp(game: dict) -> datetime:
    return datetime.fromisoformat(game["createdAt"].replace("Z", "+00:00"))


def actors(game: dict):
    return [(game.get(f"{side}PlayerId") or f"legacy:{game[side]}",
             game.get(f"{side}Version") or 0, game.get(f"{side}Staff", False))
            for side in ("white", "black")]


def version_targets(maximum: int, extra: bool = False) -> list[int]:
    fractions = (0, .25, .5, .75, 1) if not extra else (.125, .375, .625, .875)
    return sorted({1 + round((max(1, maximum) - 1) * f) for f in fractions})


class Catalog:
    def __init__(self, client: Client, root: Path):
        self.client = client
        self.root = root
        self.games = {}
        self.queries = 0

    def request(self, path: str):
        cache = self.root / "requests" / f"{digest(path)}.json.gz"
        if cache.exists():
            raw = gzip.decompress(cache.read_bytes())
        else:
            raw = self.client.get(path)
            atomic_bytes(cache, gzip.compress(raw, mtime=0))
        self.queries += 1
        return json.loads(raw)

    def page(self, player: str, order: str, name: str | None = None, version: int | None = None):
        params = {"limit": 50, "sort": "played", "order": order, "player": player}
        if version is not None:
            # Same UI-supported suffix syntax as entering "Team Name v12".
            params.update(white=f"{name[:60]} v{version}", colors="any")
        data = self.request("/api/games?" + urllib.parse.urlencode(params))
        for game in data["games"]:
            if not GAME_ID.fullmatch(game.get("id", "")):
                continue
            matched = [actor for actor in actors(game) if actor[0] == player]
            if not matched or (version is not None and not any(actor[1] == version for actor in matched)):
                continue
            self.games[game["id"]] = game
        print(json.dumps({"catalog_queries": self.queries, "catalog_games": len(self.games),
                          "player": player, "version": version, "order": order}), flush=True)


def balanced_order(games: list[dict], seed: int, min_plies: int, excluded: set[str]) -> list[dict]:
    """Round robin primary team, then version, then week/length strata."""
    eligible = [game for game in games if game["id"] not in excluded and game.get("plies", 0) >= min_plies]
    population = Counter(actor[0] for game in eligible for actor in actors(game) if not actor[2])
    buckets = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for game in eligible:
        choices = [actor for actor in actors(game) if not actor[2]] or actors(game)
        primary = min(choices, key=lambda actor: (population[actor[0]], digest(f"{seed}:{game['id']}:{actor[0]}")))
        year, week, _ = timestamp(game).isocalendar()
        plies = game["plies"]
        length = 0 if plies < 40 else 1 if plies < 80 else 2 if plies < 160 else 3
        buckets[primary[0]][primary[1]][(year, week, length)].append(game)
    for versions in buckets.values():
        for strata in versions.values():
            for key, values in strata.items():
                values.sort(key=lambda game: digest(f"{seed}:{game['id']}"), reverse=True)
    draws = Counter()
    ordered = []
    staff_only = []
    while buckets:
        for team in sorted(list(buckets), key=lambda value: (draws[("team", value)], digest(f"{seed}:{value}"))):
            versions = buckets[team]
            version = min(versions, key=lambda v: (draws[("version", team, v)], digest(f"{seed}:{team}:{v}")))
            strata = versions[version]
            key = min(strata, key=lambda k: (draws[("stratum", team, version, k)], digest(f"{seed}:{team}:{version}:{k}")))
            game = strata[key].pop()
            (staff_only if all(actor[2] for actor in actors(game)) else ordered).append(game)
            draws[("team", team)] += 1
            draws[("version", team, version)] += 1
            draws[("stratum", team, version, key)] += 1
            if not strata[key]:
                del strata[key]
            if not strata:
                del versions[version]
            if not versions:
                del buckets[team]
    # Staff-only reference-vs-reference matches are a reserve, not the main corpus.
    return ordered + staff_only


def temporal_splits(games: list[dict]) -> dict[str, str]:
    ordered = sorted(games, key=lambda game: (timestamp(game), game["id"]))
    holdout = max(1, len(ordered) // 10)
    return {game["id"]: ("test" if index >= len(ordered) - holdout else
                         "validation" if index >= len(ordered) - 2 * holdout else "train")
            for index, game in enumerate(ordered)}


def summary(games: list[dict], splits: dict[str, str], excluded_count: int) -> dict:
    pairs, teams, weeks, lengths, outcomes = Counter(), Counter(), Counter(), Counter(), Counter()
    for game in games:
        for team, version, _ in actors(game):
            pairs[f"{team}/v{version}"] += 1
            teams[team] += 1
        year, week, _ = timestamp(game).isocalendar()
        weeks[f"{year}-W{week:02}"] += 1
        plies = game["plies"]
        lengths["20-39" if plies < 40 else "40-79" if plies < 80 else "80-159" if plies < 160 else "160+"] += 1
        outcomes[game["result"]] += 1
    dates = [game["createdAt"] for game in sorted(games, key=timestamp)]
    return {"games": len(games), "distinct_teams": len(teams), "distinct_team_versions": len(pairs),
            "dates": {"earliest": dates[0], "latest": dates[-1]}, "week_counts": dict(sorted(weeks.items())),
            "team_counts": dict(teams), "team_version_counts": dict(pairs), "length_bins": dict(lengths),
            "median_plies": statistics.median(game["plies"] for game in games),
            "max_plies": max(game["plies"] for game in games), "outcomes": dict(outcomes),
            "splits": {name: {"games": sum(value == name for value in splits.values()),
                               "earliest": min(game["createdAt"] for game in games if splits[game["id"]] == name),
                               "latest": max(game["createdAt"] for game in games if splits[game["id"]] == name)}
                       for name in ("train", "validation", "test")},
            "unique_sequences": len({game["sequence_sha256"] for game in games}),
            "excluded_previous_games": excluded_count,
            "compressed_replay_bytes": sum(game["compressed_bytes"] for game in games)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--min-plies", type=int, default=20)
    ap.add_argument("--interval", type=float, default=.3)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--server", default="https://6s890.lids.mit.edu")
    ap.add_argument("--exclude-replays", type=Path, required=True)
    args = ap.parse_args()
    if args.games < 10 or args.min_plies < 1 or args.interval < .1:
        ap.error("invalid collection size or rate limit")
    args.out.mkdir(parents=True, exist_ok=True)
    old_paths = sorted(args.exclude_replays.glob("*.json.gz"))
    if not old_paths:
        raise ValueError("exclude-replays must contain the previously inspected replay files")
    old = [read_replay(path) for path in old_paths]
    excluded_ids = {game["id"] for game in old}
    excluded_sequences = {sequence_hash(game) for game in old}
    protocol = {"schema": 1, "games": args.games, "min_plies": args.min_plies, "seed": args.seed,
                "server": args.server, "excluded_ids": sorted(excluded_ids),
                "excluded_sequences": sorted(excluded_sequences)}
    protocol_path = args.out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("output directory belongs to a different collection protocol")
    write_json(protocol_path, protocol)
    client = Client(args.server, args.interval)
    catalog = Catalog(client, args.out / "catalog")
    selection_path = args.out / "selection.json.gz"
    if selection_path.exists():
        ordered = json.loads(gzip.decompress(selection_path.read_bytes()))
    else:
        leaderboard = catalog.request("/api/leaderboard")
        players = sorted([player for player in leaderboard["players"] if player.get("games", 0) > 0],
                         key=lambda player: player["id"])
        for player in players:
            for order in ("asc", "desc"):
                catalog.page(player["id"], order)
        for extra in (False, True):
            if extra and len([g for g in catalog.games.values() if g.get("plies", 0) >= args.min_plies]) >= args.games * 3:
                break
            for player in players:
                seen = [(game, actor) for game in catalog.games.values() for actor in actors(game) if actor[0] == player["id"]]
                maximum = max([player.get("activeVersion") or 1] + [actor[1] for _, actor in seen])
                aliases = [player["name"]]
                if seen:
                    earliest = min(seen, key=lambda item: timestamp(item[0]))[0]
                    side = "white" if (earliest.get("whitePlayerId") or f"legacy:{earliest['white']}") == player["id"] else "black"
                    if earliest[side] not in aliases:
                        aliases.append(earliest[side])
                for version in version_targets(maximum, extra):
                    for name in aliases[:2]:
                        for order in ("asc", "desc"):
                            catalog.page(player["id"], order, name, version)
        ordered = balanced_order(list(catalog.games.values()), args.seed, args.min_plies, excluded_ids)
        if len(ordered) < args.games:
            raise RuntimeError(f"catalog has only {len(ordered)} eligible fresh games")
        atomic_bytes(selection_path, gzip.compress(json.dumps(ordered).encode(), mtime=0))
    receipts_path = args.out / "receipts.jsonl"
    receipt_bytes = receipts_path.read_bytes() if receipts_path.exists() else b""
    if receipt_bytes and not receipt_bytes.endswith(b"\n"):
        # An interrupted final append is not a completed receipt. Atomic raw files
        # are recovered when that selected ID is visited again.
        receipt_bytes = receipt_bytes[:receipt_bytes.rfind(b"\n") + 1]
        atomic_bytes(receipts_path, receipt_bytes)
    receipts = [json.loads(line) for line in receipt_bytes.splitlines()]
    attempted = {row["id"] for row in receipts}
    accepted = [row["game"] for row in receipts if row["status"] == "accepted"]
    for game in accepted:
        path = args.out / "raw" / f"{game['id']}.json.gz"
        if not path.exists():
            raw = client.get(f"/api/games/{game['id']}")
            if hashlib.sha256(raw).hexdigest() != game["sha256"]:
                raise ValueError("previously accepted replay has changed")
            atomic_bytes(path, gzip.compress(raw, mtime=0))
        elif hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest() != game["sha256"]:
            raise ValueError("accepted replay checksum mismatch")
    sequences = excluded_sequences | {game["sequence_sha256"] for game in accepted}
    with receipts_path.open("a") as receipts_file:
        for candidate in ordered:
            if len(accepted) >= args.games:
                break
            game_id = candidate["id"]
            if game_id in attempted:
                continue
            path = args.out / "raw" / f"{game_id}.json.gz"
            try:
                raw = gzip.decompress(path.read_bytes()) if path.exists() else client.get(f"/api/games/{game_id}")
                replay = json.loads(raw)
                validate_replay(replay)
                if replay["id"] != game_id or len(replay["frames"]) - 1 < args.min_plies:
                    raise ValueError("wrong replay ID or too short")
                seq = sequence_hash(replay)
                if seq in sequences:
                    receipt = {"id": game_id, "status": "duplicate_sequence"}
                else:
                    compressed = gzip.compress(raw, mtime=0)
                    atomic_bytes(path, compressed)
                    game = {**candidate, **{key: value for key, value in replay.items() if key != "frames"},
                            "plies": len(replay["frames"]) - 1, "sha256": hashlib.sha256(raw).hexdigest(),
                            "sequence_sha256": seq, "compressed_bytes": len(compressed)}
                    accepted.append(game)
                    sequences.add(seq)
                    receipt = {"id": game_id, "status": "accepted", "game": game}
            except ValueError as error:
                receipt = {"id": game_id, "status": "invalid_replay", "error": str(error)}
            except urllib.error.HTTPError as error:
                if error.code not in (404, 410):
                    raise
                receipt = {"id": game_id, "status": "unavailable", "http": error.code}
            receipts_file.write(json.dumps(receipt) + "\n")
            receipts_file.flush()
            attempted.add(game_id)
            if len(attempted) % 25 == 0:
                progress = {"accepted": len(accepted), "attempted": len(attempted), "target": args.games}
                write_json(args.out / "progress.json", progress)
                print(json.dumps(progress), flush=True)
    if len(accepted) != args.games:
        raise RuntimeError(f"catalog exhausted with only {len(accepted)} accepted unique games")
    write_json(args.out / "progress.json", {"accepted": len(accepted), "attempted": len(attempted),
                                            "target": args.games, "completed": True})
    splits = temporal_splits(accepted)
    result = summary(accepted, splits, len(excluded_ids))
    if result["unique_sequences"] != args.games or excluded_ids & {game["id"] for game in accepted}:
        raise ValueError("duplicate or previous-game contamination")
    write_json(args.out / "manifest.json", {"protocol": protocol, "games": accepted})
    write_json(args.out / "splits.json", splits)
    write_json(args.out / "summary.json", result)
    lines = ["# Diverse replay corpus", "", f"{result['games']:,} unique games; {result['distinct_teams']} teams; "
             f"{result['distinct_team_versions']} team/version pairs.", "",
             f"Dates: {result['dates']['earliest']} through {result['dates']['latest']}.", "",
             f"Median length: {result['median_plies']} plies; longest: {result['max_plies']} plies.", "",
             "Selection balances primary teams, sampled deployed-version numbers, week and game-length strata. "
             "The queried catalog is a bounded sample, not a census or uniform sample of the whole archive. "
             "Current ratings are not assigned retroactively to old versions.", "",
             "Earlier inspected games and identical complete move sequences are excluded. "
             "Chronological split: oldest 80% train, next 10% validation, newest 10% test. "
             "The holdouts have not been used for model evaluation.", "",
             "Raw replays and metadata only: no expanded tracker candidates or training have been run on this corpus.", ""]
    atomic_bytes(args.out / "REPORT.md", "\n".join(lines).encode())
    print(json.dumps({key: value for key, value in result.items() if key not in ("team_counts", "team_version_counts")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
