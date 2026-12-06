"""Balanced selection, correct version identity and frozen chronological holdouts."""
from collections import Counter
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.board_belief.common import START
from training.board_belief import diverse_download
from training.board_belief.diverse_download import Catalog, balanced_order, temporal_splits, version_targets


def game(index, team="a", version=1, month=10, day=1, plies=60):
    return {"id": f"g{index:07d}", "white": team, "black": "baseline.py", "whitePlayerId": team,
            "blackPlayerId": "baseline", "whiteVersion": version, "blackVersion": 1,
            "whiteStaff": False, "blackStaff": True, "plies": plies, "result": "1-0",
            "createdAt": f"2026-{month:02d}-{day:02d}T12:00:00+00:00"}


class DiverseSelection(unittest.TestCase):
    def test_primary_team_round_robin_and_prior_exclusion(self):
        games = [game(index + team * 100, chr(97 + team), version=1 + index % 3,
                      month=9 + index % 3, day=1 + index % 20, plies=20 + index * 8)
                 for team in range(3) for index in range(30)]
        selected = balanced_order(games, 17, 20, {"g0000000"})
        self.assertNotIn("g0000000", {row["id"] for row in selected})
        self.assertEqual(Counter(row["whitePlayerId"] for row in selected[:9]), {"a": 3, "b": 3, "c": 3})
        self.assertEqual(selected, balanced_order(list(reversed(games)), 17, 20, {"g0000000"}))
        self.assertEqual(len({row["id"] for row in selected}), len(selected))

    def test_version_targets_span_deployment_counter(self):
        self.assertEqual(version_targets(1), [1])
        targets = version_targets(66)
        self.assertEqual(targets[0], 1)
        self.assertEqual(targets[-1], 66)
        self.assertEqual(len(targets), 5)
        self.assertTrue(all(1 <= value <= 66 for value in version_targets(66, extra=True)))

    def test_version_filter_matches_the_requested_actor(self):
        good = game(1, version=7)
        wrong = game(2, version=3)
        wrong["blackVersion"] = 7  # Another player's version must not satisfy the target.
        with tempfile.TemporaryDirectory() as directory:
            catalog = Catalog(None, Path(directory))
            catalog.request = lambda path: {"games": [good, wrong]}
            catalog.page("a", "asc", "a", 7)
            self.assertEqual(set(catalog.games), {good["id"]})

    def test_chronological_holdouts_are_later_and_disjoint(self):
        games = [game(index, day=index + 1) for index in range(20)]
        splits = temporal_splits(list(reversed(games)))
        self.assertEqual(Counter(splits.values()), {"train": 16, "validation": 2, "test": 2})
        self.assertEqual(splits[games[-1]["id"]], "test")
        self.assertEqual(splits[games[0]["id"]], "train")
        self.assertEqual(len(splits), 20)

    def test_collection_resumes_without_requests_and_repairs_partial_receipt(self):
        # Transport fixtures exercise persistence, not chess dynamics (those are
        # tested through the real C++ bridge and actual server replay audits).
        moves = ["e2e4", "d2d4", "c2c4", "g1f3", "b1c3", "f2f4", "g2g3", "b2b3", "h2h4", "a2a4"]
        white = "RNBQKBNRPPPPPPPP" + "-" * 16 + "?" * 32
        black = "?" * 32 + "-" * 16 + "pppppppprnbqkbnr"
        def replay(meta, move):
            return {**meta, "frames": [
                {"ply": 0, "board": START, "white": white, "black": black, "move": None},
                {"ply": 1, "board": START, "white": white, "black": black, "move": move}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out, old = root / "out", root / "old"
            out.mkdir(); old.mkdir()
            previous = replay(game(9999999), "a2a3")
            (old / "g9999999.json.gz").write_bytes(gzip.compress(json.dumps(previous).encode()))
            selected = [game(index + 1, day=index + 1) for index in range(10)]
            raw = {row["id"]: json.dumps(replay(row, move)).encode() for row, move in zip(selected, moves)}
            (out / "selection.json.gz").write_bytes(gzip.compress(json.dumps(selected).encode()))
            requests = []
            class FakeClient:
                def __init__(self, *_):
                    pass
                def get(self, path):
                    requests.append(path)
                    return raw[path.rsplit("/", 1)[-1]]
            argv = ["collector", "--out", str(out), "--games", "10", "--min-plies", "1",
                    "--exclude-replays", str(old)]
            with patch.object(diverse_download, "Client", FakeClient), patch("sys.argv", argv), patch("builtins.print"):
                diverse_download.main()
                self.assertEqual(len(requests), 10)
                with (out / "receipts.jsonl").open("ab") as stream:
                    stream.write(b'{"interrupted":')
                diverse_download.main()
                self.assertEqual(len(requests), 10)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(len(manifest["games"]), 10)
            self.assertEqual(len(list((out / "raw").glob("*.json.gz"))), 10)
            self.assertNotIn(previous["id"], {row["id"] for row in manifest["games"]})
            self.assertTrue((out / "receipts.jsonl").read_bytes().endswith(b"\n"))
            from training.board_belief.validate_corpus import validate
            self.assertTrue(validate(out)["passed"])

    def test_missing_exclusion_corpus_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("sys.argv", ["collector", "--out", str(Path(directory) / "out"),
                                    "--games", "10", "--exclude-replays", str(Path(directory) / "missing")]):
                with self.assertRaisesRegex(ValueError, "previously inspected"):
                    diverse_download.main()


if __name__ == "__main__":
    unittest.main()
