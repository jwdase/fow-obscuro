"""Causal inputs, correct target alignment, actual C++ bridge, and split isolation."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import unittest

from training.board_belief.common import START, player_history, validate_replay
from training.board_belief.prepare import split_games


WHITE_START = "RNBQKBNRPPPPPPPP" + "-" * 16 + "?" * 32
BLACK_START = "?" * 32 + "-" * 16 + "pppppppprnbqkbnr"


def replay_fixture():
    # Enough fields to test history projection; no hidden move may enter its output.
    return {"id": "test0001", "frames": [
        {"ply": 0, "board": START, "white": WHITE_START, "black": BLACK_START, "move": None},
        {"ply": 1, "board": START, "white": WHITE_START, "black": BLACK_START, "move": "e2e4"},
        {"ply": 2, "board": START, "white": WHITE_START, "black": BLACK_START, "move": "e7e5"},
        {"ply": 3, "board": START, "white": WHITE_START, "black": BLACK_START, "move": "g1f3"},
    ]}


class Histories(unittest.TestCase):
    def test_player_sees_only_own_moves_and_own_observations(self):
        replay = replay_fixture()
        white = player_history(replay, 0, 2)
        black = player_history(replay, 1, 2)
        self.assertEqual([s["own_move"] for s in white], [None, "e2e4", None])
        self.assertEqual([s["own_move"] for s in black], [None, None, "e7e5"])
        self.assertTrue(all(s["observation"] == WHITE_START for s in white))
        self.assertTrue(all(s["observation"] == BLACK_START for s in black))

    def test_future_truth_and_opponent_view_do_not_affect_inputs(self):
        replay = replay_fixture()
        before = player_history(replay, 0, 1)
        modified = deepcopy(replay)
        for frame in modified["frames"]:
            frame["board"] = "-" * 64
            frame["black"] = "?" * 64
        modified["frames"][2]["white"] = "?" * 64
        modified["frames"][2]["move"] = "d7d5"
        modified["frames"][3]["move"] = "b1c3"
        self.assertEqual(before, player_history(modified, 0, 1))

    def test_split_is_deterministic_and_whole_game(self):
        ids = [f"game{i:04d}" for i in range(16)]
        a = split_games(ids, 17)
        self.assertEqual(a, split_games(list(reversed(ids)), 17))
        self.assertEqual(set(a.values()), {"train", "validation", "test"})
        self.assertEqual(len(a), len(ids))
        with self.assertRaises(ValueError):
            split_games(ids + ids[:1], 17)

    def test_validation_rejects_inconsistent_observation(self):
        replay = replay_fixture()
        validate_replay(replay)
        replay["frames"][1]["white"] = "-" * 64
        with self.assertRaises(ValueError):
            validate_replay(replay)


class TrackerBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = Path(os.environ.get("BELIEF_CANDIDATES", "build/belief_candidates")).resolve()
        if not cls.binary.exists():
            raise unittest.SkipTest("build the C++ candidate bridge first")

    def run_bridge(self, side, protocol):
        return subprocess.run([str(self.binary), side, "2048", "17"], input=protocol,
                              capture_output=True, text=True)

    def test_initial_position_and_hidden_opponent_branching(self):
        # Black after White's hidden a2a3: White's move has not changed Black's view.
        result = self.run_bridge("black", f"{BLACK_START} - 0\n{BLACK_START} - 1\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        output = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertGreater(len(output[1]["boards"]), 1)
        board = list(START)
        board[8], board[16] = "-", "P"
        self.assertIn("".join(board), output[1]["boards"])
        self.assertTrue(all(len(b) == 64 for b in output[1]["boards"]))

    def test_rejects_opponent_move_in_input(self):
        result = self.run_bridge("black", f"{BLACK_START} - 0\n{BLACK_START} a2a3 1\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("opponent move", result.stderr)

    def test_initial_white_board(self):
        result = self.run_bridge("white", f"{WHITE_START} - 1\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["boards"], [START])


if __name__ == "__main__":
    unittest.main()
