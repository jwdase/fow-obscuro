"""Audit labels cannot change candidates; compact accounting matches real output."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from training.board_belief.audit import array_bytes, phase, quantiles
from training.board_belief.common import START

BLACK_START = "?" * 32 + "-" * 16 + "pppppppprnbqkbnr"


class Accounting(unittest.TestCase):
    def test_candidate_json_size_including_empty_and_singleton(self):
        for count in (0, 1, 2, 100):
            actual = len(json.dumps([START] * count, separators=(",", ":")).encode())
            self.assertEqual(actual, array_bytes(count))

    def test_phase_boundaries(self):
        self.assertEqual([phase(p) for p in (0, 39, 40, 79, 80, 119, 120, 999)],
                         ["0-39", "0-39", "40-79", "40-79", "80-119", "80-119", "120+", "120+"])

    def test_percentiles_include_full_tail(self):
        stats = quantiles([0.0, 1.0, 2.0, 100.0])
        self.assertEqual(stats["max"], 100.0)
        self.assertEqual(stats["median"], 1.5)
        self.assertGreater(stats["p95"], 80.0)


class AuditObserver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = Path(os.environ.get("BELIEF_CANDIDATES", "build/belief_candidates")).resolve()
        if not cls.binary.exists():
            raise unittest.SkipTest("build the candidate bridge first")

    def invoke(self, labels, mode):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.txt"
            path.write_text("\n".join(labels) + "\n")
            process = subprocess.run([str(self.binary), "black", "2048", "17", "--audit-labels", str(path)],
                                     input=f"{BLACK_START} - {mode}\n{BLACK_START} - {mode}\n",
                                     capture_output=True, text=True, check=True)
            return [json.loads(line) for line in process.stdout.splitlines()]

    def test_changing_hidden_labels_cannot_change_tracker_candidates(self):
        board = list(START)
        board[8], board[16] = "-", "P"  # a2a3, invisible to Black
        correct = self.invoke([START, "".join(board)], 1)
        incorrect = self.invoke(["-" * 64, "-" * 64], 1)
        for a, b in zip(correct, incorrect):
            for key in ("boards", "positions", "candidate_boards", "capped", "generated", "recovered", "approximate"):
                self.assertEqual(a[key], b[key])
            self.assertTrue(a["audit_present"])
            self.assertFalse(b["audit_present"])

    def test_count_only_mode_matches_full_serialization(self):
        full = self.invoke([START, START], 1)
        counted = self.invoke([START, START], 2)
        for a, b in zip(full, counted):
            self.assertEqual(a["candidate_boards"], len(a["boards"]))
            self.assertEqual(a["candidate_boards"], b["candidate_boards"])
            self.assertEqual(a["audit_present"], b["audit_present"])
            self.assertEqual(b["boards"], [])


if __name__ == "__main__":
    unittest.main()
