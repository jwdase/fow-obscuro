"""Causal move labels, training-only expert fitting, inference and checkpoint resumption."""
from copy import deepcopy
import contextlib
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.move_policy.data import ACTIONS, ACTION_ID, VOCAB_HASH, actor, examples, select_experts


def replay():
    white = "RNBQKBNRPPPPPPPP" + "-" * 16 + "?" * 32
    black = "?" * 32 + "-" * 16 + "pppppppprnbqkbnr"
    return {"id": "test0001", "whitePlayerId": "a", "whiteVersion": 1,
            "blackPlayerId": "b", "blackVersion": 2,
            "frames": [{"white": white, "black": black, "board": "hidden", "move": move}
                       for move in (None, "e2e4", "e7e5", "g1f3")]}


class PolicyData(unittest.TestCase):
    def test_observation_geometry_blocking_promotions_and_special_move_supersets(self):
        from training.move_policy.audit import plausible_actions
        obs = ["?"] * 64
        for square, value in {"e1": "K", "h1": "R", "f1": "-", "g1": "-",
                              "e5": "P", "d5": "p", "d6": "-", "e6": "-",
                              "a7": "P", "a8": "-", "b8": "r"}.items():
            from training.move_policy.data import SQUARES
            obs[SQUARES.index(square)] = value
        moves = {ACTIONS[i] for i in plausible_actions("".join(obs), 0)}
        self.assertIn("e1g1", moves)  # No castling-right input: a deliberate superset.
        self.assertIn("e5d6", moves)  # En-passant history is also unknown.
        self.assertNotIn("h1h2", moves)  # Unknown squares stay blocked.
        self.assertNotIn("e1e2", moves)
        for promo in "qrbn":
            self.assertIn("a7a8" + promo, moves)
            self.assertIn("a7b8" + promo, moves)
        self.assertNotIn("a7a8", moves)
        self.assertTrue(all(ACTIONS[i][0:2] in ("d5", "b8") for i in plausible_actions("".join(obs), 1)))

    def test_vocabulary_has_castles_and_every_promotion(self):
        self.assertEqual(len(ACTIONS), 4208)
        self.assertEqual(len(set(ACTIONS)), len(ACTIONS))
        for move in ("e1g1", "e8c8", "a7a8q", "h2g1n", "d2e1r", "b7c8b"):
            self.assertEqual(ACTIONS[ACTION_ID[move]], move)
        for move in ("a1a1", "e2e4q", "a7h8n"):
            self.assertNotIn(move, ACTION_ID)

    def test_labels_are_next_move_and_actor_is_version_specific(self):
        game = replay()
        rows = list(examples(game, {actor(game, 0)}))
        self.assertEqual([ACTIONS[r["target"]] for r in rows], ["e2e4", "e7e5", "g1f3"])
        self.assertEqual([r["side"] for r in rows], [0, 1, 0])
        self.assertEqual([r["expert"] for r in rows], [True, False, True])
        self.assertEqual(rows[0]["observation"], game["frames"][0]["white"])
        other_version = deepcopy(game)
        other_version["whiteVersion"] = 2
        self.assertFalse(next(examples(other_version, {actor(game, 0)}))["expert"])

    def test_hidden_boards_opponent_view_and_future_cannot_change_input(self):
        game = replay()
        before = next(examples(game, set()))
        changed = deepcopy(game)
        for frame in changed["frames"]:
            frame["board"] = "truth changed"
        changed["frames"][0]["black"] = "?" * 64
        changed["frames"][2]["white"] = "?" * 64
        changed["frames"][3]["move"] = "b1c3"
        self.assertEqual(before, next(examples(changed, set())))
        self.assertEqual(set(before), {"game_id", "ply", "side", "observation", "target", "expert"})

    def test_experts_fit_only_training_outcomes(self):
        games = [{"id": str(i), "whitePlayerId": "a", "whiteVersion": 1, "white": "A",
                  "blackPlayerId": "b", "blackVersion": 1, "black": "B", "result": "1-0"}
                 for i in range(12)]
        splits = {str(i): "train" if i < 10 else "test" for i in range(12)}
        before = select_experts(games, splits, .5, 5)
        self.assertEqual(before["selected"], [actor(games[0], 0)])
        self.assertEqual(before["training_matches"], 10)
        changed = deepcopy(games)
        for g in changed[10:]:
            g.update(result="0-1", whitePlayerId="unseen", whiteVersion=1000)
        self.assertEqual(before, select_experts(changed, splits, .5, 5))
        with self.assertRaises(ValueError):
            select_experts(games, splits, .5, 11)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is available on the cluster")
class PolicyModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)

    def test_tied_metrics_and_runtime_legal_action_normalization(self):
        import math
        import torch
        from training.move_policy.model import ObservationPolicy
        from training.move_policy.train import evaluate, tensors
        model = ObservationPolicy()
        for parameter in model.parameters():
            parameter.data.zero_()
        model.eval()
        rows = list(examples(replay(), set()))
        rows[0]["expert"] = True
        metrics = evaluate(model, tensors(rows), torch.device("cpu"))
        self.assertAlmostEqual(metrics["expert"]["nll"], math.log(4208), places=5)
        self.assertAlmostEqual(metrics["all"]["top1"], 1 / 4208)
        self.assertAlmostEqual(metrics["all"]["top5"], 5 / 4208)
        self.assertEqual(metrics["all_ply_ge_20"]["examples"], 0)
        probabilities = model.legal_distribution(rows[0]["observation"], 0, ["e2e4", "g1f3"])
        self.assertEqual(probabilities, {"e2e4": .5, "g1f3": .5})
        self.assertEqual(sum(probabilities.values()), 1)
        model.train()
        with self.assertRaises(ValueError):
            model.legal_distribution(rows[0]["observation"], 0, ["e2e4"])

    def test_interrupted_training_matches_uninterrupted_and_smoke_never_reads_test_rows(self):
        import torch
        from training.move_policy import train
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            rows = list(examples(replay(), {actor(replay(), 0), actor(replay(), 1)}))
            files = {}
            for split in ("train", "validation", "test"):
                path = data / f"{split}.jsonl.gz"
                payload = gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode(), mtime=0)
                path.write_bytes(payload)
                files[path.name] = hashlib.sha256(payload).hexdigest()
            (data / "dataset.json").write_text(json.dumps({"fingerprint": "fixture",
                "config": {"vocab_sha256": VOCAB_HASH}, "actions": ACTIONS, "files": files,
                "training_action_counts": [0] * len(ACTIONS)}))
            (data / "validation.json").write_text(json.dumps({"passed": True, "fingerprint": "fixture"}))
            original_save, original_load = train.save, train.load_rows

            def load_without_test(path, split):
                self.assertNotEqual(split, "test")
                return original_load(path, split)

            def interrupt(path, state):
                original_save(path, state)
                if path.name == "last.pt" and state["history"][-1]["epoch"] == 1:
                    raise RuntimeError("simulated interruption")

            def run(out):
                argv = ["train", "--data", str(data), "--out", str(out), "--smoke", "--device", "cpu",
                        "--epochs", "2", "--patience", "0", "--batch-size", "2", "--threads", "2"]
                with patch("sys.argv", argv), patch.object(train, "load_rows", side_effect=load_without_test):
                    train.main()

            run(root / "continuous")
            with patch.object(train, "save", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    run(root / "resumed")
            run(root / "resumed")
            before = torch.load(root / "continuous/last.pt", weights_only=False)
            after = torch.load(root / "resumed/last.pt", weights_only=False)
            self.assertEqual(before["best_epoch"], after["best_epoch"])
            for key in before["model"]:
                torch.testing.assert_close(before["model"][key], after["model"][key], rtol=0, atol=0)
            self.assertNotIn("test", json.loads((root / "resumed/evaluation.json").read_text()))


if __name__ == "__main__":
    unittest.main()
