"""Split isolation, compact encoding, causal feature views and paired batches."""
import importlib.util
import contextlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

HAS_DEPS = all(importlib.util.find_spec(name) is not None for name in ("numpy", "torch"))


@unittest.skipUnless(HAS_DEPS, "NumPy/PyTorch are available on the training cluster")
class StreamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)

    def test_byte_encoding_matches_model_encoding(self):
        from training.board_belief.common import START
        from training.board_belief.model import encode_board
        from training.board_belief.stream_data import encode_candidates
        self.assertEqual(encode_candidates([START]).tolist(), [encode_board(START)])
        with self.assertRaises(ValueError):
            encode_candidates(["?" * 64])

    def test_early_stopping_uses_validation_and_survives_resume(self):
        from training.board_belief.ablation import should_stop
        rows = [{"epoch": i, "validation": {"conditional_ambiguous_nll": value},
                 "sampled_training_loss": 10 - i}
                for i, value in enumerate([5.0, 4.0, 4.1, 4.0])]
        self.assertFalse(should_stop(rows, 0))
        self.assertFalse(should_stop(rows[:3], 2))
        self.assertTrue(should_stop(rows, 2))  # A tie does not replace the best checkpoint.
        resumed = json.loads(json.dumps(rows))
        self.assertTrue(should_stop(resumed, 2))
        resumed.append({"epoch": 4, "validation": {"conditional_ambiguous_nll": 3.9}})
        self.assertFalse(should_stop(resumed, 2))

    def test_duplicate_games_and_inspected_games_stay_together(self):
        from training.board_belief.stream_data import grouped_splits
        replays = [{"id": f"game{i:04d}", "frames": [{"move": None}, {"move": f"move-{i}"}]}
                   for i in range(20)]
        replays[1]["frames"] = replays[0]["frames"]
        splits, info = grouped_splits(replays, 17, {"game0000"})
        self.assertEqual(splits["game0000"], "train")
        self.assertEqual(splits["game0001"], "train")
        self.assertEqual(splits, grouped_splits(list(reversed(replays)), 17, {"game0000"})[0])
        self.assertEqual(set(splits.values()), {"train", "validation", "test"})
        self.assertEqual(len(info["sequence_groups"]), 19)

    def fixture(self, root):
        from training.board_belief.common import START
        from training.board_belief.stream_data import encode_candidates
        (root / "shards").mkdir()
        observation = "RNBQKBNRPPPPPPPP" + "-" * 16 + "?" * 32
        histories = [[{"observation": observation, "own_move": None},
                      {"observation": observation, "own_move": "e2e4"},
                      {"observation": observation, "own_move": None},
                      {"observation": "?" * 64, "own_move": "d2d4"}]] * 2
        boards = [START]
        for square in range(16, 35):
            board = list(START)
            board[8], board[square] = "-", "P"
            boards.append("".join(board))
        (root / "shards/game0000.bin").write_bytes(encode_candidates(boards).tobytes())
        (root / "shards/game0000.json").write_text(json.dumps({"histories": histories,
            "rows": [{"ply": 2, "side": 0, "offset": 0, "count": len(boards), "target": 7}]}))
        (root / "dataset.json").write_text(json.dumps({"fingerprint": "fixture", "splits": {"game0000": "train"}}))

    def test_current_view_excludes_history_and_batches_sample_identically(self):
        import torch
        from training.board_belief.ablation import training_batch
        from training.board_belief.stream_data import CandidateDataset
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            dataset = CandidateDataset(root, "train", cache_games=1)
            row = dataset.rows[0]
            current = dataset.history(row, "current-observation")
            history = dataset.history(row, "full-history")
            self.assertEqual(tuple(current.shape), (1, 67))
            self.assertEqual(tuple(history.shape), (3, 67))
            self.assertEqual(int(current[:, 64:].sum()), 0)
            self.assertGreater(int(history[:, 64:].sum()), 0)
            before = history.clone()
            dataset.histories["game0000"][0][3] = 0  # A future observation cannot affect the prefix.
            torch.testing.assert_close(before, dataset.history(row, "full-history"))
            full = training_batch(dataset, [0], "full-history", 8, random.Random(17), torch.device("cpu"))
            short = training_batch(dataset, [0], "current-observation", 8, random.Random(17), torch.device("cpu"))
            torch.testing.assert_close(full[3], short[3])
            torch.testing.assert_close(full[5], short[5])
            actual = torch.tensor(dataset.candidates(row)[row["target"]].astype("int64"))
            torch.testing.assert_close(full[3][0, full[5][0]], actual)
            self.assertLessEqual(len(dataset.maps), 1)
            dataset.close()

    def test_stream_evaluation_uniform_ties_and_coverage(self):
        import math
        import torch
        from training.board_belief.ablation import evaluate_stream
        from training.board_belief.model import BoardRanker
        from training.board_belief.stream_data import CandidateDataset
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            dataset = CandidateDataset(root, "train")
            dataset.rows.append({**dataset.rows[0], "ply": 1, "target": -1})
            model = BoardRanker()
            for p in model.parameters():
                p.data.zero_()
            scores = evaluate_stream(model, dataset, "full-history", torch.device("cpu"), chunk_size=7)
            self.assertAlmostEqual(scores["coverage"], .5)
            self.assertAlmostEqual(scores["conditional_ambiguous_top1"], 1 / 20)
            self.assertAlmostEqual(scores["unconditional_ambiguous_top1"], 1 / 40)
            self.assertAlmostEqual(scores["conditional_ambiguous_nll"], math.log(20), places=5)
            dataset.close()

    def test_interrupted_fit_resumes_to_identical_weights(self):
        import torch
        from training.board_belief import ablation
        from training.board_belief.stream_data import CandidateDataset
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            self.fixture(root)
            dataset = CandidateDataset(root, "train")
            datasets = {split: dataset for split in ("train", "validation", "test")}
            args = SimpleNamespace(device="cpu", out=root / "uninterrupted", epochs=2,
                                   batch_size=1, lr=0.001, train_candidates=8,
                                   patience=0, log_every=0)
            save = ablation.save_checkpoint

            def interrupt(path, model, optimizer, epoch, rng, protocol):
                save(path, model, optimizer, epoch, rng, protocol)
                if path.name == "last.pt" and epoch == 1:
                    raise RuntimeError("simulated interruption")

            try:
                ablation.fit(args, "full-history", 17, datasets, "fixture")
                args.out = root / "resumed"
                with patch.object(ablation, "save_checkpoint", side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                        ablation.fit(args, "full-history", 17, datasets, "fixture")
                result = ablation.fit(args, "full-history", 17, datasets, "fixture")
                self.assertEqual(result["completed_epochs"], 2)
                for name in ("best.pt", "last.pt"):
                    before = torch.load(root / "uninterrupted/full-history-seed-17" / name,
                                        weights_only=False)
                    after = torch.load(root / "resumed/full-history-seed-17" / name,
                                       weights_only=False)
                    self.assertEqual(before["epoch"], after["epoch"])
                    for key in before["model"]:
                        torch.testing.assert_close(before["model"][key], after["model"][key], rtol=0, atol=0)
            finally:
                dataset.close()


if __name__ == "__main__":
    unittest.main()
