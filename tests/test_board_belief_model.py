"""Model correctness tests; skipped on hosts without the training dependency."""
import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "PyTorch is available on the training cluster")
class ModelTests(unittest.TestCase):
    def test_candidate_order_equivariance_and_no_label_input(self):
        import torch
        from training.board_belief.model import BoardRanker, encode_board, encode_history
        from training.board_belief.common import START
        torch.manual_seed(17)
        model = BoardRanker().eval()
        observation = "RNBQKBNRPPPPPPPP" + "-" * 16 + "?" * 32
        history = torch.tensor([encode_history([{"observation": observation, "own_move": None}])])
        boards = torch.tensor([[encode_board(START), encode_board(START[::-1])]])
        scores = model(history, torch.tensor([1]), torch.tensor([0]), boards)
        reversed_scores = model(history, torch.tensor([1]), torch.tensor([0]), boards.flip(1))
        torch.testing.assert_close(scores.flip(1), reversed_scores)
        self.assertTrue(torch.isfinite(scores).all())
        loss = -scores.log_softmax(-1)[0, 0]
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None), 0)

    def test_padding_does_not_change_history_encoding(self):
        import torch
        from training.board_belief.model import BoardRanker
        model = BoardRanker().eval()
        first = torch.zeros(1, 1, 67, dtype=torch.long)
        padded = torch.zeros(1, 4, 67, dtype=torch.long)
        torch.testing.assert_close(model.encode(first, torch.tensor([1]), torch.tensor([0])),
                                   model.encode(padded, torch.tensor([1]), torch.tensor([0])))


if __name__ == "__main__":
    unittest.main()
