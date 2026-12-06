"""Exercise deterministic CUDA forward/backward and full-set scoring before a run."""
from pathlib import Path
import random
import sys
import tempfile

import torch
from torch.nn import functional as F

from .ablation import evaluate_stream, training_batch
from .model import BoardRanker
from .stream_data import CandidateDataset


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from test_board_belief_stream import StreamingTests
    with tempfile.TemporaryDirectory(prefix="fow-gpu-check-") as directory:
        root = Path(directory)
        StreamingTests().fixture(root)
        dataset = CandidateDataset(root, "train")
        for mode in ("full-history", "current-observation"):
            torch.manual_seed(17)
            model = BoardRanker().cuda()
            optimizer = torch.optim.AdamW(model.parameters())
            history, lengths, side, candidates, mask, targets = training_batch(
                dataset, [0], mode, 8, random.Random(17), torch.device("cuda"))
            logits = model(history, lengths, side, candidates).masked_fill(~mask, -torch.inf)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()
            metrics = evaluate_stream(model, dataset, mode, torch.device("cuda"), chunk_size=7)
            print({"gpu": torch.cuda.get_device_name(), "mode": mode, "loss": loss.item(), "metrics": metrics}, flush=True)
        dataset.close()


if __name__ == "__main__":
    main()
