"""Actual standalone protocol checks; needs a compiled bot and exported models."""
from pathlib import Path
import os
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
BOT = Path(os.environ.get("FOW_NATIVE_BOT", ROOT / "bot/fow_bot"))
MODELS = Path(os.environ.get("FOW_NATIVE_MODELS", ROOT / "data/native-priors-v1"))


@unittest.skipUnless(BOT.exists() and (MODELS / "board.fowmodel").exists()
                     and (MODELS / "action.fowmodel").exists(), "build bot and export native models")
class NativeBot(unittest.TestCase):
    def run_bot(self, color, extra=()):
        white = "RNBQKBNRPPPPPPPP" + "-" * 16 + "?" * 32
        black = "?" * 32 + "-" * 16 + "pppppppprnbqkbnr"
        observations = [white] if color == "w" else [black, black]
        protocol = "\n".join(["fow", f"{color} 180 2", *observations, "180"]) + "\n"
        return subprocess.run([str(BOT), "--seed", "17", "--eval", "material", "--budget", "0.08",
                               "--mem-mb", "64", "--node-cap", "5000", "--min-infoset", "16", *extra],
                              input=protocol, text=True, capture_output=True, timeout=15)

    def models(self):
        return ["--belief-model", str(MODELS / "board.fowmodel"),
                "--action-model", str(MODELS / "action.fowmodel")]

    def test_both_colors_and_buffered_initial_history(self):
        for color in ("w", "b"):
            with self.subTest(color=color):
                result = self.run_bot(color, self.models())
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertRegex(result.stdout, r"\Aready\nmove [a-h][1-8][a-h][1-8][qrbn]?\n\Z")
                self.assertNotIn("disabling ", result.stderr)
                self.assertNotIn("uniform-fallback", result.stderr)
                self.assertRegex(result.stderr, r"action 20 moves")
                if color == "b":
                    count = re.search(r"prior use: board (\d+) scored", result.stderr)
                    self.assertIsNotNone(count)
                    self.assertGreater(int(count[1]), 0)

    def test_zero_mixtures_disable_on_clock_work(self):
        result = self.run_bot("b", self.models() + ["--belief-prior-mix", "0", "--action-prior-mix", "0"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("prior use:", result.stderr)
        self.assertRegex(result.stdout, r"\Aready\nmove [a-h][1-8][a-h][1-8][qrbn]?\n\Z")

    def test_bad_file_and_invalid_prior_settings_fail_before_ready(self):
        for extra in (["--belief-model", str(MODELS / "absent.fowmodel")], ["--action-prior-mix", "1"],
                      ["--belief-prior-temperature", "nan"], ["--belief-prior-pool", "0"]):
            with self.subTest(extra=extra):
                result = self.run_bot("w", extra)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
