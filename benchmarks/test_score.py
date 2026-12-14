import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class Benchmark(unittest.TestCase):
    def test_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "gt").write_text("((A:1,B:1)X:2,(C:1,D:1)Y:2)Root;")
            (d / "alt").write_text("((A:1,C:1)X:2,(B:1,D:1)Y:2)Root;")
            (d / "truth").write_text(
                ">A\nAA\n>B\nAA\n>C\nCC\n>D\nCC\n>X\nAA\n>Y\nCC\n>Root\nAC\n"
            )
            (d / "bad").write_text(">X\nAA\n>Y\nCC\n>Root\nAA\n")
            case = dict(
                run="check",
                reference="gt",
                truth="truth",
                trees=dict(same="gt", wrong="alt", mutation="gt"),
                ancestors=dict(same="truth", mutation="bad"),
            )
            (d / "manifest").write_text(json.dumps([case]))
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().with_name("score.py")),
                    "manifest",
                    "--out",
                    "result",
                    "--proposals",
                    "10000",
                ],
                cwd=d,
                check=True,
            )
            with (d / "result/scores.csv").open() as f:
                rows = {r["method"]: r for r in csv.DictReader(f)}
            for metric in ("Quartet", "nRF"):
                self.assertEqual(float(rows["same"][metric]), 0)
                self.assertEqual(float(rows["wrong"][metric]), 1)
            self.assertEqual(float(rows["same"]["MRCA_accuracy"]), 1)
            self.assertEqual(float(rows["mutation"]["MRCA_root_error"]), 0.5)
            self.assertAlmostEqual(float(rows["mutation"]["MRCA_error"]), 1 / 3)


if __name__ == "__main__":
    unittest.main()
