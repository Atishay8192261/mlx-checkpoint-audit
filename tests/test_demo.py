import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from demo import comparisons

ROOT = Path(__file__).resolve().parents[1]


class DemoTest(unittest.TestCase):
    def test_report_calculates_memory_and_time_changes(self):
        report = json.loads((ROOT / "m5-benchmark.json").read_text(encoding="utf-8"))
        rows = comparisons(report)
        self.assertEqual([row.tokens for row in rows], [128, 512, 1024])
        self.assertAlmostEqual(rows[1].memory_saved, 17.5, places=1)
        self.assertAlmostEqual(rows[1].time_change, 8.8, places=1)
        self.assertTrue(all(row.same_updates for row in rows))

    def test_demo_runs_outside_the_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(ROOT / "demo.py")],
                cwd=directory,
                capture_output=True,
                text=True,
                check=True,
            )
        self.assertIn("17.5%", result.stdout)
        self.assertEqual(result.stdout.count("identical"), 3)

    def test_demo_reports_a_weight_mismatch(self):
        report = json.loads((ROOT / "m5-benchmark.json").read_text(encoding="utf-8"))
        report["runs"][0]["agreement"]["exact_arrays"] = False
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mismatch.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(ROOT / "demo.py"), "--report", str(path)],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 1)
        self.assertIn("different", result.stdout)


if __name__ == "__main__":
    unittest.main()
