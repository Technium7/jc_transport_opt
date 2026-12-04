"""Basin-refinement handoff when fewer regions pass than --top."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.prepare_basin_refinement import prepare


class PrepareBasinRefinementTests(unittest.TestCase):
    def test_prepare_writes_available_regions_when_fewer_than_top(self):
        rows = np.arange(8.0).reshape(4, 2)
        quanta = np.ones((4, 2, 3))
        totals = np.array([9.0, 8.0, 1.0, 2.0])
        origin = np.array(["train", "train", "basin0-s0-x", "basin0-s1-x"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root / "base.npz", rows=rows[:2], quanta=quanta[:2], totals=totals[:2])
            np.savez(
                root / "discovery.npz", rows=rows, quanta=quanta, totals=totals,
                origin=origin, complete=np.ones(4, dtype=bool),
                incumbent_eligible=np.ones(4, dtype=bool), seeds=np.array([0, 1]),
            )
            (root / "handoff.json").write_text(json.dumps([
                {"region": "basin0", "index": 2, "handoff_mean": 1.5},
            ]))
            manifest = prepare(
                root / "discovery.npz", root / "base.npz", root / "branches",
                top=3, handoff=root / "handoff.json",
            )
            self.assertEqual([item["region"] for item in manifest], ["basin0"])
            self.assertTrue((root / "branches" / "branch_0.npz").exists())
            self.assertFalse((root / "branches" / "branch_1.npz").exists())


if __name__ == "__main__":
    unittest.main()
