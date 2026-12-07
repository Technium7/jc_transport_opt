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

    def test_default_gate_rejects_an_ineligible_handoff_winner(self):
        rows = np.arange(10.0).reshape(5, 2)
        quanta = np.ones((5, 2, 3))
        totals = np.array([9.0, 8.0, 0.4, 3.0, 1.0])
        origin = np.array(["train", "train", "basin0-s0-u", "basin0-s1-x", "global-gateway-u"])
        eligible = np.array([True, True, False, True, False])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root / "base.npz", rows=rows[:2], quanta=quanta[:2], totals=totals[:2])
            np.savez(
                root / "discovery.npz", rows=rows, quanta=quanta, totals=totals,
                origin=origin, complete=np.ones(5, dtype=bool),
                incumbent_eligible=eligible, seeds=np.array([0, 1]),
            )
            (root / "handoff.json").write_text(json.dumps([
                {"region": "basin0", "index": 2, "handoff_mean": 0.2},
            ]))
            with self.assertRaisesRegex(ValueError, "not audit-eligible"):
                prepare(
                    root / "discovery.npz", root / "base.npz", root / "branches",
                    top=3, handoff=root / "handoff.json",
                )
            (root / "handoff.json").write_text(json.dumps([
                {"region": "basin0", "index": 3, "handoff_mean": 1.5},
                {"region": "global", "index": 4, "handoff_mean": 0.1},
            ]))
            manifest = prepare(
                root / "discovery.npz", root / "base.npz", root / "gated",
                top=3, handoff=root / "handoff.json",
            )
            self.assertEqual([item["region"] for item in manifest], ["basin0"])

    def test_no_eligibility_gate_keeps_best_complete_rows(self):
        rows = np.arange(8.0).reshape(4, 2)
        quanta = np.ones((4, 2, 3))
        totals = np.array([9.0, 8.0, 0.4, 3.0])
        origin = np.array(["train", "train", "global-gateway-u", "basin0-s0-x"])
        eligible = np.array([True, True, False, True])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root / "base.npz", rows=rows[:2], quanta=quanta[:2], totals=totals[:2])
            np.savez(
                root / "discovery.npz", rows=rows, quanta=quanta, totals=totals,
                origin=origin, complete=np.ones(4, dtype=bool),
                incumbent_eligible=eligible, seeds=np.array([0, 1]),
            )
            (root / "handoff.json").write_text(json.dumps([
                {"region": "global", "index": 2, "handoff_mean": 0.2},
                {"region": "basin0", "index": 3, "handoff_mean": 1.5},
            ]))
            manifest = prepare(
                root / "discovery.npz", root / "base.npz", root / "branches",
                top=3, handoff=root / "handoff.json", require_eligible=False,
            )
            self.assertEqual([item["region"] for item in manifest], ["global", "basin0"])
            self.assertEqual(manifest[0]["source_index"], 2)
            branch = np.load(root / "branches" / "branch_0.npz")
            self.assertTrue(bool(branch["incumbent_eligible"][2]))
            self.assertFalse(bool(np.load(
                root / "discovery.npz"
            )["incumbent_eligible"][2]))


if __name__ == "__main__":
    unittest.main()
