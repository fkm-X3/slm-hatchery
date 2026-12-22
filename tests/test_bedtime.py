"""Bedtime is the safety net: snapshot, fork, compare, revert."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from slm_hatchery import bedtime
from slm_hatchery.net import NetConfig, ThinLM
from slm_hatchery.paths import Hatchery


class BedtimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.hatchery = Hatchery(self.root).ensure()
        self.config = NetConfig(context=8, d_model=4, hidden=6, vocab=257)
        self._save(seed=1)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _save(self, seed: int) -> ThinLM:
        net = ThinLM(self.config, seed=seed)
        net.save(self.hatchery.weights_file)
        return net

    def test_snapshot_manifest_and_current_pointer(self) -> None:
        manifest = bedtime.snapshot(self.root, name="first", note="hello")
        snapshot_dir = self.hatchery.sleep / "first"
        self.assertTrue((snapshot_dir / "manifest.json").is_file())
        self.assertTrue((snapshot_dir / "weights.npz").is_file())
        self.assertEqual(manifest["snapshot"], "first")
        self.assertEqual(manifest["parent"], None)

        pointer = bedtime.current(self.root)
        self.assertEqual(pointer["snapshot"], "first")
        self.assertEqual(pointer["weights"], "first/weights.npz")
        self.assertIn("first", self.hatchery.sleep_index.read_text(encoding="utf-8"))

    def test_no_copy_manifest_points_at_live_weights(self) -> None:
        manifest = bedtime.snapshot(
            self.root, name="pointer", copy_weights=False
        )
        snapshot_dir = self.hatchery.sleep / "pointer"
        pointer = (snapshot_dir / manifest["weights"]).resolve()
        self.assertEqual(pointer, self.hatchery.weights_file.resolve())
        self.assertFalse((snapshot_dir / "weights.npz").exists())

    def test_fork_copies_and_records_parent(self) -> None:
        bedtime.snapshot(self.root, name="first")
        fork = bedtime.fork(self.root, "first", name="branch")
        self.assertEqual(fork["parent"], "first")
        self.assertEqual(fork["weights"], "weights.npz")
        self.assertEqual(
            bedtime._sha256(self.hatchery.sleep / "branch" / "weights.npz"),
            bedtime._sha256(self.hatchery.sleep / "first" / "weights.npz"),
        )

    def test_compare_sees_weight_movement(self) -> None:
        bedtime.snapshot(self.root, name="a", metrics={"loss": 5.0})
        self._save(seed=2)
        bedtime.snapshot(self.root, name="b", metrics={"loss": 4.0})
        result = bedtime.compare(self.root, "a", "b")
        self.assertTrue(result["same_config"])
        self.assertFalse(result["same_weights"])
        self.assertGreater(result["param_l2"], 0.0)
        self.assertAlmostEqual(result["metric_delta"]["loss"], -1.0)

    def test_revert_restores_weights_and_guards(self) -> None:
        bedtime.snapshot(self.root, name="keep")
        original = (self.hatchery.sleep / "keep" / "weights.npz").read_bytes()
        self._save(seed=2)

        result = bedtime.revert(self.root, "keep", guard=True)
        self.assertEqual(self.hatchery.weights_file.read_bytes(), original)
        self.assertEqual(bedtime.current(self.root)["snapshot"], "keep")
        self.assertIsNotNone(result["guard_snapshot"])

    def test_list_is_chronological(self) -> None:
        bedtime.snapshot(self.root, name="one")
        bedtime.snapshot(self.root, name="two")
        names = [manifest["snapshot"] for manifest in bedtime.list_snapshots(self.root)]
        self.assertEqual(names, ["one", "two"])


if __name__ == "__main__":
    unittest.main()
