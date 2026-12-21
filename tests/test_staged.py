"""分阶段训练相关工具的单元测试（不依赖 torch / Webots）。"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complete import checkpoint_io  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import select_best  # noqa: E402


class TestManifest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="manifest_"))
        self.exp = "main_hhppo"

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _fake_model(self, name):
        p = self.root / "ckpt" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 2048)
        return p

    def test_append_and_load(self):
        m = self._fake_model("catch_500.ckpt")
        checkpoint_io.append_entry(self.root, self.exp, "catch", m, 500, 0)
        data = checkpoint_io.load_manifest(self.root, self.exp)
        self.assertEqual(len(data["models"]), 1)
        self.assertEqual(data["models"][0]["stage"], "catch")
        self.assertEqual(data["models"][0]["episode"], 500)

    def test_append_is_idempotent(self):
        m = self._fake_model("catch_500.ckpt")
        for _ in range(3):
            checkpoint_io.append_entry(self.root, self.exp, "catch", m, 500, 0)
        data = checkpoint_io.load_manifest(self.root, self.exp)
        self.assertEqual(len(data["models"]), 1)

    def test_best_prefers_validation_score(self):
        m1 = self._fake_model("catch_500.ckpt")
        m2 = self._fake_model("catch_1000.ckpt")
        checkpoint_io.append_entry(self.root, self.exp, "catch", m1, 500, 0, {"val_success": 0.7})
        checkpoint_io.append_entry(self.root, self.exp, "catch", m2, 1000, 0, {"val_success": 0.9})
        best = checkpoint_io.best_model(checkpoint_io.load_manifest(self.root, self.exp), "catch", seed=0)
        self.assertEqual(best["episode"], 1000)

    def test_best_falls_back_to_latest_episode(self):
        m1 = self._fake_model("catch_500.ckpt")
        m2 = self._fake_model("catch_1500.ckpt")
        checkpoint_io.append_entry(self.root, self.exp, "catch", m1, 500, 0)
        checkpoint_io.append_entry(self.root, self.exp, "catch", m2, 1500, 0)
        best = checkpoint_io.best_model(checkpoint_io.load_manifest(self.root, self.exp), "catch", seed=0)
        self.assertEqual(best["episode"], 1500)

    def test_best_respects_seed(self):
        m = self._fake_model("catch_500.ckpt")
        checkpoint_io.append_entry(self.root, self.exp, "catch", m, 500, 0)
        self.assertIsNone(checkpoint_io.best_model(checkpoint_io.load_manifest(self.root, self.exp), "catch", seed=1))

    def test_best_missing_stage(self):
        self.assertIsNone(checkpoint_io.best_model({"models": []}, "upper"))


class TestSelectBest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="select_"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_rank_order_and_tie_break(self):
        items = [
            {"model": "a", "episodes": 100, "success_rate": 0.8},
            {"model": "b", "episodes": 500, "success_rate": 0.8},
            {"model": "c", "episodes": 100, "success_rate": 0.9},
        ]
        ranked = select_best.rank(items, top=3)
        # 成功率优先；同为 0.8 时回合数多的 b 排在 a 前
        self.assertEqual([x["model"] for x in ranked], ["c", "b", "a"])
        self.assertEqual(ranked[0]["rank"], 1)

    def test_load_rates_dict_format(self):
        p = self.root / "catch_ground_success_rates.json"
        p.write_text(json.dumps({"episode_num": [500, 1000], "success_rate": [0.6, 0.75]}), encoding="utf-8")
        items = select_best.load_rates(p)
        self.assertEqual(len(items), 2)
        self.assertAlmostEqual(items[1]["success_rate"], 0.75)

    def test_load_rates_list_format(self):
        p = self.root / "upper_grasp_model_success_rates.json"
        p.write_text(json.dumps([
            {"model_path": "m1.ckpt", "episodes": 100, "success_rate": 0.5},
            {"model_path": "m2.ckpt", "episodes": 100, "success_rate": 0.7},
        ]), encoding="utf-8")
        items = select_best.load_rates(p)
        self.assertEqual(len(items), 2)

    def test_select_empty(self):
        info = select_best.select(self.root, "tai", top=3)
        self.assertEqual(info["top"], [])
        self.assertIn("没有找到", info["note"])

    def test_val_files_preferred(self):
        d = self.root / "test_log"
        d.mkdir()
        (d / "tai_ground_success_rates.json").write_text(
            json.dumps({"episode_num": [1], "success_rate": [0.1]}), encoding="utf-8")
        (d / "tai_ground_val_success_rates.json").write_text(
            json.dumps({"episode_num": [1], "success_rate": [0.9]}), encoding="utf-8")
        files = select_best.find_rate_files(self.root, "tai")
        self.assertEqual(len(files), 1)
        self.assertIn("val", files[0].name)


if __name__ == "__main__":
    unittest.main()
