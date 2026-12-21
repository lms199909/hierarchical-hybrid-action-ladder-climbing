"""配置与结果读写的单元测试。"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complete import config as config_mod  # noqa: E402
from complete import results as results_mod  # noqa: E402
from complete.schema import Result  # noqa: E402


class TestConfig(unittest.TestCase):
    def test_all_experiments_load(self):
        files = sorted((ROOT / "configs").glob("exp_*.json"))
        self.assertGreaterEqual(len(files), 3)
        for f in files:
            cfg = config_mod.load_config(f)
            self.assertIn("_hash", cfg)
            self.assertEqual(len(cfg["_hash"]), 16)

    def test_deep_merge(self):
        base = {"a": 1, "nested": {"x": 1, "y": 2}}
        over = {"nested": {"y": 3}}
        merged = config_mod.deep_merge(base, over)
        self.assertEqual(merged["nested"]["x"], 1)
        self.assertEqual(merged["nested"]["y"], 3)
        self.assertEqual(base["nested"]["y"], 2, "不应修改原字典")

    def test_hash_changes_with_content(self):
        cfg = config_mod.load_config(ROOT / "configs" / "exp_main_hhppo.json")
        h1 = config_mod.config_hash(cfg)
        cfg2 = json.loads(json.dumps(cfg))
        cfg2["episodes_per_stage"] = 999
        self.assertNotEqual(h1, config_mod.config_hash(cfg2))

    def test_invalid_seed(self):
        with self.assertRaises(config_mod.ConfigError):
            config_mod.validate(
                {"experiment": "e", "method": "m", "mode": "test", "seeds": [], "stages": ["catch"],
                 "episodes_per_stage": 100}
            )

    def test_invalid_stage(self):
        with self.assertRaises(config_mod.ConfigError):
            config_mod.validate(
                {"experiment": "e", "method": "m", "mode": "test", "seeds": [0], "stages": ["nope"],
                 "episodes_per_stage": 100}
            )

    def test_invalid_threshold(self):
        with self.assertRaises(config_mod.ConfigError):
            config_mod.validate(
                {"experiment": "e", "method": "m", "mode": "test", "seeds": [0], "stages": ["catch"],
                 "episodes_per_stage": 100, "eval": {"success_distance": {"catch": 30}}}
            )

    def test_overrides(self):
        cfg = config_mod.load_config(ROOT / "configs" / "exp_main_hhppo.json",
                                     overrides={"seeds": [5], "episodes_per_stage": 10})
        self.assertEqual(cfg["seeds"], [5])
        self.assertEqual(cfg["episodes_per_stage"], 10)


class TestResultIO(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="complete_io_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_append_and_load(self):
        run = self.tmp / "e" / "test" / "seed0"
        results_mod.ensure_run_dirs(run)
        results_mod.append_result(run, Result("m", "catch", 0, 100, 63))
        results_mod.append_result(run, Result("m", "tai", 0, 100, 80))
        loaded = results_mod.load_results(run)
        self.assertEqual(len(loaded), 2)
        self.assertTrue(all(r.is_consistent() for r in loaded))

    def test_run_dirs_create_reset_flags(self):
        run = self.tmp / "seed0"
        dirs = results_mod.ensure_run_dirs(run)
        self.assertTrue((dirs["state"] / "resetFlag.txt").exists())
        self.assertTrue((dirs["state"] / "resetFlag1.txt").exists())

    def test_meta_written(self):
        run = self.tmp / "seed0"
        cfg = {"experiment": "e", "method": "m", "mode": "test", "_hash": "abc"}
        results_mod.ensure_run_dirs(run)
        path = results_mod.write_meta(run, cfg, 3)
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["seed"], 3)
        self.assertEqual(payload["config_hash"], "abc")


class TestSchema(unittest.TestCase):
    def test_rate_derived(self):
        r = Result("m", "catch", 0, 100, 63)
        self.assertAlmostEqual(r.success_rate, 0.63)

    def test_out_of_range(self):
        with self.assertRaises(Exception):
            Result("m", "catch", 0, 100, 101)

    def test_roundtrip(self):
        r = Result("m", "upper", 2, 50, 25, extra={"model_path": "x"})
        back = Result.from_dict(r.to_dict())
        self.assertEqual(back.stage, "upper")
        self.assertEqual(back.seed, 2)


if __name__ == "__main__":
    unittest.main()
