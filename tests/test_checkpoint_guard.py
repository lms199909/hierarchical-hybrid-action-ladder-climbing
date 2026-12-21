"""模型保存自检的单元测试。

注意：CI/本机可能没有 torch，因此这里只验证"能检查、能报告、能落盘"，
不验证 torch 一定能用。
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complete import checkpoint_guard as guard  # noqa: E402


class TestProbes(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ckpt_guard_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_text_probe_ok(self):
        ok, why = guard._probe_text(self.tmp)
        self.assertTrue(ok, why)
        self.assertEqual(why, "ok")
        # 探针不应留下文件
        self.assertEqual([p.name for p in self.tmp.iterdir()], [])

    def test_text_probe_missing_dir(self):
        ok, why = guard._probe_text(self.tmp / "nope")
        self.assertFalse(ok)
        self.assertTrue(why)

    def test_free_space_reported(self):
        free = guard._free_gb(self.tmp)
        self.assertIsNotNone(free)
        self.assertGreater(free, 0)


class TestRun(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ckpt_run_"))
        self.root = self.tmp
        self.ckpt = self.tmp / "checkpoints" / "seed0"
        (self.ckpt / "model_path_catch_PPO_h").mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_report_structure_and_file(self):
        lines = []
        report = guard.run(self.root, self.ckpt, out_log=lines.append)

        self.assertIn("root", report)
        self.assertIn("dirs", report)
        self.assertIsInstance(report["ok"], bool)
        self.assertTrue(any("模型保存自检" in x for x in lines))

        # 报告必须落盘，方便事后核对
        out = self.root / "logs" / "checkpoint_selfcheck.json"
        self.assertTrue(out.exists())
        payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(payload["root"], report["root"])

    def test_each_dir_has_text_and_torch_result(self):
        report = guard.run(self.root, self.ckpt, out_log=lambda m: None)
        self.assertTrue(report["dirs"])
        for item in report["dirs"]:
            self.assertIn("text", item)
            self.assertIn("torch", item)
            self.assertEqual(len(item["text"]), 2)
            self.assertEqual(len(item["torch"]), 2)

    def test_creates_missing_root(self):
        fresh = self.tmp / "not_yet"
        report = guard.run(self.root, fresh, out_log=lambda m: None)
        self.assertTrue(fresh.exists())
        self.assertIn("dirs", report)

    def test_ensure_raises_when_not_ok(self):
        report = guard.run(self.root, self.ckpt, out_log=lambda m: None)
        if report["ok"]:
            self.skipTest("本机 torch 可用且目录可写，跳过失败分支")
        with self.assertRaises(guard.CheckpointSelfCheckError):
            guard.ensure_or_raise(self.root, self.ckpt, out_log=lambda m: None)


if __name__ == "__main__":
    unittest.main()
