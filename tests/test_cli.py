import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from helpers import ROOT
from hyperarc.cli import apply_resume, load_env_file, main


class CliTests(unittest.TestCase):
    def test_shell_variables_win_over_config(self):
        env = {"HYPERARC_RUN_DIR": "mine"}
        load_env_file(ROOT / "configs" / "default.env", env)
        self.assertEqual(env["HYPERARC_RUN_DIR"], "mine")
        self.assertEqual(env["HYPERARC_DATA_SOURCE"], "local")

    def test_resume_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.assertEqual(apply_resume("auto", {"HYPERARC_RUN_DIR": tmp}), "fresh")
            (run / "hyperarc_v1_autopilot_pretrain_latest.pt").touch()
            self.assertEqual(apply_resume("auto", {"HYPERARC_RUN_DIR": tmp}), "stage1")
            (run / "hyperarc_v1_autopilot_latest.pt.bak").touch()
            self.assertEqual(apply_resume("auto", {"HYPERARC_RUN_DIR": tmp}), "stage2")
            self.assertEqual(apply_resume("off", {"HYPERARC_RUN_DIR": tmp}), "fresh")

    def test_dry_run_does_not_train(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["train", "--run-dir", tmp, "--dry-run"]), 0)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_relative_paths_become_absolute(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(["train", "--run-dir", "runs/x", "--data", "data/train.jsonl", "--dry-run"])
        self.assertIn(f"HYPERARC_RUN_DIR={Path('runs/x').resolve()}", output.getvalue())
        self.assertIn(f"HYPERARC_DATA_PATH={Path('data/train.jsonl').resolve()}", output.getvalue())


if __name__ == "__main__":
    unittest.main()
