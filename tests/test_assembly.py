import subprocess
import sys
import unittest

from helpers import ROOT
from hyperarc.assembly import PIPELINE_DIR, STAGES, assemble


class AssemblyTests(unittest.TestCase):
    def test_every_stage_file_is_listed(self):
        found = {p.relative_to(PIPELINE_DIR).as_posix() for p in PIPELINE_DIR.rglob("*.py")}
        self.assertEqual(found, set(STAGES))

    def test_assembled_script_compiles(self):
        compile(assemble(), "trainer", "exec")

    def test_single_file_and_notebook_are_in_sync(self):
        result = subprocess.run([sys.executable, str(ROOT / "scripts" / "sync.py"), "--check"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
