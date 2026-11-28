"""Check that the documented quick start runs and local links resolve."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
USAGE = HERE / "docs" / "usage.md"
PAGES = [HERE / "README.md", *sorted((HERE / "docs").rglob("*.md"))]


class ReadmeTests(unittest.TestCase):
    def test_quick_start_blocks_run_in_separate_processes(self) -> None:
        blocks = re.findall(r"```python\n(.*?)```", USAGE.read_text(encoding="utf-8"), flags=re.S)
        self.assertEqual(len(blocks), 2)
        environment = {**os.environ, "PYTHONPATH": str(HERE / "src")}
        with tempfile.TemporaryDirectory() as folder:
            for block in blocks:  # compute and store, then evaluate from the files
                done = subprocess.run([sys.executable, "-c", block], cwd=folder, env=environment, capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("diag_z_rms_median", done.stdout)

    def test_relative_links_resolve(self) -> None:
        for page in PAGES:
            text = page.read_text(encoding="utf-8")
            targets = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text)
            for target in targets:
                if "://" in target:
                    continue
                self.assertTrue((page.parent / target.split("#", 1)[0]).exists(), f"{page.name}: broken link {target}")


if __name__ == "__main__":
    unittest.main()
