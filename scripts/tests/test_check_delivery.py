import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

CHECKER = Path(__file__).resolve().parents[1] / "check_delivery.py"


class DeliveryChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        self.git("init", "-q")
        self.git("config", "user.name", "Release Test")
        self.git("config", "user.email", "release@example.invalid")
        (self.repo / "scripts").mkdir()
        shutil.copyfile(CHECKER, self.repo / "scripts/check_delivery.py")
        self.write("README.md", "# OpenArm\n")
        self.git("add", "scripts/check_delivery.py", "README.md")
        self.git("commit", "-qm", "Introduce the delivery check")
        self.base = self.git("rev-parse", "HEAD").stdout.strip()

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.repo, text=True, capture_output=True, check=True)

    def write(self, name, value):
        (self.repo / name).write_text(value)

    def check(self, *args):
        return subprocess.run([sys.executable, CHECKER, *args], cwd=self.repo, capture_output=True).returncode

    def test_checks_the_index_even_with_unstaged_docs(self):
        self.write("controller.py", "RATE = 100\n")
        self.git("add", "controller.py")
        self.write("README.md", "# OpenArm\nReads joint feedback at 100 Hz.\n")
        self.assertEqual(self.check("--staged"), 1)
        self.git("add", "README.md")
        self.assertEqual(self.check("--staged"), 0)

    def test_separate_followup_doc_commit_does_not_mask_missing_documentation(self):
        self.write("driver.py", "CHANNEL = 0\n")
        self.git("add", "driver.py")
        self.git("commit", "-qm", "Add the bus selection")
        self.write("README.md", "# OpenArm\nThe right arm uses can0.\n")
        self.git("commit", "-qam", "Describe the channel")
        self.assertEqual(self.check("--range", self.base, "HEAD"), 1)

    def test_single_documented_change_passes_range_and_whitespace_only_edit_fails(self):
        self.write("driver.py", "CHANNEL = 0\n")
        self.write("README.md", "# OpenArm\n\n")
        self.git("add", "driver.py", "README.md")
        self.assertEqual(self.check("--staged"), 1)
        self.write("README.md", "# OpenArm\nThe right arm uses can0.\n")
        self.git("add", "README.md")
        self.git("commit", "-qm", "Document and add the bus selection")
        self.assertEqual(self.check("--range", self.base, "HEAD"), 0)

    def test_removing_the_only_readme_fails(self):
        os.remove(self.repo / "README.md")
        self.git("add", "-u")
        self.assertEqual(self.check("--staged"), 1)


if __name__ == "__main__":
    unittest.main()
