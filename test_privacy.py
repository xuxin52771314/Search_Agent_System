import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from key_guard import check_output


class PrivacyTest(unittest.TestCase):
    def test_private_output(self):
        with self.assertRaises(ValueError):
            check_output("service-sk-" + "a" * 25)

    def test_hook(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sub = root / "demo"
            sub.mkdir()
            shutil.copy(Path(__file__).with_name("key_guard.py"), sub)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(
                [sys.executable, "key_guard.py", "--install"], cwd=sub, check=True
            )
            hook = root / ".git/hooks/pre-commit"
            fake = "service-sk-" + "a" * 25
            for name, content, code in [
                ("other.txt", fake, 0),
                ("demo/example.py", "print(1)", 0),
                ("demo/example.py", fake, 1),
                ("demo/example.py", "print(2)", 0),
                ("demo/.env", "test", 1),
            ]:
                (root / name).write_text(content)
                subprocess.run(["git", "add", "-f", name], cwd=root, check=True)
                (root / name).write_text("unstaged")
                result = subprocess.run(
                    [hook], cwd=root, capture_output=True, check=False
                )
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertNotIn(fake.encode(), result.stderr)
