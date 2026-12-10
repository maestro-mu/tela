import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class Racecheck(unittest.TestCase):
    def test_volta_requires_complete_suite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sanitizer = root / "compute-sanitizer"
            sanitizer.write_text("#!/bin/sh\nexit 0\n")
            sanitizer.chmod(0o755)
            tests = ("component", "a16", "integration", "text", "video_ops", "trajectory")
            script = Path(__file__).with_name("racecheck.sh")
            for count, name in enumerate(tests, 1):
                binary = root / ("test_volta_" + name)
                binary.write_text("#!/bin/sh\nexit 0\n")
                binary.chmod(0o755)
                result = subprocess.run(
                    ["bash", str(script), str(root)], capture_output=True, text=True,
                    env={**os.environ, "PATH": str(root) + os.pathsep + os.environ["PATH"]})
                if count < len(tests):
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("missing test binary", result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
