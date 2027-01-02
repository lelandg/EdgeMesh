"""Offline checks of the package rules the DA3 installer passes to uv."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import da3_setup


def install_command(now):
    """Run install() on an existing managed runtime at a fixed time; return its uv install command."""
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    with tempfile.TemporaryDirectory() as root:
        folder = Path(root) / "runtimes" / "depth-anything-3"
        for name in ("Scripts/python.exe", "bin/python"):
            (folder / name).parent.mkdir(parents=True)
            (folder / name).touch()
        (folder / "edgemesh-runtime.json").write_text(json.dumps({}), encoding="utf-8")
        with patch.object(da3_setup, "datetime", Clock), patch.object(da3_setup.subprocess, "run") as run:
            da3_setup.install(root, "uv")
    return next(call.args[0] for call in run.call_args_list if call.args[0][:3] == ["uv", "pip", "install"])


class Da3PackageRulesTests(unittest.TestCase):
    def cutoffs(self, now):
        command = install_command(now)
        self.assertIn("pillow>=13.1.0", command)
        everything = command[command.index("--exclude-newer") + 1]
        name, pillow = command[command.index("--exclude-newer-package") + 1].split("=", 1)
        self.assertEqual(name, "pillow")
        return datetime.fromisoformat(everything), datetime.fromisoformat(pillow)

    def test_security_release_is_allowed_before_it_is_a_week_old(self):
        now = datetime(2027, 1, 4, tzinfo=timezone.utc)
        everything, pillow = self.cutoffs(now)
        self.assertEqual(everything, now - timedelta(days=7))
        self.assertEqual(pillow, datetime(2027, 1, 3, tzinfo=timezone.utc))

    def test_rolling_cutoff_applies_to_every_package_afterwards(self):
        now = datetime(2027, 3, 1, tzinfo=timezone.utc)
        self.assertEqual(self.cutoffs(now), (now - timedelta(days=7),) * 2)


if __name__ == "__main__":
    unittest.main()
