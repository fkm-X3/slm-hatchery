"""One end-to-end pass through the CLI with a tiny net."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from slm_hatchery.cli import main


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = self.root / "tiny.json"
        self.config.write_text(
            json.dumps({"context": 16, "d_model": 8, "hidden": 12, "seed": 1}),
            encoding="utf-8",
        )
        self.book = self.root / "book.md"
        self.book.write_text(
            "# A book\n\nHello little model. Wake up and look around.\n\n"
            "## More\n\nA few more words to pack into chunks.\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def call(self, *argv: str) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["--home", str(self.root), *argv])
        self.assertEqual(code, 0)
        return buffer.getvalue()

    def test_full_night(self) -> None:
        self.call("init", "--config", str(self.config), "--seed", "1")
        self.assertTrue((self.root / "hatchery" / "weights" / "current.npz").is_file())

        output = self.call(
            "sleep", "book", str(self.book), "--chunk-tokens", "16", "--max-chunks", "2"
        )
        self.assertIn("total:", output)
        self.assertTrue((self.root / "hatchery" / "dreams" / "dream-log.md").is_file())

        self.call("run", "--prompt", "Hello", "--steps", "1", "--rollouts", "1",
                  "--max-new", "4", "--no-log", "--seed", "1")
        self.call("bedtime", "--note", "cli test", "--name", "snap")
        self.assertTrue(
            (self.root / "hatchery" / "sleep" / "snap" / "manifest.json").is_file()
        )

        listing = self.call("bedtime", "list")
        self.assertIn("snap", listing)
        self.assertIn("current:", listing)

        self.call("sample", "--prompt", "Hi", "--max-new", "3", "--seed", "1")
        status = self.call("status")
        self.assertIn("weights:", status)
        self.assertIn("bedtimes:", status)


if __name__ == "__main__":
    unittest.main()
