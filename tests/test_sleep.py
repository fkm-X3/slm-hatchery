"""Sleep should chunk honestly, respect hooks, and leave a dream behind."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from slm_hatchery.net import NetConfig, ThinLM
from slm_hatchery.optim import Adam
from slm_hatchery.sleep import book_sleep, chunk_markdown


SAMPLE = """# Waking up

Hello world. This is a small book about looking around.

## A longer part

Words words words, and a little more, so the chunker has to pack something.

```python
print("code fences survive")
```

Goodnight.
"""


class SleepTests(unittest.TestCase):
    def setUp(self) -> None:
        self.net = ThinLM(
            NetConfig(context=16, d_model=4, hidden=6, vocab=257), seed=0
        )
        self.opt = Adam(self.net.params, lr=0.01)

    def test_chunks_fit_the_budget_and_keep_content(self) -> None:
        chunks = chunk_markdown(SAMPLE, max_tokens=48)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.encode("utf-8")), 48)
        joined = "\n".join(chunks)
        for word in ("Waking up", "Hello world", "Goodnight"):
            self.assertIn(word, joined)

    def test_book_sleep_trains_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            book = root / "primer.md"
            book.write_text(SAMPLE, encoding="utf-8")
            log = root / "dream-log.md"
            before = {k: v.copy() for k, v in self.net.params.items()}

            stats = book_sleep(
                self.net,
                self.opt,
                [book],
                max_tokens=48,
                repeat=2,
                max_chunks=2,
                log_path=log,
            )

            self.assertEqual(stats.fed, 4)
            self.assertGreater(stats.tokens, 0)
            self.assertTrue(log.exists())
            text = log.read_text(encoding="utf-8")
            self.assertIn("book sleep", text)
            self.assertIn("repeat", text)
            self.assertIn("primer.md", text)
            self.assertTrue(
                any(
                    not (self.net.params[k] == before[k]).all()
                    for k in before
                )
            )

    def test_custom_chunker_and_filter_are_hooks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp) / "book.md"
            book.write_text("anything", encoding="utf-8")
            stats = book_sleep(
                self.net,
                self.opt,
                [book],
                chunker=lambda text, budget: ["first", "second"],
                keep=lambda chunk: chunk == "second",
                log_path=None,
            )
        self.assertEqual(stats.books[0].chunks, 2)
        self.assertEqual(stats.books[0].filtered, 1)
        self.assertEqual(stats.fed, 1)

    def test_pathological_budget_still_terminates(self) -> None:
        chunks = chunk_markdown("\u2665\u2665 short and sweet", max_tokens=1)
        self.assertTrue(chunks)


if __name__ == "__main__":
    unittest.main()
