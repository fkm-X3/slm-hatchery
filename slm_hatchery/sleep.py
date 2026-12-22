"""Sleep: feeding Markdown into the loop.

A book is any Markdown file. Sleeping on it means reading it in chunks,
predicting the next byte of each chunk, and taking a step. How you chunk,
filter, or repeat-read is a hook, not a framework: pass your own callables
from the CLI or from Python.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .dreamlog import DreamEntry, append_dream
from .net import ThinLM
from .optim import Adam
from .tokenizer import encode

Chunker = Callable[[str, int], Iterable[str]]
Keep = Callable[[str], bool]


def keep_nonempty(chunk: str) -> bool:
    return bool(chunk.strip())


def _size(text: str) -> int:
    return len(text.encode("utf-8"))


_HEADING = re.compile(r"^\s{0,3}#{1,6}\s")


def _is_heading_block(block: str) -> bool:
    lines = [line for line in block.splitlines() if line.strip()]
    return bool(lines) and all(_HEADING.match(line) for line in lines)


def _blocks(text: str) -> list[str]:
    """Split into blank-line blocks, keeping headings with what follows."""
    raw = [block.strip("\n") for block in re.split(r"\n\s*\n", text) if block.strip()]
    merged: list[str] = []
    pending = ""
    for block in raw:
        if pending:
            block = pending + "\n\n" + block
            pending = ""
        if _is_heading_block(block):
            pending = block
        else:
            merged.append(block)
    if pending:
        merged.append(pending)
    return merged


def _hard_cut(text: str, max_tokens: int) -> str:
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _size(text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[: max(lo, 1)]


def _fit(text: str, max_tokens: int) -> list[str]:
    """Split one block into pieces that fit, preferring lines then words."""
    if _size(text) <= max_tokens:
        return [text] if text.strip() else []

    pieces: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            pieces.append(current.strip("\n"))
        current = ""

    for line in text.splitlines(keepends=True):
        if _size(current + line) <= max_tokens:
            current += line
            continue
        flush()
        if _size(line) <= max_tokens:
            current = line
            continue
        for word in line.split(" "):
            candidate = word if not current else current + " " + word
            if _size(candidate) <= max_tokens:
                current = candidate
                continue
            flush()
            while _size(word) > max_tokens:
                cut = _hard_cut(word, max_tokens)
                pieces.append(cut)
                word = word[len(cut) :]
            current = word
    flush()
    return pieces


def chunk_markdown(text: str, max_tokens: int = 128) -> list[str]:
    """Heading-aware packing of Markdown into byte-sized chunks."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    chunks: list[str] = []
    current = ""
    for block in _blocks(text):
        for piece in _fit(block, max_tokens):
            candidate = piece if not current else current + "\n\n" + piece
            if _size(candidate) <= max_tokens:
                current = candidate
            else:
                if current.strip():
                    chunks.append(current.strip())
                current = piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


@dataclass
class BookStats:
    path: Path
    chunks: int = 0
    fed: int = 0
    filtered: int = 0
    tokens: int = 0
    losses: list[float] = field(default_factory=list)


@dataclass
class SleepStats:
    books: list[BookStats] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    repeat: int = 1

    @property
    def fed(self) -> int:
        return sum(book.fed for book in self.books)

    @property
    def filtered(self) -> int:
        return sum(book.filtered for book in self.books)

    @property
    def tokens(self) -> int:
        return sum(book.tokens for book in self.books)


def _render_body(stats: SleepStats) -> str:
    lines = [
        "### books",
        "",
        "| book | chunks | fed | filtered | tokens | loss |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for book in stats.books:
        loss = (
            f"{book.losses[0]:.2f} -> {book.losses[-1]:.2f}" if book.losses else "-"
        )
        lines.append(
            f"| `{book.path.name}` | {book.chunks} | {book.fed} | "
            f"{book.filtered} | {book.tokens} | {loss} |"
        )
    return "\n".join(lines)


def book_sleep(
    net: ThinLM,
    opt: Adam,
    paths: Iterable[str | Path],
    *,
    chunker: Chunker = chunk_markdown,
    keep: Keep = keep_nonempty,
    max_tokens: int = 128,
    repeat: int = 1,
    max_chunks: int | None = None,
    log_path: str | Path | None = None,
    snapshot: str | None = None,
) -> SleepStats:
    """Read books, take next-token steps, and (optionally) write the dream log."""
    stats = SleepStats(repeat=max(0, int(repeat)))

    for raw_path in paths:
        path = Path(raw_path)
        book = BookStats(path=path)
        text = path.read_text(encoding="utf-8")
        chunks = list(chunker(text, max_tokens))
        book.chunks = len(chunks)
        kept = [chunk for chunk in chunks if keep(chunk)]
        book.filtered = len(chunks) - len(kept)

        for _ in range(stats.repeat):
            limit = len(kept) if max_chunks is None else min(len(kept), max_chunks)
            for chunk in kept[:limit]:
                ids = encode(chunk)[: net.config.context + 1]
                if len(ids) < 2:
                    continue
                loss, grads = net.loss_and_grads(ids[:-1], ids[1:])
                opt.step(grads)
                book.fed += 1
                book.tokens += len(ids) - 1
                book.losses.append(loss)
                stats.losses.append(loss)

        stats.books.append(book)

    if log_path is not None:
        if stats.losses:
            loss_text = (
                f"{stats.losses[0]:.3f} -> {stats.losses[-1]:.3f} "
                f"(mean {sum(stats.losses) / len(stats.losses):.3f})"
            )
        else:
            loss_text = "no chunks fed"
        fields = {
            "books": ", ".join(f"`{b.path.as_posix()}`" for b in stats.books) or "none",
            "chunks": f"{stats.fed} fed, {stats.filtered} filtered",
            "tokens": f"{stats.tokens:,}",
            "repeat": str(stats.repeat),
            "loss": loss_text,
        }
        if snapshot:
            fields["snapshot"] = f"`{snapshot}`"
        append_dream(
            log_path,
            DreamEntry(kind="book sleep", fields=fields, body=_render_body(stats)),
        )

    return stats
