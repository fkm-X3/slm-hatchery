"""The dream log.

An append-only Markdown record of every night the kid has: what it slept on,
what it played, what it cost, what changed. Tools append entries; humans are
welcome to annotate but not to rewrite history. If you want to argue with a
dream, write a postmortem.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

HEADER = """# Dream log

Append-only. Written by `slm sleep book`, `slm run`, and `slm bedtime revert`.
Newest entries at the bottom. Read it like a diary, not a dashboard.
"""


@dataclass
class DreamEntry:
    kind: str
    title: str = ""
    fields: dict[str, str] = field(default_factory=dict)
    body: str = ""
    at: datetime | None = None

    def render(self) -> str:
        at = self.at or datetime.now()
        heading = f"## {at:%Y-%m-%d %H:%M} - {self.kind}"
        if self.title:
            heading += f" - {self.title}"
        lines = [heading, ""]
        for key, value in self.fields.items():
            lines.append(f"- **{key}:** {value}")
        if self.body.strip():
            lines += ["", self.body.strip()]
        return "\n".join(lines) + "\n\n"


def append_dream(log_path: str | Path, entry: DreamEntry) -> Path:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(HEADER + "\n", encoding="utf-8")
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(entry.render())
    return path


def read_dreams(log_path: str | Path, *, tail: int | None = None) -> list[str]:
    """Return dream entries, oldest first, optionally only the last ``tail``."""
    path = Path(log_path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    entries: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if current:
                entries.append("\n".join(current).strip())
            current = [line]
        elif current:
            current.append(line)
    if current:
        entries.append("\n".join(current).strip())
    if tail is not None:
        entries = entries[-max(0, tail) :] if tail > 0 else []
    return entries
