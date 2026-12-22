"""Where the hatchery lives.

Everything that touches the filesystem goes through here, so you can run the
tools from a subdirectory, point them at a different hatchery with
``SLM_HATCHERY_HOME``, or move the whole kid to a new machine without teaching
the code new tricks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ENV_HOME = "SLM_HATCHERY_HOME"


@dataclass(frozen=True)
class Hatchery:
    """Paths for one hatchery rooted at ``root``."""

    root: Path

    @classmethod
    def locate(cls, start: str | Path | None = None) -> "Hatchery":
        env = os.environ.get(ENV_HOME)
        if env:
            return cls(Path(env).expanduser().resolve())
        here = Path(start or Path.cwd()).resolve()
        for candidate in (here, *here.parents):
            if (candidate / "hatchery").is_dir():
                return cls(candidate)
        return cls(here)

    # The living side ------------------------------------------------------
    @property
    def hatchery(self) -> Path:
        return self.root / "hatchery"

    @property
    def books(self) -> Path:
        return self.hatchery / "books"

    @property
    def curriculum(self) -> Path:
        return self.hatchery / "curriculum"

    @property
    def rubrics(self) -> Path:
        return self.hatchery / "rubrics"

    @property
    def environments(self) -> Path:
        return self.hatchery / "environments"

    @property
    def rewards(self) -> Path:
        return self.hatchery / "rewards"

    @property
    def postmortems(self) -> Path:
        return self.hatchery / "postmortems"

    # The sleeping side ----------------------------------------------------
    @property
    def weights(self) -> Path:
        return self.hatchery / "weights"

    @property
    def weights_file(self) -> Path:
        return self.weights / "current.npz"

    @property
    def dreams(self) -> Path:
        return self.hatchery / "dreams"

    @property
    def dream_log(self) -> Path:
        return self.dreams / "dream-log.md"

    @property
    def sleep(self) -> Path:
        return self.hatchery / "sleep"

    @property
    def sleep_index(self) -> Path:
        return self.sleep / "INDEX.md"

    @property
    def current_snapshot(self) -> Path:
        return self.sleep / "current.json"

    # Elsewhere ------------------------------------------------------------
    @property
    def configs(self) -> Path:
        return self.root / "configs"

    def ensure(self) -> "Hatchery":
        """Create the runtime directories. Markdown rooms ship with the repo."""
        for path in (self.weights, self.dreams, self.sleep):
            path.mkdir(parents=True, exist_ok=True)
        return self
