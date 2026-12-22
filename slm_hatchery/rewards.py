"""Reward functions for RL play.

A reward is any callable ``(prompt: str, completion: str) -> float``. Rewards
compose by addition. Keep them small, keep them plural, and watch for the kid
learning to game them instead of learning the thing you meant.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .plugins import load_callable

Reward = Callable[[str, str], float]


@dataclass(frozen=True)
class RewardSpec:
    name: str
    fn: Reward


def length_band(prompt: str, completion: str, *, low: int = 24, high: int = 160) -> float:
    """1.0 inside the band, sliding penalty outside it."""
    n = len(completion)
    if n == 0:
        return -1.0
    if n < low:
        return -0.5 * (low - n) / low
    if n > high:
        return -0.5 * (n - high) / high
    return 1.0


def no_repeat_4gram(prompt: str, completion: str) -> float:
    """Penalize the fraction of repeated four-word grams."""
    words = completion.split()
    grams = [tuple(words[i : i + 4]) for i in range(max(0, len(words) - 3))]
    if not grams:
        return 0.0
    return -(len(grams) - len(set(grams))) / len(grams)


def ends_clean(prompt: str, completion: str) -> float:
    """Prefer completions that stop at punctuation instead of mid-word."""
    stripped = completion.rstrip()
    if not stripped:
        return -0.5
    return 1.0 if stripped[-1] in ".!?;:" else -0.2


BUILTINS: dict[str, Reward] = {
    "length_band": length_band,
    "no_repeat_4gram": no_repeat_4gram,
    "ends_clean": ends_clean,
}


def load_reward(spec: str) -> RewardSpec:
    """Resolve a built-in name or a ``module:fn`` / ``file.py:fn`` hook."""
    if spec in BUILTINS:
        return RewardSpec(spec, BUILTINS[spec])
    fn = load_callable(spec, default_attr="reward")
    if ":" in spec:
        target, attr = spec.rsplit(":", 1)
        name = Path(target).stem if attr == "reward" else attr
    else:
        name = spec
    return RewardSpec(name, fn)


def score(rewards: list[RewardSpec], prompt: str, completion: str) -> dict[str, float]:
    scores: dict[str, float] = {}
    for reward in rewards:
        try:
            scores[reward.name] = float(reward.fn(prompt, completion))
        except Exception as exc:  # noqa: BLE001 - surface which reward broke
            raise RuntimeError(f"reward {reward.name!r} failed: {exc}") from exc
    return scores
