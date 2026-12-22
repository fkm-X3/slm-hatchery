"""Example reward hook.

Use it with:

    slm run --prompt "Once upon a time" \
            --reward hatchery/rewards/length_band.py:reward

Hooks are plain callables. This file is also a reminder that a reward can
live in the hatchery instead of in the package.
"""

from __future__ import annotations


def reward(prompt: str, completion: str) -> float:
    """A softer length band than the built-in one.

    Peaks around 80 characters and decays past a 60-character tolerance.
    """
    n = len(completion)
    if n == 0:
        return -1.0
    target = 80
    tolerance = 60
    distance = abs(n - target)
    if distance <= tolerance:
        return 1.0
    return -0.5 * (distance - tolerance) / tolerance
