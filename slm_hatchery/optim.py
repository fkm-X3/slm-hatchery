"""One optimizer, no framework.

Adam is here because it is the smallest thing that reliably moves a small
model without asking you to tune five knobs first. Replace it whenever you
know why.
"""

from __future__ import annotations

import numpy as np


class Adam:
    """Plain Adam over a dict of numpy arrays, updated in place."""

    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {name: np.zeros_like(value) for name, value in params.items()}
        self.v = {name: np.zeros_like(value) for name, value in params.items()}
        self.t = 0

    def step(self, grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        for name, grad in grads.items():
            if name not in self.params:
                continue
            m = self.m[name]
            v = self.v[name]
            m *= b1
            m += (1.0 - b1) * grad
            v *= b2
            v += (1.0 - b2) * grad * grad
            m_hat = m / (1.0 - b1**self.t)
            v_hat = v / (1.0 - b2**self.t)
            self.params[name] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def clip_grad_norm(
    grads: dict[str, np.ndarray], max_norm: float | None = 1.0
) -> tuple[dict[str, np.ndarray], float]:
    """Clip a gradient dict by global L2 norm. Returns (grads, original norm)."""
    total = float(np.sqrt(sum(float((g * g).sum()) for g in grads.values())))
    if max_norm is not None and max_norm > 0 and total > max_norm:
        scale = max_norm / (total + 1e-12)
        grads = {name: g * scale for name, g in grads.items()}
    return grads, total
