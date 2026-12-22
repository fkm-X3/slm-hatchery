"""The thin net.

A one-block causal transformer with hand-written numpy backprop: just enough
to load weights, sample tokens, and take a policy-gradient step. There is no
trainer, no scheduler, no mixed precision, no distributed anything.

When the kid outgrows this file, replace this file. The rest of the project
talks to the net through ``forward``, ``loss_and_grads``, ``sample``, ``save``
and ``load``, and does not care what lives underneath.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from .tokenizer import BOS, VOCAB_SIZE

FORMAT_VERSION = 1
_META_KEYS = {"config_json", "format_version"}


def _checkpoint_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.suffix == ".npz" else path.with_name(path.name + ".npz")


@dataclass(frozen=True)
class NetConfig:
    """Everything the net needs to know about its own shape."""

    context: int = 128
    d_model: int = 64
    hidden: int = 128
    vocab: int = VOCAB_SIZE

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "NetConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def _normal(rng: np.random.Generator, shape: tuple[int, ...], scale: float) -> np.ndarray:
    return rng.normal(0.0, scale, size=shape).astype(np.float64)


def _init_params(config: NetConfig, rng: np.random.Generator) -> dict[str, np.ndarray]:
    d, h, v, k = config.d_model, config.hidden, config.vocab, config.context
    return {
        "tok_emb": _normal(rng, (v, d), 0.08),
        "pos_emb": _normal(rng, (k, d), 0.02),
        "Wq": _normal(rng, (d, d), 1.0 / math.sqrt(d)),
        "Wk": _normal(rng, (d, d), 1.0 / math.sqrt(d)),
        "Wv": _normal(rng, (d, d), 1.0 / math.sqrt(d)),
        "Wo": _normal(rng, (d, d), 1.0 / math.sqrt(d)),
        "W1": _normal(rng, (d, h), math.sqrt(2.0 / d)),
        "b1": np.zeros(h),
        "W2": _normal(rng, (h, d), 1.0 / math.sqrt(h)),
        "b2": np.zeros(d),
        "Wout": _normal(rng, (d, v), 1.0 / math.sqrt(d)),
        "bout": np.zeros(v),
    }


class ThinLM:
    """A tiny causal transformer. Numpy in, numpy out, no magic."""

    def __init__(
        self,
        config: NetConfig | None = None,
        params: dict[str, np.ndarray] | None = None,
        *,
        seed: int = 0,
    ) -> None:
        self.config = config or NetConfig()
        if params is None:
            params = _init_params(self.config, np.random.default_rng(seed))
        self.params = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
        self._validate()

    # ------------------------------------------------------------------ shape

    def _expected_shapes(self) -> dict[str, tuple[int, ...]]:
        c = self.config
        d, h, v, k = c.d_model, c.hidden, c.vocab, c.context
        return {
            "tok_emb": (v, d),
            "pos_emb": (k, d),
            "Wq": (d, d),
            "Wk": (d, d),
            "Wv": (d, d),
            "Wo": (d, d),
            "W1": (d, h),
            "b1": (h,),
            "W2": (h, d),
            "b2": (d,),
            "Wout": (d, v),
            "bout": (v,),
        }

    def _validate(self) -> None:
        for name, shape in self._expected_shapes().items():
            if name not in self.params:
                raise ValueError(f"checkpoint is missing parameter {name!r}")
            if self.params[name].shape != shape:
                raise ValueError(
                    f"parameter {name!r} has shape {self.params[name].shape}, "
                    f"expected {shape}"
                )

    @property
    def num_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def copy(self) -> "ThinLM":
        return ThinLM(self.config, {k: v.copy() for k, v in self.params.items()})

    # --------------------------------------------------------------- forward

    def forward(self, tokens) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Run the net over a token sequence, returning logits and a cache.

        ``tokens`` is a 1-D sequence of at most ``config.context`` ids.
        Logits have shape (T, vocab): position t predicts the token after t.
        """
        p = self.params
        x = np.asarray(tokens, dtype=np.int64).reshape(-1)
        t = int(x.size)
        if t == 0:
            raise ValueError("need at least one token")
        if t > self.config.context:
            raise ValueError(
                f"sequence of {t} tokens exceeds context {self.config.context}"
            )

        d = self.config.d_model
        h = p["tok_emb"][x] + p["pos_emb"][:t]  # (T, D)

        q = h @ p["Wq"]
        k = h @ p["Wk"]
        v = h @ p["Wv"]

        scores = (q @ k.T) / math.sqrt(d)  # (T, T)
        mask = np.tril(np.ones((t, t), dtype=bool))
        scores = np.where(mask, scores, -np.inf)
        scores = scores - scores.max(axis=-1, keepdims=True)
        att = np.exp(scores)
        att /= att.sum(axis=-1, keepdims=True)

        o = att @ v
        h2 = h + o @ p["Wo"]

        pre = h2 @ p["W1"] + p["b1"]
        m = np.maximum(pre, 0.0)
        h3 = h2 + m @ p["W2"] + p["b2"]

        logits = h3 @ p["Wout"] + p["bout"]

        cache = {
            "x": x,
            "h": h,
            "q": q,
            "k": k,
            "v": v,
            "att": att,
            "o": o,
            "h2": h2,
            "pre": pre,
            "m": m,
            "h3": h3,
        }
        return logits, cache

    # -------------------------------------------------------------- backward

    def backward(
        self, cache: dict[str, np.ndarray], dlogits: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Backprop ``dlogits`` through a cached forward pass."""
        p = self.params
        g: dict[str, np.ndarray] = {}

        x = cache["x"]
        h = cache["h"]
        q = cache["q"]
        k = cache["k"]
        v = cache["v"]
        att = cache["att"]
        o = cache["o"]
        h2 = cache["h2"]
        pre = cache["pre"]
        m = cache["m"]
        h3 = cache["h3"]
        t, d = h.shape

        # logits = h3 @ Wout + bout
        g["Wout"] = h3.T @ dlogits
        g["bout"] = dlogits.sum(axis=0)
        dh3 = dlogits @ p["Wout"].T

        # h3 = h2 + m @ W2 + b2
        dh2 = dh3.copy()
        g["W2"] = m.T @ dh3
        g["b2"] = dh3.sum(axis=0)
        dm = dh3 @ p["W2"].T

        # m = relu(pre)
        dpre = dm * (pre > 0.0)
        g["W1"] = h2.T @ dpre
        g["b1"] = dpre.sum(axis=0)
        dh2 += dpre @ p["W1"].T

        # h2 = h + o @ Wo
        dh = dh2.copy()
        g["Wo"] = o.T @ dh2
        do = dh2 @ p["Wo"].T

        # o = att @ v
        datt = do @ v.T
        dv = att.T @ do

        # att = softmax(masked scores)
        dscores = att * (datt - (datt * att).sum(axis=-1, keepdims=True))
        scale = 1.0 / math.sqrt(d)
        dq = (dscores @ k) * scale
        dk = (dscores.T @ q) * scale

        g["Wq"] = h.T @ dq
        g["Wk"] = h.T @ dk
        g["Wv"] = h.T @ dv

        dh += dq @ p["Wq"].T
        dh += dk @ p["Wk"].T
        dh += dv @ p["Wv"].T

        # h = tok_emb[x] + pos_emb[:T]
        g["pos_emb"] = np.zeros_like(p["pos_emb"])
        g["pos_emb"][:t] = dh
        g["tok_emb"] = np.zeros_like(p["tok_emb"])
        np.add.at(g["tok_emb"], x, dh)

        return g

    # ----------------------------------------------------------------- loss

    def loss_and_grads(
        self,
        inputs,
        targets,
        weights=None,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Weighted next-token cross-entropy and its gradients.

        ``weights`` is per-position. With no weights this is mean CE (book
        sleep). With weights it is a mean over the weighted positions (policy
        gradient): the weights are advantages, so their magnitude survives
        while prompt-only positions (weight zero) do not dilute the step.
        """
        x = np.asarray(inputs, dtype=np.int64).reshape(-1)
        y = np.asarray(targets, dtype=np.int64).reshape(-1)
        if x.shape != y.shape:
            raise ValueError("inputs and targets must have the same length")

        logits, cache = self.forward(x)
        logits = logits - logits.max(axis=-1, keepdims=True)
        exp = np.exp(logits)
        z = exp.sum(axis=-1, keepdims=True)
        logp = logits - np.log(z)

        rows = np.arange(x.size)
        nll = -logp[rows, y]

        if weights is None:
            w = np.ones_like(nll)
            denom = float(max(x.size, 1))
        else:
            w = np.asarray(weights, dtype=np.float64).reshape(-1)
            if w.shape != nll.shape:
                raise ValueError("weights must match the number of positions")
            denom = float(max(np.count_nonzero(w), 1))

        loss = float((nll * w).sum() / denom)

        dlogits = exp / z
        dlogits[rows, y] -= 1.0
        dlogits *= (w / denom)[:, None]
        grads = self.backward(cache, dlogits)
        return loss, grads

    # --------------------------------------------------------------- sample

    def sample(
        self,
        prompt_ids,
        max_new: int,
        *,
        temperature: float = 0.8,
        top_k: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> list[int]:
        """Autoregressively sample ``max_new`` tokens after ``prompt_ids``."""
        if rng is None:
            rng = np.random.default_rng()
        ids = [int(t) for t in prompt_ids] or [BOS]
        for _ in range(max(0, int(max_new))):
            window = ids[-self.config.context :]
            logits, _ = self.forward(window)
            z = logits[-1].copy()
            if 0 <= BOS < z.size:
                z[BOS] = -np.inf
            if temperature <= 0:
                nxt = int(np.argmax(z))
            else:
                z = z / temperature
                if top_k is not None and 0 < top_k < z.size:
                    cut = np.partition(z, -top_k)[-top_k]
                    z[z < cut] = -np.inf
                z -= z.max()
                probs = np.exp(z)
                probs /= probs.sum()
                nxt = int(rng.choice(z.size, p=probs))
            ids.append(nxt)
        return ids

    # ------------------------------------------------------------ save/load

    def save(self, path: str | Path) -> Path:
        path = _checkpoint_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            config_json=np.array(json.dumps(self.config.to_dict())),
            format_version=np.array(FORMAT_VERSION),
            **self.params,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ThinLM":
        path = _checkpoint_path(path)
        with np.load(path, allow_pickle=False) as data:
            if "config_json" not in data.files:
                raise ValueError(f"{path} is not an slm-hatchery checkpoint")
            version = int(data["format_version"]) if "format_version" in data.files else 0
            if version != FORMAT_VERSION:
                raise ValueError(
                    f"checkpoint format {version} is not {FORMAT_VERSION}; "
                    "there is no migration fairy yet"
                )
            config = NetConfig.from_dict(json.loads(str(data["config_json"].item())))
            params = {
                name: np.array(data[name], dtype=np.float64)
                for name in data.files
                if name not in _META_KEYS
            }
        return cls(config, params)

    @classmethod
    def load_or_init(
        cls,
        path: str | Path,
        *,
        config: NetConfig | None = None,
        seed: int = 0,
    ) -> tuple["ThinLM", bool]:
        """Load weights, or hatch a fresh net if the file does not exist."""
        path = _checkpoint_path(path)
        if path.exists():
            return cls.load(path), False
        net = cls(config or NetConfig(), seed=seed)
        net.save(path)
        return net, True
