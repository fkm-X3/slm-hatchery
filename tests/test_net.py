"""The net earns its keep only if its hand-written gradients are right."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from slm_hatchery.net import NetConfig, ThinLM
from slm_hatchery.tokenizer import BOS, decode, encode


class NetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = NetConfig(context=8, d_model=4, hidden=6, vocab=257)
        self.net = ThinLM(self.config, seed=3)
        self.tokens = np.array([1, 4, 2, 8, 5])

    def test_gradient_check(self) -> None:
        _, grads = self.net.loss_and_grads(self.tokens[:-1], self.tokens[1:])
        eps = 1e-6
        indexes = {
            "tok_emb": (1, 0),
            "pos_emb": (0, 0),
            "Wq": (0, 0),
            "Wk": (0, 0),
            "Wv": (0, 0),
            "Wo": (0, 0),
            "W1": (0, 0),
            "b1": (0,),
            "W2": (0, 0),
            "b2": (0,),
            "Wout": (0, 0),
            "bout": (0,),
        }
        for name, index in indexes.items():
            param = self.net.params[name]
            original = float(param[index])
            param[index] = original + eps
            plus, _ = self.net.loss_and_grads(self.tokens[:-1], self.tokens[1:])
            param[index] = original - eps
            minus, _ = self.net.loss_and_grads(self.tokens[:-1], self.tokens[1:])
            param[index] = original
            numeric = (plus - minus) / (2 * eps)
            self.assertAlmostEqual(
                numeric,
                float(grads[name][index]),
                places=4,
                msg=f"gradient mismatch for {name}{index}",
            )

    def test_context_limit(self) -> None:
        with self.assertRaises(ValueError):
            self.net.forward(np.zeros(self.config.context + 1, dtype=int))

    def test_save_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.npz"
            self.net.save(path)
            loaded = ThinLM.load(path)
        self.assertEqual(loaded.config, self.net.config)
        for name, value in self.net.params.items():
            np.testing.assert_array_equal(loaded.params[name], value)

    def test_sampling_is_seeded_and_never_emits_bos(self) -> None:
        prompt = encode("hello")
        first = self.net.sample(
            prompt, 12, temperature=0.9, rng=np.random.default_rng(5)
        )
        second = self.net.sample(
            prompt, 12, temperature=0.9, rng=np.random.default_rng(5)
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first), len(prompt) + 12)
        self.assertTrue(all(token != BOS for token in first[len(prompt) :]))

    def test_byte_tokenizer_roundtrip(self) -> None:
        text = "a small kid\nwith a unicode heart: \u2665"
        self.assertEqual(decode(encode(text)), text)

    def test_loss_decreases_on_a_tiny_fit(self) -> None:
        opt_net = ThinLM(NetConfig(context=32, d_model=8, hidden=12, vocab=257), seed=0)
        tokens = encode("the little model woke up")
        before, _ = opt_net.loss_and_grads(tokens[:-1], tokens[1:])
        for _ in range(30):
            _, grads = opt_net.loss_and_grads(tokens[:-1], tokens[1:])
            for name, grad in grads.items():
                opt_net.params[name] -= 0.05 * grad
        after, _ = opt_net.loss_and_grads(tokens[:-1], tokens[1:])
        self.assertLess(after, before)


if __name__ == "__main__":
    unittest.main()
