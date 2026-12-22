"""Playing: rollouts and one plain policy-gradient step.

The whole RL loop is: sample completions, score them, subtract a baseline,
push up the log-probability of better-than-average tokens and down the rest.
No value network, no GAE, no PPO clipping. Add those when you can explain why.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .net import ThinLM
from .optim import Adam, clip_grad_norm
from .rewards import RewardSpec, score
from .tokenizer import decode, encode


@dataclass
class Rollout:
    prompt: str
    completion: str
    prompt_ids: list[int]
    completion_ids: list[int]
    scores: dict[str, float]
    reward: float


@dataclass
class StepStats:
    step: int
    rollouts: list[Rollout]
    baseline: float
    grad_norm: float
    reward_mean: float
    reward_min: float
    reward_max: float
    completion_mean: float


def make_rollout(
    net: ThinLM,
    prompt: str,
    rewards: list[RewardSpec],
    *,
    max_new: int,
    temperature: float,
    top_k: int | None,
    rng: np.random.Generator,
) -> Rollout:
    prompt_ids = encode(prompt)
    ids = net.sample(
        prompt_ids,
        max_new,
        temperature=temperature,
        top_k=top_k,
        rng=rng,
    )
    completion_ids = ids[len(prompt_ids) :]
    completion = decode(completion_ids)
    scores = score(rewards, prompt, completion)
    return Rollout(
        prompt=prompt,
        completion=completion,
        prompt_ids=prompt_ids,
        completion_ids=completion_ids,
        scores=scores,
        reward=float(sum(scores.values())),
    )


def _baselines(rewards: np.ndarray, prompts: list[str], mode: str) -> np.ndarray:
    if mode == "none":
        return np.zeros_like(rewards)
    if mode == "mean":
        return np.full_like(rewards, float(rewards.mean()))
    if mode == "group":
        groups: dict[str, list[int]] = defaultdict(list)
        for i, prompt in enumerate(prompts):
            groups[prompt].append(i)
        out = np.zeros_like(rewards)
        for indexes in groups.values():
            out[indexes] = float(rewards[indexes].mean())
        return out
    raise ValueError(f"unknown baseline {mode!r}")


def rl_step(
    net: ThinLM,
    opt: Adam,
    prompts: list[str],
    rewards: list[RewardSpec],
    *,
    step: int = 1,
    rollouts_per_prompt: int = 2,
    max_new: int = 48,
    temperature: float = 0.8,
    top_k: int | None = None,
    rng: np.random.Generator | None = None,
    baseline: str = "mean",
    max_grad_norm: float | None = 1.0,
) -> StepStats:
    if not prompts:
        raise ValueError("need at least one prompt")
    if rng is None:
        rng = np.random.default_rng()

    batch: list[Rollout] = []
    for prompt in prompts:
        for _ in range(max(1, int(rollouts_per_prompt))):
            batch.append(
                make_rollout(
                    net,
                    prompt,
                    rewards,
                    max_new=max_new,
                    temperature=temperature,
                    top_k=top_k,
                    rng=rng,
                )
            )

    reward_array = np.array([r.reward for r in batch], dtype=np.float64)
    base_array = _baselines(
        reward_array, [r.prompt for r in batch], baseline
    )
    advantages = reward_array - base_array

    total_grads = {name: np.zeros_like(value) for name, value in net.params.items()}
    for rollout, advantage in zip(batch, advantages):
        if abs(float(advantage)) < 1e-12:
            continue
        sequence = rollout.prompt_ids + rollout.completion_ids
        inputs = np.asarray(sequence[:-1], dtype=np.int64)
        targets = np.asarray(sequence[1:], dtype=np.int64)
        weights = np.zeros(targets.size, dtype=np.float64)
        # Position len(prompt)-1 predicts the first completion token.
        weights[len(rollout.prompt_ids) - 1 :] = advantage

        # The net only ever sees a context window; keep the same window here.
        if inputs.size > net.config.context:
            inputs = inputs[-net.config.context :]
            targets = targets[-net.config.context :]
            weights = weights[-net.config.context :]

        _, grads = net.loss_and_grads(inputs, targets, weights)
        for name in total_grads:
            total_grads[name] += grads[name]

    count = float(max(len(batch), 1))
    for name in total_grads:
        total_grads[name] /= count

    total_grads, grad_norm = clip_grad_norm(total_grads, max_grad_norm)
    opt.step(total_grads)

    return StepStats(
        step=step,
        rollouts=batch,
        baseline=float(base_array.mean()),
        grad_norm=grad_norm,
        reward_mean=float(reward_array.mean()),
        reward_min=float(reward_array.min()),
        reward_max=float(reward_array.max()),
        completion_mean=float(np.mean([len(r.completion_ids) for r in batch])),
    )


def run_steps(
    net: ThinLM,
    opt: Adam,
    prompts: list[str],
    rewards: list[RewardSpec],
    *,
    steps: int,
    **kwargs,
) -> list[StepStats]:
    stats: list[StepStats] = []
    for step in range(1, max(0, steps) + 1):
        stats.append(rl_step(net, opt, prompts, rewards, step=step, **kwargs))
    return stats
