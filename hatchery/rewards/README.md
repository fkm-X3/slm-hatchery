# Rewards

A reward is any callable:

```python
def reward(prompt: str, completion: str) -> float: ...
```

That is the whole contract. The runner calls every reward for every rollout,
sums the scores, subtracts a baseline, and uses the result as the advantage.

## Built in

| name | what it does | what it misses |
| --- | --- | --- |
| `length_band` | 1.0 between 24 and 160 chars, sliding penalty outside | everything except length |
| `no_repeat_4gram` | penalizes repeated four-word grams | repetition that changes one word |
| `ends_clean` | prefers ending at punctuation | whether the ending is good |

```bash
slm run --prompt "Once upon a time" \
        --reward length_band --reward ends_clean
```

## Custom hooks

Address a hook as `module:fn` or `path/to/file.py:fn`:

```bash
slm run --prompt "Hello" --reward hatchery/rewards/length_band.py:reward
```

`hatchery/rewards/length_band.py` is a working example. Copy it, rename it,
change the function. No registration step.

## Designing rewards

- **Small and plural.** Several narrow rewards beat one giant reward you
  cannot debug.
- **Center them.** Advantages are what matter; a reward that is always 10 is
  noise. The runner subtracts a baseline, but scale still matters.
- **Read before you train.** Score a batch of rollouts by hand first. If the
  reward disagrees with your rubric on obvious cases, fix the reward, not the
  model.
- **Expect hacking.** The kid will find the shortest path to the score. Keep a
  rubric next to the reward and check both.
- **Reward the thing, not the proxy.** "Ends with punctuation" is a proxy for
  "finishes a thought". Say which one you mean in the docstring.
- **Negative rewards are fine.** Just remember they are also gradients.

## Where rewards live

- Toy built-ins: `slm_hatchery/rewards.py`.
- Your hooks: `hatchery/rewards/*.py`.
- The reasoning behind them: `hatchery/rubrics/*.md`.
- What went wrong: `hatchery/postmortems/*.md`.
