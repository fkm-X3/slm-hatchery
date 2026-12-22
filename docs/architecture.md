# Architecture

## In one paragraph

`slm-hatchery` is a thin numpy language model plus a set of habits around it. The package holds the net, the optimizer, the rollout loop, book sleep, the dream log, and the bedtime snapshot tool. The `hatchery/` directory holds everything you decide: books, curricula, rubrics, environments, rewards, postmortems, and the history of the kid. The CLI wires the two together. Nothing else.

## Module map

| module | responsibility | grow it when |
| --- | --- | --- |
| `slm_hatchery/net.py` | one-block causal transformer, forward/backward, sampling, checkpoint I/O | the net is the bottleneck, not the data |
| `slm_hatchery/optim.py` | Adam, global gradient clipping | you can justify another optimizer |
| `slm_hatchery/tokenizer.py` | byte-level tokens + BOS | vocabulary is the bottleneck |
| `slm_hatchery/runner.py` | rollouts, reward scoring, advantage, one policy-gradient step | you need a real RL algorithm |
| `slm_hatchery/sleep.py` | Markdown chunking, book sleep, dream-log entry | your books stop fitting the default chunker |
| `slm_hatchery/rewards.py` | reward contract, three toy built-ins | your rubric is stable enough to automate |
| `slm_hatchery/bedtime.py` | snapshots, manifests, fork, revert, compare | you need real branching semantics |
| `slm_hatchery/dreamlog.py` | append-only Markdown entries | you outgrow one log file |
| `slm_hatchery/plugins.py` | `module:fn` / `file.py:fn` loading | you need a different hook convention |
| `slm_hatchery/paths.py` | where the hatchery is | you move things around |
| `slm_hatchery/cli.py` | `slm` subcommands | you add a verb |

## The net

```
tokens
  -> tok_emb + pos_emb
  -> one causal self-attention block (single head)
  -> residual + 2-layer MLP with ReLU
  -> residual + output projection
  -> logits
```

- **Context:** 128 tokens by default. Longer sequences are rejected; sampling slides a window.
- **Tokenizer:** UTF-8 bytes (0-255) plus BOS (256). Every Markdown file is in-vocabulary.
- **Params:** about 74k with the default `configs/hatchling.json`. A hatchling, on purpose.
- **Gradients:** written by hand and checked against finite differences in `tests/test_net.py`. If you change the math, the test is the contract.
- **Checkpoint:** a single `.npz` with a `config_json` string, a `format_version`, and one array per parameter.

This is not a good architecture. It is a readable one. Replace it when you know what you are replacing it with.

## Flows

### Sample

```
slm sample --prompt "..."
  -> load hatchery/weights/current.npz (or hatch one)
  -> encode prompt
  -> repeat: forward last context -> temperature/top-k -> sample -> append
  -> decode
```

### Book sleep

```
slm sleep book [paths]
  -> default paths: hatchery/books/*.md (minus README, _ files)
  -> chunker(text, max_tokens)          # hook, default heading-aware
  -> filter(chunk)                     # hook, default non-empty
  -> repeat times:
       for chunk:
         ids = encode(chunk)[:context + 1]
         loss, grads = net.loss_and_grads(ids[:-1], ids[1:])
         adam.step(grads)
  -> append dream-log entry
  -> save weights
```

Chunks are byte-sized, because the tokenizer is byte-sized. `--chunk-tokens` is therefore roughly bytes, not model tokens.

### RL play

```
slm run [prompt sources] [--reward ...]
  -> prompts: --prompt / --prompts-file / --curriculum / all curricula
  -> for each prompt, N rollouts:
       sample completion
       score every reward (sum = reward)
  -> advantages = reward - baseline (mean, group, or none)
  -> for each rollout:
       weights = 0 on prompt positions, advantage on completion positions
       accumulate loss_and_grads(inputs, targets, weights)
  -> average, clip by global norm, Adam step
  -> repeat steps
  -> save weights, append dream-log entry
```

There is no discounting, no value function, no KL penalty, and no ratio clipping. It is REINFORCE with a baseline. That is enough to move a 74k-parameter model and small enough to read in one sitting.

### Bedtime

```
slm bedtime
  -> load live weights (for config + param count)
  -> name = today or --name, with -2, -3 suffixes
  -> copy weights (default) or write a relative pointer (--no-copy)
  -> write manifest.json (hash, config, metrics, git state, parent)
  -> append INDEX.md
  -> update current.json
```

Fork copies a snapshot into a new directory and records `parent`. Revert restores live weights from a snapshot, first snapshotting the current state unless `--no-guard`. Compare reads two manifests and, when weights are available, computes per-parameter L2 distance.

## Memory

There are three kinds of memory, and they are not interchangeable:

| memory | file | answers |
| --- | --- | --- |
| the kid | `hatchery/weights/current.npz` | what it is right now |
| the diary | `hatchery/dreams/dream-log.md` | what happened, in order |
| the photograph | `hatchery/sleep/*/manifest.json` | what it was, and where the weights were |

Postmortems are the fourth: what you learned. Keep them.

## Extension points

- **Replace the net.** Keep the methods `forward`, `loss_and_grads`, `sample`, `save`, `load`, `num_params`, `config`. The runner does not care what is inside.
- **Replace the tokenizer.** The net only needs `VOCAB_SIZE` and the encode/decode calls in the runner and sleep. Keep BOS meaningful or nothing will stop.
- **Write hooks.** Chunker, filter, reward: plain callables addressed as `module:fn` or `file.py:fn`. See `docs/hooks.md`.
- **Add a reward.** Put it in `hatchery/rewards/`, document it in a rubric, pass it with `--reward`.
- **Add an environment.** Write the Markdown first. Implement only when the description stops changing.
- **Add a CLI verb.** `cli.py` is one argparse tree. Keep the command thin; put the logic in a module and test it without the parser.

## Deliberately missing

- A trainer abstraction, callbacks, and a config system with inheritance.
- A dataset loader, sharding, streaming, or a tokenizer trainer.
- An evaluation harness, leaderboard, or metric registry.
- Distributed anything, mixed precision, schedulers, checkpoint managers.
- Experiment tracking. The dream log and manifests are the tracker.
- A web UI.

Each of these is a real thing you may eventually need. None of them should be the first thing between you and a model that says something.

## If it gets big

The scaffold is meant to grow without being rewritten:

1. **Bigger net:** swap `net.py` for a multi-block implementation, keep the checkpoint format, raise `context`.
2. **Better tokenizer:** add a BPE file and a new `tokenizer.py`; keep `BOS` and `VOCAB_SIZE`.
3. **Real RL:** add a value head or PPO in `runner.py`; the hatchery documents do not change.
4. **More data:** a book can be any Markdown; add a chunker hook for other formats.
5. **More compute:** the numpy net is the thing to replace, not the loop around it.
6. **More people:** the manifest and dream log already record who did what, when, and from which weights.
