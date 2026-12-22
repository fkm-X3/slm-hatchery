# Philosophy

## The short version

A small language model is not a product you ship. It is a thing you are responsible for while it becomes something. That framing is not a gimmick; it decides what the tools optimize for.

If you are raising something, you want:

- **Legibility over power.** You should be able to read the code that changes the kid.
- **Reversibility over velocity.** You should be able to go back.
- **Memory over metrics.** You should know what happened, not just the last number.
- **Context over framework.** The judgment lives in the hatchery, not in a base class.

That is the whole design.

## Thin tools, thick context

The Python in `slm_hatchery/` is deliberately small: a one-block net with hand-written numpy gradients, a plain policy-gradient step, a chunker, a snapshot tool, and a CLI. There is no trainer abstraction to learn, because the first thing a framework does is hide the thing you need to see.

The context is where the work lives: curricula, rubrics, books, environments, postmortems, and the dream log. Those are Markdown because Markdown is the one format that is equally readable by you, by git, and by the model you are raising.

Thin code is not less serious. It is code that expects you to be in the room.

## Sleep is offline learning

"Book sleep" is next-token training on text you chose. It is called sleep because that is what it is for the kid: consolidation, not performance. You read a book, the weights move toward it, and the dream log records what happened.

The hooks are raw on purpose. Chunking, filtering, and repeat-reading are choices about what the kid is exposed to, and those choices should be yours, visible, and replaceable. The default chunker is sensible. It is not sacred.

## Play is reinforcement learning

A rollout is a prompt, a completion, and a score. A reward is a small function that says "more like this". The advantage is the score minus a baseline. The update pushes up the tokens that did better than average and down the rest.

No value network. No clipping. No GAE. When you can explain why you need one, add it. Until then, every abstraction you add is a thing you will have to debug at 2am while the kid says something strange.

## Bedtime is memory

The most common way to lose a small model project is not a bad architecture. It is irreversibility: you change something, it gets worse, and you cannot get back. So every meaningful state gets a snapshot with a manifest and a pointer to the weights.

A snapshot is a photograph, not a branch you can edit. Fork it if you want to explore. Revert if you want to go home. The guard snapshot on revert exists because "go home" should itself be undoable.

## Conventions, not enforcement

There is no schema for a curriculum, no base class for an environment, no registry for rewards. There are conventions:

- Markdown is the interface.
- `_` files are templates.
- `## Prompts` bullets are prompts.
- Hooks are callables addressed by name.
- The dream log is append-only.
- Snapshots are immutable.

If a convention stops helping, change it in a pull request and update the docs. That is cheaper than a migration.

## The metaphor, honestly

The kid framing is a design aid: it keeps you thinking in terms of care, history, and responsibility instead of benchmarks. It is not a claim that the model is a person. It is a claim that you will make better decisions about a thing you have to live with than about a thing you can throw away.

You do not have to talk to it like a child. You do have to remember that you are the one who chose what it ate.

## What we are optimizing for

1. **Momentum.** A loop you can close tonight beats a pipeline you will finish next month.
2. **Legibility.** If you cannot explain a change to a stranger, you will not be able to explain it to yourself in a week.
3. **Reversibility.** The cost of an experiment should be one snapshot, not one regret.
4. **Honesty.** The dream log records what happened. The postmortem records what you learned. Neither is a marketing surface.

## What this is not

- Not a benchmark harness.
- Not a pretraining pipeline for a serious base model.
- Not a framework you build a company on.
- Not a substitute for reading the papers you are imitating.

It is a hatchery: a small, warm, well-documented place where something gets bigger than it was.
