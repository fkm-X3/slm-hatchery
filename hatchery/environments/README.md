# Environments

An environment is the world a rollout happens in: the prompts it sees, the
rewards it feels, the budget it has, and the conditions under which the
episode stops.

This is a page, not a class. There is no base class to inherit and no registry
to join. Write down the world in Markdown; implement the parts you need.

## What the MVP actually runs

`slm run` implements a small slice:

| idea | today |
| --- | --- |
| prompt source | `--prompt`, `--prompts-file`, `--curriculum`, or all curricula |
| reward | `--reward` (built-in or a Python hook), summed |
| budget | `--max-new` tokens per rollout |
| stop condition | max tokens (the net's context window also bounds it) |
| tools | none |
| observation | the prompt text only |
| episode | one prompt, one completion |

Everything else in the template is a place to write down what you mean before
you build it. That is on purpose. An environment you can describe is easier to
implement than one you can only feel.

## Conventions

- One environment per file, named for the world: `first-words.md`,
  `code-review.md`, `bedtime-story.md`.
- `_template.md` is a template.
- Link the curriculum, rubric, and reward hooks the environment expects.
- Keep a "known failure modes" section. You will fill it in whether you want
  to or not; better to have a place for it.

## When to build something

When you have run the same ad-hoc command three times, or when a curriculum
and a rubric have stabilized enough that the prompt source and the reward are
no longer the interesting part. Then the environment is ready to become code.

Until then, Markdown is the implementation.
