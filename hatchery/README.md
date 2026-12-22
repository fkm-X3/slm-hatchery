# The hatchery

This is the living side of the repo. `slm_hatchery/` is the machinery; this
directory is the kid's world: what it eats, what it is asked, how it is judged,
and what you remember afterward.

Nothing in here is required. The tools will happily run with an empty
hatchery. But a model raised on nothing but defaults will act like it.

## Rooms

| Room | What goes here | Read by |
| --- | --- | --- |
| `books/` | Long-form Markdown to sleep on | `slm sleep book` |
| `curriculum/` | Staged prompts, drills, and graduation notes | `slm run --curriculum`, or `slm run` with no prompt flags |
| `rubrics/` | Human-readable standards for a good answer | You, and future reward functions |
| `environments/` | The world a rollout happens in: prompts, rewards, budget, stop rules | `slm run` (only prompts + rewards today) |
| `rewards/` | Python reward hooks | `slm run --reward path.py:fn` |
| `postmortems/` | What broke, why, and what you changed | You, six weeks later |
| `dreams/` | Append-only log of every night | `slm dream` |
| `sleep/` | Bedtime snapshots and manifests | `slm bedtime list` |
| `weights/` | The live weights (`current.npz`) | Everything |

## Conventions

These are conventions, not enforcement.

- **Markdown is the interface.** Every room is readable without the CLI.
- **Files starting with `_` are templates or scratch.** Tools skip them.
- **Dated artifacts are `YYYY-MM-DD-slug.md`.** Postmortems, mostly.
- **Snapshots are immutable.** If you want to change one, fork it.
- **The dream log is append-only.** Annotate with `>` blockquotes if you must
  comment; do not rewrite what happened.
- **Hooks are plain callables.** Address them as `module:fn` or
  `path/to/file.py:fn`. No registration, no decorators.
- **A curriculum's machine-readable part is a `## Prompts` section with
  bulleted lines.** Everything else in the file is for the human.

## A healthy loop

```
read a book  ->  sleep  ->  play  ->  judge  ->  write it down  ->  bedtime
     ^                                                              |
     +------------------------ fork or revert ----------------------+
```

The point is not to automate yourself out of the loop. The point is to make
the loop cheap enough that you actually close it.
