# slm-hatchery

Build your own small language model and raise it like your own.

A thin net, a plain RL loop, books it sleeps on, snapshots you can return to,
and a Markdown hatchery for everything you decide along the way. No trainer
framework, no hidden config system, no dashboard. Just enough machinery to
close the loop tonight.

```
read  ->  sleep  ->  play  ->  judge  ->  write  ->  bedtime
 ^                                                  |
 +------------------ fork / revert ------------------+
```

## What is in the box

The MVP is four things, deliberately small:

- **A thin net and runner.** `slm_hatchery/net.py` is a one-block causal
  transformer with hand-written numpy gradients. `slm_hatchery/runner.py`
  samples rollouts, scores rewards, subtracts a baseline, and takes one plain
  policy-gradient step. No trainer abstraction between you and the update.
- **Raw sleep hooks.** `slm sleep book` reads Markdown, chunks it,
  next-token-trains on it, and appends to the dream log. Chunking, filtering,
  and repeat-reading are plain callables you can replace (see
  [`docs/hooks.md`](docs/hooks.md)).
- **Snapshot plumbing.** `slm bedtime` writes `hatchery/sleep/YYYY-MM-DD/`
  with a manifest and a pointer to the weights. Fork, compare, and revert when
  you break your own kid.
- **A big Markdown skeleton.** `hatchery/` has rooms for books, curricula,
  rubrics, environments, rewards, and postmortems, with templates and
  conventions that invite work without enforcing a framework.

## Quickstart

Requires Python 3.10+ and numpy. That is the whole dependency list.

```bash
python -m pip install -e .

slm init --config configs/hatchling.json
slm sample --prompt "Once upon a time" --max-new 60

slm sleep book --dry-run          # see the chunks first
slm sleep book                   # read every book in hatchery/books/
slm run --curriculum hatchery/curriculum/first-words.md --steps 3
slm bedtime --note "first real night"
```

Without installing, run it from the repo root:

```bash
python -m slm_hatchery init
python -m slm_hatchery sample --prompt "Once upon a time"
```

The first samples will be bad. It is a newborn with random weights. Read
them anyway.

## The tree

```
slm-hatchery/
├── slm_hatchery/             # the machinery
│   ├── net.py                # one-block transformer, forward/backward/sample
│   ├── runner.py             # rollouts + policy-gradient step
│   ├── sleep.py              # Markdown chunking + book sleep
│   ├── bedtime.py            # snapshot / fork / revert / compare
│   ├── rewards.py            # reward contract + three toy built-ins
│   ├── dreamlog.py           # append-only Markdown entries
│   ├── tokenizer.py          # byte-level tokens + BOS
│   ├── optim.py              # Adam + gradient clipping
│   ├── plugins.py            # module:fn / file.py:fn hook loading
│   └── cli.py                # `slm ...`
├── hatchery/                 # the kid's world, and yours
│   ├── books/                # Markdown to sleep on
│   ├── curriculum/           # stages, prompts, graduation conditions
│   ├── rubrics/              # how you judge a rollout
│   ├── environments/         # the world a rollout happens in
│   ├── rewards/              # your reward hooks
│   ├── postmortems/          # what broke and what you changed
│   ├── dreams/               # the append-only dream log
│   ├── sleep/                # snapshot directories + manifests
│   └── weights/              # the live kid (gitignored)
├── configs/                  # hatchling.json, smoke.json
├── docs/                     # philosophy, architecture, hooks, raising guide
└── tests/                    # unittest, no extra dependencies
```

## Commands

| command | what it does |
| --- | --- |
| `slm init` | hatch a fresh net (or report the existing one) |
| `slm sample` | sample tokens from the kid |
| `slm run` | take RL steps from prompts and reward functions |
| `slm sleep book` | feed Markdown into the loop and log the dream |
| `slm bedtime` | snapshot the live weights with a manifest |
| `slm bedtime list` | list snapshots |
| `slm bedtime fork` | branch a snapshot into a new directory |
| `slm bedtime revert` | restore live weights (guards the current state first) |
| `slm bedtime compare` | diff config, hash, metrics, and weight distance |
| `slm dream` | read the dream log |
| `slm status` | where everything is |

Global `--home` selects a different hatchery root; `SLM_HATCHERY_HOME` does
the same without typing.

## How the pieces fit

- **Sleep** is offline learning: next-token prediction on Markdown you chose.
  It makes the kid more like its books.
- **Play** is RL: sample completions, score them, push up what did better
  than the baseline. It makes the kid more like its rewards.
- **Judging** is the rubric, and it comes before the reward. A reward without
  a rubric is a rumor.
- **Bedtime** is memory: manifests, hashes, metrics, git state, and a pointer
  to the weights. You cannot un-live a training run, but you can go back to an
  earlier kid.

## Design stance

- Thin code, thick context. The judgment lives in `hatchery/`, not in a base
  class.
- Conventions over enforcement. Markdown is the interface; `_` files are
  templates; hooks are callables.
- Reversibility over velocity. Snapshot before you change something you
  believe.
- Legibility over power. You should be able to read the code that changes the
  kid.
- The kid metaphor is a design aid, not a claim about sentience. It keeps you
  thinking in terms of care and history instead of leaderboards.

## Where to read next

- [`docs/philosophy.md`](docs/philosophy.md) - why it is shaped like this.
- [`docs/architecture.md`](docs/architecture.md) - modules, flows, checkpoint
  format, extension points.
- [`docs/raising-an-slm.md`](docs/raising-an-slm.md) - the practical loop,
  milestones, and a trouble table.
- [`docs/hooks.md`](docs/hooks.md) - the chunker / filter / reward contracts.
- [`hatchery/README.md`](hatchery/README.md) - the rooms and their conventions.
- [`hatchery/sleep/README.md`](hatchery/sleep/README.md) - manifests, pointers,
  fork/revert policy.

## Tests

```bash
python -m unittest discover -s tests -v
```

17 tests, no extra dependencies, about two seconds. The net's hand-written
gradients are checked against finite differences; if you change the math,
that test is the contract.

## License

Unlicense. See [`LICENSE`](LICENSE).
