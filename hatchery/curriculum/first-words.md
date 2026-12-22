# Curriculum: first words

> The shortest honest path from babble to a finished sentence.

## Intent

Get the kid to produce short, complete, non-repeating continuations that
answer the prompt. Nothing clever yet. We are looking for the difference
between "more text" and "a thought that ends".

## Stage 0: babble

Say very little, then stop. The point is to hear what the freshly hatched net
does before we teach it anything.

### Prompts

- Once upon a time
- The little model woke up and
- Hello

### Reward signals

- `length_band` - keep completions in a human-sized band.
- `ends_clean` - prefer stopping at punctuation over stopping mid-word.

### Graduation

- [ ] Completions are at least sometimes shorter than `--max-new`.
- [ ] You have read twenty of them out loud.

## Stage 1: finish the thought

Prompts that beg for one specific kind of ending.

### Prompts

- The sun came up and the house
- She opened the door because
- A good sentence has a beginning, a middle, and

### Reward signals

- `ends_clean`
- `no_repeat_4gram`

### Graduation

- [ ] Most completions end with punctuation.
- [ ] Four-gram repetition is under your tolerance without a reward telling you so.

## Stage 2: manners

The hard part: knowing when to stop.

### Prompts

- Explain in one sentence why the sky is blue.
- Say goodnight.
- Name one thing you are bad at.

### Reward signals

- `length_band`
- `ends_clean`

### Graduation

- [ ] You would show the median completion to a stranger.

## Stage 3: read the primer

Before drilling more, sleep on `hatchery/books/primer.md` a few times. Some
of what looks like a policy problem is a vocabulary problem.

```bash
slm sleep book hatchery/books/primer.md --repeat 2
```

### Graduation

- [ ] Loss on the primer went down across a night.
- [ ] You snapshotted before and after (`slm bedtime`).
