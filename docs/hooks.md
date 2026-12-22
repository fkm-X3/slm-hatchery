# Hooks

A hook is a plain callable loaded by name. That is the entire plugin system.

## How hooks are resolved

```
length_band                         # a built-in reward name
hatchery.rewards:length_band        # importable module:attribute
hatchery/rewards/length_band.py:reward   # file path:attribute
```

`module:fn` uses normal Python imports, so the module must be importable from where you run the command. `file.py:fn` loads the file directly by path, which is what you want for hooks that live in the hatchery.

There is no registry, no decorator, and no entry point. If Python can find it and it is callable, it is a hook.

## Chunker

Used by `slm sleep book --chunker`.

```python
def chunker(text: str, max_tokens: int) -> Iterable[str]:
    ...
```

- `text` is the whole book, already read as UTF-8.
- `max_tokens` is your own budget in byte-tokens (the tokenizer is byte-level).
- Yield chunks in the order you want them read. Empty chunks are filtered by the default filter anyway, but do not rely on it.
- Keep chunks at or below `max_tokens` when you can. Longer chunks are truncated to the net's context, which silently drops the tail.

Example: split on horizontal rules instead of headings.

```python
# my_hooks/split_on_rules.py
import re

def chunk(text, max_tokens):
    for part in re.split(r"\n---+\n", text):
        part = part.strip()
        while len(part.encode("utf-8")) > max_tokens:
            yield part[:max_tokens]
            part = part[max_tokens:]
        if part:
            yield part
```

```bash
slm sleep book hatchery/books/primer.md \
    --chunker my_hooks/split_on_rules.py:chunk
```

Hooks can live anywhere. Put them in the hatchery if you want them versioned
with the kid.

## Filter

Used by `slm sleep book --filter`.

```python
def keep(chunk: str) -> bool:
    ...
```

Return `True` to feed the chunk, `False` to skip it. `--min-chars` is sugar for a length filter; an explicit `--filter` wins.

Example: skip code fences and very short fragments.

```python
def prose_only(chunk):
    return len(chunk) >= 40 and "```" not in chunk
```

## Reward

Used by `slm run --reward`.

```python
def reward(prompt: str, completion: str) -> float:
    ...
```

- Higher is better.
- Return a float, not a bool and not `None`.
- Several rewards are allowed; the runner sums them.
- Keep them cheap: they run once per rollout.
- Raise loudly on bad input. The runner wraps the exception with the reward's name.

Example: reward answers that mention a word from the prompt.

```python
def echo_prompt(prompt, completion):
    words = {w.lower().strip(".,!?") for w in prompt.split() if len(w) > 3}
    if not words:
        return 0.0
    hits = sum(1 for w in words if w in completion.lower())
    return hits / len(words)
```

## Curriculum prompts

Not a callable, but a convention the runner understands:

```markdown
### Prompts

- Once upon a time
- The little model woke up and
```

Any heading containing the word `Prompts` opens a section. Bulleted lines until the next heading are prompts. All such sections in a file are collected in order.

## Rules for hooks

- **Deterministic when you can.** A reward with randomness makes runs incomparable.
- **No hidden global state.** If a hook needs memory, pass it in or make a class with `__call__`.
- **Return the documented type.** `Iterable[str]`, `bool`, `float`.
- **Fail loudly.** A swallowed exception is a silent curriculum.
- **Stay small.** If a hook needs a config file and three helpers, it wants to be a module in `slm_hatchery/` or a proper script.
- **Trust matters.** Hooks are imported and executed. Only run hook files you wrote or read.
