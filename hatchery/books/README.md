# Books

Markdown you want the kid to read slowly.

A book is not a dataset. It is a text you chose, in an order someone chose,
with structure worth keeping. `slm sleep book` chunks it, predicts the next
byte of each chunk, and takes a step.

## What makes good food

- **Whole things.** An essay, a manual, a story, a field guide. Coherent
  long-form text teaches continuity that a pile of tweets cannot.
- **Your own writing.** The kid should sound like the house it lives in.
- **Honest difficulty.** Mix easy prose with dense reference material. Do not
  only feed it poetry and then wonder why it cannot answer a question.
- **Repetition is a choice.** `--repeat 2` reads the same book twice. That is
  sometimes what you want; it is never neutral.

## Conventions

- One topic per file.
- Keep the title as a level-1 heading; the chunker keeps headings with what
  follows them.
- Fenced code is allowed. It is just text.
- `README.md` and `_*.md` are skipped when you run `slm sleep book` with no
  paths. Pass a file explicitly if you mean it.

## Example

`primer.md` is the default first meal: a short, plain text about being a small
model in a hatchery. Read it yourself before you feed it to anyone.
