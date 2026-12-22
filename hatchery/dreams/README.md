# Dreams

`dream-log.md` is the append-only record of every night: book sleeps, RL play,
and bedtime reverts. It is written by the tools and read by `slm dream`.

The point is not a dashboard. The point is that in three weeks you can ask
"when did it start repeating itself?" and have an answer that is not your
memory.

## Anatomy of an entry

```markdown
## 2026-12-22 23:22 - book sleep

- **books:** `hatchery/books/primer.md`
- **chunks:** 8 fed, 0 filtered
- **tokens:** 268
- **repeat:** 2
- **loss:** 5.632 -> 5.218 (mean 5.364)

### books

| book | chunks | fed | filtered | tokens | loss |
| --- | ---: | ---: | ---: | ---: | --- |
| `primer.md` | 7 | 8 | 0 | 268 | 5.63 -> 5.22 |
```

Entries are separated by `##` headings and read oldest-first. `slm dream`
prints the last few.

## Rules

- **Append-only.** Do not rewrite history. If an entry is wrong, add a
  correction below it.
- **Annotate with blockquotes.** A human note is `> note: ...`, not an edit.
- **Big lessons belong in a postmortem.** The dream log records what happened;
  the postmortem explains why it mattered.
- **The log is tracked by git by default.** It is small text and it is the
  kid's diary. If it gets noisy, split by month (`dream-log-2026-12.md`) and
  keep the year index in Markdown.

## Reading it well

Read for changes in shape, not single numbers:

- Loss that goes down while samples get worse: the net is fitting, the reward
  is lying.
- Reward that climbs while the completions get shorter and duller: reward
  hacking, probably length.
- A sudden jump in tokens fed with no jump in loss: you are sleeping on the
  same easy book too often.
