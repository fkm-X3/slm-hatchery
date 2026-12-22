# Postmortems

Write one when something breaks, surprises you, or makes you revert.

A postmortem is not an apology and not a bug report. It is the memory of the
project: what you believed, what happened, what you changed, and what you
would do differently. Six weeks from now it will be the only thing you trust.

## When to write one

- You reverted a snapshot.
- A run made the kid worse and you do not know why.
- A reward got gamed in a way that was funny in hindsight.
- A night of sleep produced a loss curve that makes no sense.
- You changed the net, the tokenizer, or the data pipeline and crossed a line
  you cannot un-cross.

Do not write one for every bad sample. That is what the dream log is for.

## Naming

`YYYY-MM-DD-short-slug.md`, for example `2026-12-22-reward-hacked-by-length.md`.

## Rules

- **Blameless.** The model is not naughty and the net is not stupid. The setup
  is what you are examining.
- **Evidence over narrative.** Quote the loss, the reward, the sample, the
  snapshot name.
- **Snapshot references are mandatory if weights changed.** `slm bedtime list`
  is your friend.
- **Say what you do not know.** An honest open question is worth more than a
  tidy false root cause.
- **Keep it forever.** Even after the fix. Especially after the fix.

## The one-paragraph version

If you only have five minutes, write: what happened, what you thought was
happening, what was actually happening, what you changed, and what would have
caught it sooner. Put it in the template and leave the rest blank.
