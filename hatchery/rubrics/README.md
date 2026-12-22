# Rubrics

A rubric is how you decide whether a rollout was good before you know how to
turn that judgment into a number.

Rewards are cheap and gameable. Rubrics are slow and legible. Write the rubric
first, score a few dozen rollouts by hand, and only then decide which parts are
worth automating. A reward function without a rubric behind it is a rumor.

## Conventions

- One rubric per file, named for what it judges: `continuation.md`,
  `bedtime-story.md`, `tool-use.md`.
- `_template.md` is a template. The CLI and humans skip `_` files.
- Score criteria independently. Do not average them into a single number until
  you have to; the disagreement between criteria is the useful part.
- Every score gets evidence: a quote, a line number, a reason.
- Rubrics are allowed to be unfinished. A half-written rubric with three
  honest criteria beats a complete one you do not believe.

## How rubrics connect to the rest

```
rubric  ->  human scores  ->  reward function  ->  slm run --reward
   ^                                                   |
   +------------------- postmortem --------------------+
```

When you convert a rubric into a reward, keep the rubric as the spec and the
reward as an approximation. When they disagree, the rubric wins and the reward
gets fixed.

## Scoring

The default scale in these templates is 0-3:

| score | meaning |
| ---: | --- |
| 0 | broken, or violates a red flag |
| 1 | attempted, but a stranger would wince |
| 2 | acceptable: you would not hide it |
| 3 | good enough that you want to keep it |

Use another scale if you have a reason. Write the reason down.
