# Raising an SLM

A practical guide to the loop, in the order you will actually do it.

## The loop

```
read  ->  sleep  ->  play  ->  judge  ->  write  ->  bedtime
 ^                                                  |
 +------------------ fork / revert ------------------+
```

Every command is one edge of that loop. The point is to close it often.

## Day one

```bash
python -m pip install -e .
slm init
slm sample --prompt "Once upon a time" --max-new 40
```

The first sample will be bad. It is a newborn with random weights. Read it anyway. You are listening for the difference between "bad in an interesting way" and "bad in a broken way".

Take the first bedtime before you do anything else:

```bash
slm bedtime --note "day one, fresh hatch" --name fresh
```

Now you have a way back to the beginning. That is the most valuable snapshot you will ever take.

## Feeding

Books go in `hatchery/books/`. One topic per file, Markdown, whole things rather than fragments. `primer.md` is the first meal.

You do not need a large corpus to start. You need a text you believe in and a way to tell whether sleeping on it helped.

## Sleeping

```bash
slm sleep book                                  # all books
slm sleep book hatchery/books/primer.md          # one book
slm sleep book --repeat 2 --lr 5e-4              # read twice, gentler
slm sleep book --dry-run                        # inspect chunks first
```

Habits that pay off:

- **Dry-run before a new book.** Look at the chunks. If the chunker is cutting in stupid places, fix the chunker or the book, not the learning rate.
- **One book at a time when you are learning.** Mixed books make mixed evidence.
- **Watch the loss, not just the last number.** A night that starts at 5.6 and ends at 5.2 is different from a night that bounces 5.6 -> 4.1 -> 5.9.
- **Snapshot before and after.** `slm bedtime` is cheap; regret is not.
- **Repeat-read deliberately.** `--repeat 2` is exposure, not magic. It also doubles the chance of overfitting to one text.

Book sleep is offline training. It makes the kid more like its books. It does not make it good at following instructions; that is play.

## Playing

```bash
slm run --prompt "Once upon a time" --steps 3
slm run --curriculum hatchery/curriculum/first-words.md --steps 5
slm run --prompt "Say goodnight." --reward length_band --reward ends_clean
```

What the knobs mean:

- **`--rollouts`**: samples per prompt. More rollouts give a better baseline estimate and cost more.
- **`--baseline mean|group|none`**: what "average" means. `group` is better when prompts differ in difficulty.
- **`--lr`**: the loudness of the update. Start at `1e-3`; if samples collapse into repetition, lower it.
- **`--max-new`**: how long a completion may be. Keep it near the length you actually want.
- **`--temperature` / `--top-k`**: how you sample. The gradient follows the policy, but what you *see* is what you sampled. High temperature gives more variety and noisier returns.
- **`--reward`**: repeatable, summed. Use two or three narrow ones instead of one vague one.

The whole RL step is REINFORCE with a baseline. If the reward does not spread, the advantages are near zero and nothing moves. Check the reward min/max on the printed line before blaming the learning rate.

## Judging

Numbers first, then eyes.

1. Read `hatchery/rubrics/default.md` (or your own).
2. Score twenty rollouts by hand. Write evidence.
3. Compare the scores to the reward values.
4. If they disagree on obvious cases, fix the reward before training more.

A reward that disagrees with your rubric is a reward that will teach the wrong lesson efficiently.

## Writing it down

- **Dream log:** automatic, append-only. Read it with `slm dream --tail 5`.
- **Postmortem:** when something breaks, surprises you, or makes you revert. Template in `hatchery/postmortems/_template.md`.
- **Curriculum edits:** commit them with the run that motivated them.
- **Manifest notes:** one line at bedtime. "before attention", "after reward fix", "reverted the length disaster".

Six weeks from now these notes are the project.

## Bedtime

```bash
slm bedtime --note "after first-words stage 1" --metric loss=4.91
slm bedtime --name before-attention
slm bedtime list
slm bedtime compare 2026-12-20 2026-12-22
slm bedtime fork 2026-12-20 --name try-lower-lr
slm bedtime revert 2026-12-20
```

Rules of the bedroom:

- Snapshot before any change you believe in.
- Fork instead of editing a snapshot.
- Compare before you revert; identical weights with different metrics is a different story than moved weights.
- Revert guards the current state first. Trust the guard, or use `--no-guard` and accept the consequences.

## A week in the life

A realistic small-model week, not a maximally efficient one:

| day | work |
| --- | --- |
| Mon | read a book, sleep on it, snapshot, sample badly |
| Tue | write a curriculum stage and a rubric for it |
| Wed | run the stage, score 20 rollouts by hand, fix a reward |
| Thu | run again with the fixed reward, compare to Wednesday's snapshot |
| Fri | reward hacking shows up; write a postmortem, revert to Wednesday |
| Sat | fork, try a smaller learning rate, keep whichever is better |
| Sun | update the curriculum with what you learned; take a long bedtime |

The most common mistake is skipping the judging and writing steps and then wondering why the kid got worse.

## Milestones

Rough order, not a promise:

- **Babble:** it emits bytes. They may not be words.
- **First sentence:** a coherent clause that ends on its own.
- **First answer:** it responds to the prompt instead of continuing the document.
- **First refusal:** "I don't know" where it is true.
- **First useful output:** you kept it.
- **First regression caught by a snapshot:** you are now doing this properly.

## The trouble table

| symptom | likely cause | try |
| --- | --- | --- |
| Loss falls, samples get worse | reward or data is teaching the wrong thing | reread the rubric, rescore samples, compare snapshots |
| Reward climbs, completions get short and dull | reward hacking (often length) | add `ends_clean`/`no_repeat_4gram`, inspect length distribution |
| Everything repeats | overtraining, high lr, low diversity | lower lr, revert, feed different books |
| Forgetting after a night of sleep | lr too high or too many repeats | lower lr, snapshot before, compare per-parameter moves |
| RL does nothing | advantages near zero or reward scale tiny | check reward spread, more rollouts, `--baseline group`, higher lr |
| Weights explode | lr too high | revert, lower lr, keep gradient clipping |
| Cannot reproduce a run | no seed, changed curriculum, changed net | pass `--seed`, snapshot first, note the change |
| Dream log unreadable | it is one giant file | split by month, keep an index |
| Snapshot weights missing | `--no-copy` pointer moved | use the manifest as ledger, or fork from a copied snapshot |

## Growing up

Scale the smallest thing that is actually the bottleneck:

1. **Data and prompts** before architecture. A better book beats a bigger net at this size.
2. **Context** before depth. If it cannot hold the thought, more layers will not help.
3. **Net size** before RL cleverness. A 74k model can only learn so much politeness.
4. **RL algorithm** (value baseline, PPO, KL) when plain REINFORCE is demonstrably the limiter.
5. **Tokenizer** when bytes are visibly wasteful.
6. **Evaluation** when you can no longer tell by reading twenty samples.

The scaffold does not change when you do these. `net.py`, `tokenizer.py`, `runner.py` are the seams.

## Ten rules

1. Snapshot before you change something you believe.
2. One change at a time.
3. Read twenty samples before you trust a number.
4. Reward what you can defend in a sentence.
5. Keep a control run.
6. Never train on the thing you judge with.
7. Write the postmortem while it still hurts.
8. If the reward and the rubric disagree, the rubric wins.
9. Bedtime is cheaper than regret.
10. Feed it things you would read.
