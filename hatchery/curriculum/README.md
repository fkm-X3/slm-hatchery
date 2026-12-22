# Curriculum

A curriculum is a path through prompts, not a schema.

It can be one file with five bullets, or a stage-by-stage syllabus with
materials, reward notes, and graduation criteria. The tools only agree on one
small thing: **a heading containing `Prompts` opens a section, and bulleted
lines in that section are prompts.** Everything else is prose for the human.

Multiple `### Prompts` sections are fine, one per stage. `slm run` with no
prompt flags reads every non-template curriculum file and collects them in
order.

## A useful shape

1. **Exposure** - show the kid the kind of thing you want.
2. **Drill** - repeat the same skill with variations.
3. **Judgment** - give it prompts with no single right answer and read them.
4. **Graduation** - state the exit condition in advance, or you will never
   leave this stage.

## Writing one

- Lead with intent: what is this stage for?
- Keep prompts short enough that the completion is the interesting part.
- Pair each stage with the reward signals you actually intend to use. If you
  cannot name them, you are not ready to run the stage.
- Write the graduation condition before you start. "Feels better" is not a
  condition.
- Date your edits mentally; curricula are living documents.

## Running one

```bash
slm run --curriculum hatchery/curriculum/first-words.md --steps 5
slm run --curriculum hatchery/curriculum/first-words.md \
        --reward length_band --reward hatchery/rewards/length_band.py:reward
```

If you pass `--prompt`, the curriculum is ignored for that invocation. If you
pass both `--curriculum` and `--prompt`, the prompts are merged and
deduplicated.

## Anti-patterns

- A giant list of prompts with no intent.
- A curriculum that never graduates.
- A reward rubric that lives only in your head.
- Editing a stage mid-run and then comparing metrics across the edit. Snapshot
  first, or you will learn the wrong lesson.
