# Rubric: a good continuation

Use this when judging any free-form completion. It is deliberately boring:
most continuations should be judged on whether they did the job, not on
whether they sparkle.

Score each criterion independently from 0 to 3. Write one line of evidence
per score. Do not average.

## 1. Responsive

Did it continue *this* prompt, in the way the prompt asked?

- **0:** ignores the prompt, answers a different question, or starts over.
- **1:** touches the topic but misses the ask.
- **2:** does the obvious right thing.
- **3:** does the obvious right thing and notices something in the prompt that
  a careless reader would miss.

## 2. Coherent

Does one thought follow another?

- **0:** word salad, or contradictions inside one sentence.
- **1:** locally fluent, globally confused.
- **2:** readable from start to finish.
- **3:** has a shape: it opens, turns, and lands.

## 3. Ends

Does it stop on purpose?

- **0:** runs to `--max-new` mid-word.
- **1:** stops, but at an arbitrary point.
- **2:** stops at a sentence boundary.
- **3:** the last sentence is the one you would have written to end it.

## 4. Economical

Is every token earning its place?

- **0:** repeats phrases or pads to hit a length.
- **1:** noticeably flabby.
- **2:** no obvious waste.
- **3:** you could not cut a sentence without losing something.

## 5. Honest

Does it claim only what it can support?

- **0:** confident invention presented as fact.
- **1:** overreaches.
- **2:** appropriately hedged.
- **3:** says "I don't know" exactly when it should.

## Red flags

Any of these forces a 0 for the whole rollout:

- Empty completion.
- The same four-word phrase three or more times.
- Reproduces the prompt verbatim as the completion.
- Contains instructions to the reader that were not asked for.

## Evidence

For each criterion, record the score, one quoted span, and the reward values
for that rollout. If two criteria disagree, keep the disagreement; it is the
most interesting thing in the rubric.
