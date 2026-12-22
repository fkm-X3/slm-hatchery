# Environment: <name>

> One line: what world is this?

<!--
Describe the world before you build it. The MVP runner only uses prompt
source, rewards, and max tokens; the rest is a contract for later.
-->

## Intent

<!-- What behavior is this environment supposed to shape? -->

## Prompt source

<!-- Where do prompts come from? Curriculum file, prompts file, generated? -->

- Source:
- Count:
- Distribution (short/long, easy/hard, clean/messy):

## Rewards

<!-- Name each reward, its weight (the runner sums them), and what it misses. -->

| reward | source | expected to miss |
| --- | --- | --- |
| | | |

## Budget

- Max new tokens:
- Max steps / episodes:
- Wall-clock or compute budget:

## Stop conditions

<!-- Beyond max tokens. Newline? A sentinel? A tool result? -->

- 

## Observation and tools

<!-- What does the model see? What can it do? The MVP has no tools. -->

- Observation:
- Tools:
- Sandbox / safety:

## Known failure modes

<!-- Fill this in as you learn. Link postmortems. -->

- 

## Notes

<!-- Hunches, open questions, links to snapshots. -->
