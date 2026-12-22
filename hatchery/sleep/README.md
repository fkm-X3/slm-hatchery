# Sleep

Bedtime is how you keep the kid. Every snapshot is a small, immutable record
of a moment: the weights, the config, the git state, and whatever you wanted
to remember about it.

The metaphor is exact enough to be useful: you can always go back to an
earlier child, but you cannot un-live what happened after. Fork instead of
editing. Revert instead of hoping.

## Layout

```
hatchery/sleep/
├── INDEX.md              # one line per snapshot, human-readable
├── current.json          # pointer to the snapshot the live weights came from
├── 2026-12-22/           # a snapshot
│   ├── manifest.json
│   └── weights.npz
├── 2026-12-22-2/         # same day, second bedtime
│   ├── manifest.json
│   └── weights.npz
└── first-fork/           # a branch made with `slm bedtime fork`
    ├── manifest.json
    └── weights.npz
```

Names default to `YYYY-MM-DD`, with `-2`, `-3`, ... appended when the day is
already taken. Pass `--name` when you want a name that means something.

## The manifest

`manifest.json` is the real artifact. Weights are replaceable; the manifest is
the memory.

```json
{
  "format": 1,
  "snapshot": "2026-12-22",
  "created_at": "2026-12-22T23:23:05+11:00",
  "parent": null,
  "note": "after first play",
  "weights": "weights.npz",
  "weights_sha256": "637e1b6bfa6a...",
  "params": 74305,
  "config": {
    "context": 128,
    "d_model": 64,
    "hidden": 128,
    "vocab": 257
  },
  "metrics": {
    "loss": 5.218
  },
  "git": {
    "commit": "ae810ca",
    "dirty": true
  }
}
```

- `weights` is a pointer, relative to the snapshot directory.
- `weights_sha256` identifies the exact bytes. Use it to tell "same file" from
  "same name".
- `parent` records a fork or a lineage you chose to write down.
- `metrics` is free-form. `slm bedtime --metric loss=5.2 --metric eval=0.31`.
- `git` may be `null` if you are not in a repository.

## Copied or pointed-at weights

By default `slm bedtime` copies the live weights into the snapshot. That is a
real backup and it is what you want before you break something.

`slm bedtime --no-copy` writes a manifest that points at the live
`hatchery/weights/current.npz` instead. That is a ledger, not a backup: if the
live weights move, the pointer moves with them. The hash in the manifest still
tells you what was there when you wrote it.

## current.json

The pointer to the live kid:

```json
{
  "snapshot": "2026-12-22",
  "manifest": "2026-12-22/manifest.json",
  "weights": "2026-12-22/weights.npz",
  "updated_at": "2026-12-22T23:23:05+11:00"
}
```

Paths in `current.json` are relative to `hatchery/sleep/`. A normal bedtime
updates it. A fork does not (a fork is not live). A revert does: after
restoring, `current.json` points at the snapshot you restored.

## Commands

```bash
slm bedtime                                  # snapshot the live weights
slm bedtime --note "before attention" \
            --metric loss=4.9 --name pre-attn
slm bedtime list                             # all snapshots, oldest first
slm bedtime fork 2026-12-22 --name try-lr-2x  # branch from a snapshot
slm bedtime compare 2026-12-22 try-lr-2x      # config, hash, metrics, weight L2
slm bedtime revert 2026-12-22                 # restore, guarding the current kid
slm bedtime revert 2026-12-22 --dry-run       # just show the plan
```

`revert` snapshots the current weights as `<date>-pre-revert` before restoring,
unless you pass `--no-guard`. The guard snapshot is your undo for the undo.

## Policy

- **Snapshots are immutable.** Do not edit a manifest or overwrite weights in a
  snapshot. Fork it.
- **Weights are gitignored by default.** Manifests and `INDEX.md` are tracked.
  If you want to version weights too, remove the ignore line and use
  git-lfs.
- **A snapshot with no note is still useful.** The hash and the date are
  enough to find it again. A note is for the person you will be later.
- **Compare before you revert.** The weights may be identical while the
  config, metrics, or git state are not.
