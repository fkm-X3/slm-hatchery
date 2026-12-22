"""The command line: small verbs for raising a small model."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from . import bedtime, runner, sleep
from .dreamlog import DreamEntry, append_dream, read_dreams
from .net import NetConfig, ThinLM
from .optim import Adam
from .paths import Hatchery
from .plugins import load_callable
from .rewards import load_reward
from .tokenizer import decode, encode


# --------------------------------------------------------------------- helpers


def _root(args) -> Hatchery:
    if getattr(args, "home", None):
        return Hatchery(Path(args.home).expanduser().resolve())
    return Hatchery.locate()


def _load_config(path: str | None) -> tuple[NetConfig, int]:
    if not path:
        return NetConfig(), 0
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return NetConfig.from_dict(data), int(data.get("seed", 0))


def _open_net(args, hatchery: Hatchery, *, force: bool = False) -> tuple[ThinLM, bool]:
    config, config_seed = _load_config(getattr(args, "config", None))
    seed = getattr(args, "seed", None)
    if seed is None:
        seed = config_seed
    hatchery.ensure()
    if force or not hatchery.weights_file.exists():
        net = ThinLM(config, seed=seed)
        net.save(hatchery.weights_file)
        return net, True
    return ThinLM.load(hatchery.weights_file), False


def _rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed)


def _prompts_from_curriculum(path: Path) -> list[str]:
    """Collect bullets from every Prompts section, at any heading level.

    A heading that contains 'Prompts' opens a section; any other heading
    closes it. Everything else in the file is for the human.
    """
    prompts: list[str] = []
    in_prompts = False
    for line in path.read_text(encoding="utf-8").splitlines():
        heading = re.match(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$", line)
        if heading:
            in_prompts = bool(
                re.search(r"\bprompts\b", heading.group(1), re.IGNORECASE)
            )
            continue
        if in_prompts:
            match = re.match(r"^\s*[-*]\s+(.*\S)\s*$", line)
            if match:
                prompts.append(match.group(1))
    return prompts


def _resolve_prompts(args, hatchery: Hatchery) -> list[str]:
    prompts: list[str] = list(args.prompt or [])

    for name in args.prompts_file or []:
        for line in Path(name).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                prompts.append(line)

    for name in args.curriculum or []:
        prompts.extend(_prompts_from_curriculum(Path(name)))

    if not prompts:
        for path in sorted(hatchery.curriculum.glob("*.md")):
            if path.name.startswith("_"):
                continue
            prompts.extend(_prompts_from_curriculum(path))

    seen: set[str] = set()
    unique = []
    for prompt in prompts:
        if prompt not in seen:
            seen.add(prompt)
            unique.append(prompt)
    if not unique:
        raise SystemExit(
            "no prompts found. pass --prompt, --prompts-file, or --curriculum "
            "(curriculum files need a '## Prompts' section)"
        )
    return unique


def _parse_metrics(items: list[str] | None) -> dict:
    metrics: dict = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--metric expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        try:
            parsed: float | str = float(value)
        except ValueError:
            parsed = value
        metrics[key] = parsed
    return metrics


def _print_compare(result: dict) -> None:
    a, b = result["a"], result["b"]
    print(f"A: {a['snapshot']}  {a.get('note') or ''}")
    print(f"B: {b['snapshot']}  {b.get('note') or ''}")
    print(f"same config:  {result['same_config']}")
    print(f"same weights: {result['same_weights']}")
    if result["param_l2"] is not None:
        print(
            f"weight L2:    {result['param_l2']:.6f}  "
            f"(max |delta| {result['param_max_abs']:.6f})"
        )
        for name, norm in result["top_moves"]:
            print(f"  {name:<10} {norm:.6f}")
    for key, delta in result["metric_delta"].items():
        print(f"metric {key}: {delta}")


# -------------------------------------------------------------------- commands


def cmd_init(args) -> int:
    hatchery = _root(args)
    config, seed = _load_config(args.config)
    if args.seed is not None:
        seed = args.seed
    hatchery.ensure()
    if hatchery.weights_file.exists() and not args.force:
        net = ThinLM.load(hatchery.weights_file)
        print(f"already hatched: {hatchery.weights_file} ({net.num_params:,} params)")
        return 0
    net = ThinLM(config, seed=seed)
    net.save(hatchery.weights_file)
    print(f"hatched {net.num_params:,} params -> {hatchery.weights_file}")
    print(f"config: {json.dumps(net.config.to_dict())}")
    return 0


def cmd_sample(args) -> int:
    hatchery = _root(args)
    net, created = _open_net(args, hatchery)
    if created:
        print(f"(hatched a fresh net at {hatchery.weights_file})", file=sys.stderr)
    prompt_ids = encode(args.prompt)
    ids = net.sample(
        prompt_ids,
        args.max_new,
        temperature=args.temperature,
        top_k=args.top_k or None,
        rng=_rng(args.seed),
    )
    text = decode(ids[len(prompt_ids) :]) if args.completion_only else decode(ids)
    sys.stdout.write(text)
    if not text.endswith("\n"):
        sys.stdout.write("\n")
    return 0


def cmd_run(args) -> int:
    hatchery = _root(args)
    net, created = _open_net(args, hatchery)
    if created:
        print(f"(hatched a fresh net at {hatchery.weights_file})", file=sys.stderr)
    prompts = _resolve_prompts(args, hatchery)
    rewards = [load_reward(spec) for spec in (args.reward or ["length_band"])]
    opt = Adam(net.params, lr=args.lr)
    rng = _rng(args.seed)

    print(f"hatchery: {hatchery.root}")
    print(
        f"net: {net.num_params:,} params | prompts: {len(prompts)} | "
        f"rewards: {', '.join(r.name for r in rewards)}"
    )

    stats = runner.run_steps(
        net,
        opt,
        prompts,
        rewards,
        steps=args.steps,
        rollouts_per_prompt=args.rollouts,
        max_new=args.max_new,
        temperature=args.temperature,
        top_k=args.top_k or None,
        rng=rng,
        baseline=args.baseline,
        max_grad_norm=args.max_grad_norm,
    )
    for item in stats:
        print(
            f"step {item.step:02d} | reward {item.reward_mean:+.3f} "
            f"(min {item.reward_min:+.3f}, max {item.reward_max:+.3f}) | "
            f"baseline {item.baseline:+.3f} | grad {item.grad_norm:.3f} | "
            f"len {item.completion_mean:.0f}"
        )

    if stats and not args.quiet:
        for rollout in stats[-1].rollouts[: max(0, args.show)]:
            print("\n---")
            print(f"prompt:     {rollout.prompt!r}")
            print(f"completion: {rollout.completion!r}")
            print(f"reward:     {rollout.reward:+.3f}  {rollout.scores}")

    if not args.no_save:
        net.save(hatchery.weights_file)
        print(f"\nweights -> {hatchery.weights_file}")

    if stats and not args.no_log:
        last = stats[-1]
        best = max(last.rollouts, key=lambda r: r.reward)
        append_dream(
            hatchery.dream_log,
            DreamEntry(
                kind="play (RL)",
                fields={
                    "steps": str(args.steps),
                    "prompts": str(len(prompts)),
                    "rollouts": str(args.rollouts),
                    "rewards": ", ".join(r.name for r in rewards),
                    "reward": (
                        f"{last.reward_mean:+.3f} "
                        f"(min {last.reward_min:+.3f}, max {last.reward_max:+.3f})"
                    ),
                    "lr": str(args.lr),
                    "baseline": args.baseline,
                },
                body=(
                    "### best of the last batch\n\n"
                    f"- **prompt:** `{best.prompt}`\n"
                    f"- **completion:** {best.completion!r}\n"
                    f"- **reward:** {best.reward:+.3f} {best.scores}"
                ),
            ),
        )
    return 0


def cmd_sleep_book(args) -> int:
    hatchery = _root(args)
    paths = [Path(p) for p in args.paths]
    if not paths:
        paths = [
            p
            for p in sorted(hatchery.books.glob("*.md"))
            if p.name.lower() != "readme.md" and not p.name.startswith("_")
        ]
    if not paths:
        raise SystemExit("no books to sleep on")
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit("book not found: " + ", ".join(missing))

    chunker = load_callable(args.chunker) if args.chunker else sleep.chunk_markdown
    keep = None
    if args.filter:
        keep = load_callable(args.filter)
    elif args.min_chars:
        keep = lambda chunk: len(chunk.strip()) >= args.min_chars  # noqa: E731

    if args.dry_run:
        for path in paths:
            chunks = list(chunker(path.read_text(encoding="utf-8"), args.chunk_tokens))
            kept = [c for c in chunks if (keep or sleep.keep_nonempty)(c)]
            print(f"{path}: {len(chunks)} chunks, {len(kept)} kept")
            for index, chunk in enumerate(kept[: max(0, args.show)], 1):
                first = chunk.splitlines()[0][:72]
                print(f"  [{index}] {len(chunk.encode()):>4} bytes | {first!r}")
        return 0

    net, created = _open_net(args, hatchery)
    if created:
        print(f"(hatched a fresh net at {hatchery.weights_file})", file=sys.stderr)
    opt = Adam(net.params, lr=args.lr)

    stats = sleep.book_sleep(
        net,
        opt,
        paths,
        chunker=chunker,
        keep=keep or sleep.keep_nonempty,
        max_tokens=args.chunk_tokens,
        repeat=args.repeat,
        max_chunks=args.max_chunks,
        log_path=None if args.no_log else hatchery.dream_log,
    )

    for book in stats.books:
        loss = (
            f"{book.losses[0]:.3f} -> {book.losses[-1]:.3f}"
            if book.losses
            else "n/a"
        )
        print(
            f"  {book.path.name:<28} chunks {book.chunks:>3}  fed {book.fed:>3}  "
            f"filtered {book.filtered:>3}  tokens {book.tokens:>6}  loss {loss}"
        )
    if stats.losses:
        print(
            f"  total: {stats.fed} chunks, {stats.tokens:,} tokens, "
            f"loss {stats.losses[0]:.3f} -> {stats.losses[-1]:.3f}"
        )
    else:
        print("  nothing fed; check your filter")

    if not args.no_save:
        net.save(hatchery.weights_file)
        print(f"  weights -> {hatchery.weights_file}")
    return 0


def cmd_bedtime(args) -> int:
    hatchery = _root(args)
    subcommand = getattr(args, "bedtime_cmd", None)

    if subcommand is None:
        manifest = bedtime.snapshot(
            hatchery.root,
            name=args.name,
            note=args.note or "",
            metrics=_parse_metrics(args.metric),
            copy_weights=not args.no_copy,
        )
        print(f"bedtime: {manifest['snapshot']}")
        print(f"  manifest: {hatchery.sleep / manifest['snapshot'] / 'manifest.json'}")
        print(
            f"  weights:  {manifest['weights']} "
            f"(sha {manifest['weights_sha256'][:12]})"
        )
        if manifest.get("git"):
            dirty = " (dirty)" if manifest["git"]["dirty"] else ""
            print(f"  git:      {manifest['git']['commit']}{dirty}")
        return 0

    if subcommand == "list":
        snapshots = bedtime.list_snapshots(hatchery.root)
        if not snapshots:
            print("no bedtimes yet")
            return 0
        for manifest in snapshots:
            note = manifest.get("note") or ""
            print(
                f"{manifest['snapshot']:<24} {manifest.get('created_at', ''):<26} "
                f"{note}  [{manifest.get('weights_sha256', '')[:8]}]"
            )
        pointer = bedtime.current(hatchery.root)
        if pointer:
            print(f"current: {pointer['snapshot']} -> {pointer['weights']}")
        return 0

    if subcommand == "fork":
        manifest = bedtime.fork(
            hatchery.root,
            args.snapshot,
            name=args.fork_name,
            note=args.fork_note or args.note or "",
        )
        print(f"forked: {manifest['snapshot']} (parent {manifest['parent']})")
        print(f"  weights: {hatchery.sleep / manifest['snapshot'] / manifest['weights']}")
        return 0

    if subcommand == "revert":
        result = bedtime.revert(
            hatchery.root,
            args.snapshot,
            guard=not args.no_guard,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            print("would revert:")
            for key, value in result.items():
                print(f"  {key}: {value}")
            return 0
        print(f"reverted to: {result['source']}")
        if result.get("guard_snapshot"):
            print(f"  guarded the old kid as: {result['guard_snapshot']}")
        print(f"  live weights: {result['live']}")
        return 0

    if subcommand == "compare":
        _print_compare(bedtime.compare(hatchery.root, args.a, args.b))
        return 0

    raise SystemExit(f"unknown bedtime command {subcommand!r}")


def cmd_dream(args) -> int:
    hatchery = _root(args)
    if args.path:
        print(hatchery.dream_log)
        return 0
    if not hatchery.dream_log.exists():
        print("no dreams yet")
        return 0
    entries = read_dreams(hatchery.dream_log, tail=args.tail)
    print("\n\n".join(entries))
    return 0


def cmd_status(args) -> int:
    hatchery = _root(args)
    print(f"root:      {hatchery.root}")
    if hatchery.weights_file.exists():
        net = ThinLM.load(hatchery.weights_file)
        print(
            f"weights:   {hatchery.weights_file} "
            f"({net.num_params:,} params, context {net.config.context})"
        )
    else:
        print(f"weights:   {hatchery.weights_file} (not hatched)")
    pointer = bedtime.current(hatchery.root)
    if pointer:
        print(f"current:   sleep/{pointer['snapshot']} -> {pointer['weights']}")
    snapshots = bedtime.list_snapshots(hatchery.root)
    if snapshots:
        print(f"bedtimes:  {len(snapshots)} (last: {snapshots[-1]['snapshot']})")
    else:
        print("bedtimes:  none")
    if hatchery.dream_log.exists():
        print(
            f"dreams:    {hatchery.dream_log} "
            f"({len(read_dreams(hatchery.dream_log))} entries)"
        )
    else:
        print(f"dreams:    {hatchery.dream_log} (empty)")
    return 0


# ---------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slm",
        description="Raise your own small language model, one night at a time.",
    )
    parser.add_argument(
        "--home",
        help=(
            "hatchery root (default: nearest ancestor with a hatchery/ dir, "
            "or $SLM_HATCHERY_HOME)"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="hatch a fresh net")
    p.add_argument("--config", help="JSON config: context, d_model, hidden, seed")
    p.add_argument("--seed", type=int)
    p.add_argument("--force", action="store_true", help="overwrite existing weights")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("sample", help="sample tokens from the kid")
    p.add_argument("--prompt", default="")
    p.add_argument("--max-new", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=0, help="0 turns top-k off")
    p.add_argument("--seed", type=int)
    p.add_argument("--completion-only", action="store_true")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("run", help="take plain policy-gradient steps")
    p.add_argument("--prompt", action="append", help="repeatable")
    p.add_argument("--prompts-file", action="append", help="one prompt per line")
    p.add_argument("--curriculum", action="append", help="read prompts from a curriculum")
    p.add_argument("--reward", action="append", help="built-in name or module:fn")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--rollouts", type=int, default=2, help="samples per prompt")
    p.add_argument("--max-new", type=int, default=48)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument(
        "--baseline", choices=["mean", "group", "none"], default="mean"
    )
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int)
    p.add_argument("--show", type=int, default=3, help="samples to print")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--no-log", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("sleep", help="sleep on Markdown (offline training)")
    sleep_sub = p.add_subparsers(dest="sleep_cmd", required=True)
    b = sleep_sub.add_parser("book", help="feed Markdown books into the loop")
    b.add_argument("paths", nargs="*", help="default: hatchery/books/*.md")
    b.add_argument("--chunk-tokens", type=int, default=128)
    b.add_argument("--min-chars", type=int, default=0)
    b.add_argument("--repeat", type=int, default=1)
    b.add_argument("--max-chunks", type=int, help="cap chunks per book per repeat")
    b.add_argument("--lr", type=float, default=1e-3)
    b.add_argument("--chunker", help="hook: module:fn or file.py:fn")
    b.add_argument("--filter", help="hook: module:fn or file.py:fn")
    b.add_argument("--dry-run", action="store_true")
    b.add_argument("--show", type=int, default=3)
    b.add_argument("--seed", type=int)
    b.add_argument("--no-save", action="store_true")
    b.add_argument("--no-log", action="store_true")
    b.set_defaults(func=cmd_sleep_book)

    p = sub.add_parser("bedtime", help="snapshot, fork, revert, or compare")
    p.add_argument("--note", default="")
    p.add_argument("--name")
    p.add_argument("--metric", action="append", help="key=value, repeatable")
    p.add_argument("--no-copy", action="store_true", help="manifest points at live weights")
    bed_sub = p.add_subparsers(dest="bedtime_cmd")
    bed_sub.add_parser("list", help="list snapshots")
    fp = bed_sub.add_parser("fork", help="copy a snapshot into a new branch")
    fp.add_argument("snapshot")
    fp.add_argument("--name", dest="fork_name")
    fp.add_argument("--note", dest="fork_note")
    rp = bed_sub.add_parser("revert", help="restore live weights from a snapshot")
    rp.add_argument("snapshot")
    rp.add_argument("--dry-run", action="store_true")
    rp.add_argument("--no-guard", action="store_true", help="do not snapshot first")
    cp = bed_sub.add_parser("compare", help="diff two snapshots")
    cp.add_argument("a")
    cp.add_argument("b")
    p.set_defaults(func=cmd_bedtime)

    p = sub.add_parser("dream", help="read the dream log")
    p.add_argument("--tail", type=int, default=3)
    p.add_argument("--path", action="store_true")
    p.set_defaults(func=cmd_dream)

    p = sub.add_parser("status", help="where is everything")
    p.set_defaults(func=cmd_status)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)
