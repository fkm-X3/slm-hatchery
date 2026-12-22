"""Bedtime: snapshots, forks, reverts, and comparisons.

Every bedtime is a directory ``hatchery/sleep/YYYY-MM-DD`` with a manifest and
(usually) a copy of the weights. The manifest is the pointer: it records where
the weights were, their hash, the config, the git state, and whatever metrics
you want to remember. Snapshots are never mutated. Forking makes a new one.
Reverting restores the live weights, guarding the current state first.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import numpy as np

from .dreamlog import DreamEntry, append_dream
from .net import ThinLM
from .paths import Hatchery

FORMAT = 1


def _now() -> datetime:
    return datetime.now().astimezone()


def _iso(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _git_info(root: Path) -> dict | None:
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return None


def _unique_name(sleep_dir: Path, base: str) -> str:
    if Path(base).name != base:
        raise ValueError("snapshot names cannot contain path separators")
    name = base
    suffix = 2
    while (sleep_dir / name).exists():
        name = f"{base}-{suffix}"
        suffix += 1
    return name


def _manifest(snapshot_dir: Path) -> dict:
    path = snapshot_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"no manifest in {snapshot_dir}")
    return _read_json(path)


def _weights_of(snapshot_dir: Path, manifest: dict) -> Path:
    return (snapshot_dir / manifest["weights"]).resolve()


def resolve_snapshot(root: str | Path, ref: str) -> Path:
    """Accept ``2026-12-22``, ``sleep/2026-12-22``, or a directory path."""
    hatchery = Hatchery(Path(root))
    raw = Path(ref)
    candidates = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(hatchery.sleep / raw)
        if raw.parts and raw.parts[0] == "sleep":
            candidates.append(hatchery.hatchery / raw)
        candidates.append(hatchery.root / raw)
    for candidate in candidates:
        if (candidate / "manifest.json").is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"no snapshot {ref!r} under {hatchery.sleep}")


def _append_index(index_path: Path, line: str) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    if not index_path.exists():
        index_path.write_text(
            "# Bedtime index\n\n"
            "One line per snapshot, newest at the bottom. "
            "Details live in each manifest.\n\n",
            encoding="utf-8",
        )
    with index_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line.replace("\n", " ") + "\n")


def _point_current(
    sleep_dir: Path, snapshot_name: str, weights_path: Path
) -> None:
    try:
        weights_rel = Path(os.path.relpath(weights_path, sleep_dir)).as_posix()
    except ValueError:
        weights_rel = weights_path.as_posix()
    _write_json(
        sleep_dir / "current.json",
        {
            "snapshot": snapshot_name,
            "manifest": (Path(snapshot_name) / "manifest.json").as_posix(),
            "weights": weights_rel,
            "updated_at": _iso(_now()),
        },
    )


def current(root: str | Path) -> dict | None:
    path = Hatchery(Path(root)).current_snapshot
    if not path.is_file():
        return None
    return _read_json(path)


def snapshot(
    root: str | Path,
    *,
    name: str | None = None,
    note: str = "",
    metrics: dict | None = None,
    copy_weights: bool = True,
    parent: str | None = None,
) -> dict:
    hatchery = Hatchery(Path(root)).ensure()
    if not hatchery.weights_file.is_file():
        raise FileNotFoundError(
            f"no weights at {hatchery.weights_file}; run `slm init` first"
        )

    net = ThinLM.load(hatchery.weights_file)
    snapshot_name = _unique_name(
        hatchery.sleep, name or _now().date().isoformat()
    )
    snapshot_dir = hatchery.sleep / snapshot_name
    snapshot_dir.mkdir(parents=True, exist_ok=False)

    if copy_weights:
        weights_path = snapshot_dir / "weights.npz"
        shutil.copy2(hatchery.weights_file, weights_path)
        pointer = "weights.npz"
    else:
        weights_path = hatchery.weights_file.resolve()
        try:
            pointer = Path(os.path.relpath(weights_path, snapshot_dir)).as_posix()
        except ValueError:
            pointer = weights_path.as_posix()

    manifest = {
        "format": FORMAT,
        "snapshot": snapshot_name,
        "created_at": _iso(_now()),
        "parent": parent,
        "note": note,
        "weights": pointer,
        "weights_sha256": _sha256(weights_path),
        "params": net.num_params,
        "config": net.config.to_dict(),
        "metrics": {str(k): v for k, v in (metrics or {}).items()},
        "git": _git_info(hatchery.root),
    }
    _write_json(snapshot_dir / "manifest.json", manifest)

    description = note or "(no note)"
    parent_text = f" - parent `{parent}`" if parent else ""
    _append_index(
        hatchery.sleep_index,
        f"- **{snapshot_name}** - {description}{parent_text} - `{pointer}`",
    )
    _point_current(hatchery.sleep, snapshot_name, weights_path)
    return manifest


def fork(
    root: str | Path,
    source: str,
    *,
    name: str | None = None,
    note: str = "",
) -> dict:
    hatchery = Hatchery(Path(root)).ensure()
    source_dir = resolve_snapshot(hatchery.root, source)
    source_manifest = _manifest(source_dir)
    source_weights = _weights_of(source_dir, source_manifest)
    if not source_weights.is_file():
        raise FileNotFoundError(f"snapshot weights are missing: {source_weights}")

    fork_name = _unique_name(hatchery.sleep, name or _now().date().isoformat())
    fork_dir = hatchery.sleep / fork_name
    fork_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source_weights, fork_dir / "weights.npz")

    manifest = dict(source_manifest)
    manifest.update(
        {
            "snapshot": fork_name,
            "created_at": _iso(_now()),
            "parent": source_manifest["snapshot"],
            "note": note or f"fork of {source_manifest['snapshot']}",
            "weights": "weights.npz",
            "weights_sha256": _sha256(fork_dir / "weights.npz"),
            "metrics": {},
        }
    )
    _write_json(fork_dir / "manifest.json", manifest)
    _append_index(
        hatchery.sleep_index,
        f"- **{fork_name}** - {manifest['note']} - parent "
        f"`{source_manifest['snapshot']}` - `weights.npz`",
    )
    return manifest


def revert(
    root: str | Path,
    source: str,
    *,
    guard: bool = True,
    dry_run: bool = False,
) -> dict:
    hatchery = Hatchery(Path(root))
    source_dir = resolve_snapshot(hatchery.root, source)
    source_manifest = _manifest(source_dir)
    source_weights = _weights_of(source_dir, source_manifest)
    if not source_weights.is_file():
        raise FileNotFoundError(f"snapshot weights are missing: {source_weights}")

    plan = {
        "source": source_manifest["snapshot"],
        "weights": str(source_weights),
        "live": str(hatchery.weights_file),
        "guard": bool(guard and hatchery.weights_file.exists()),
        "dry_run": dry_run,
    }
    if dry_run:
        return plan

    guard_manifest = None
    if plan["guard"]:
        guard_manifest = snapshot(
            hatchery.root,
            name=f"{_now().date().isoformat()}-pre-revert",
            note=f"auto-guard before revert to {source_manifest['snapshot']}",
        )

    hatchery.weights.parent.mkdir(parents=True, exist_ok=True)
    if source_weights != hatchery.weights_file.resolve():
        shutil.copy2(source_weights, hatchery.weights_file)
    _point_current(hatchery.sleep, source_manifest["snapshot"], source_weights)

    append_dream(
        hatchery.dream_log,
        DreamEntry(
            kind="bedtime revert",
            fields={
                "reverted to": f"`{source_manifest['snapshot']}`",
                "guard": f"`{guard_manifest['snapshot']}`" if guard_manifest else "none",
                "weights": f"`{source_weights}`",
            },
        ),
    )
    plan["guard_snapshot"] = guard_manifest["snapshot"] if guard_manifest else None
    return plan


def compare(root: str | Path, a: str, b: str) -> dict:
    hatchery = Hatchery(Path(root))
    a_dir = resolve_snapshot(hatchery.root, a)
    b_dir = resolve_snapshot(hatchery.root, b)
    ma = _manifest(a_dir)
    mb = _manifest(b_dir)

    def brief(m: dict) -> dict:
        return {
            "snapshot": m.get("snapshot"),
            "created_at": m.get("created_at"),
            "note": m.get("note"),
            "parent": m.get("parent"),
            "params": m.get("params"),
            "sha": m.get("weights_sha256"),
        }

    result: dict = {
        "a": brief(ma),
        "b": brief(mb),
        "same_config": ma.get("config") == mb.get("config"),
        "same_weights": ma.get("weights_sha256") == mb.get("weights_sha256"),
        "metric_delta": {},
        "param_l2": None,
        "param_max_abs": None,
        "top_moves": [],
    }

    metric_keys = sorted(set(ma.get("metrics", {})) | set(mb.get("metrics", {})))
    for key in metric_keys:
        va = ma.get("metrics", {}).get(key)
        vb = mb.get("metrics", {}).get(key)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            result["metric_delta"][key] = vb - va
        elif vb is None:
            result["metric_delta"][key] = f"only A: {va!r}"
        elif va is None:
            result["metric_delta"][key] = f"only B: {vb!r}"
        elif va != vb:
            result["metric_delta"][key] = f"{va!r} -> {vb!r}"

    wa = _weights_of(a_dir, ma)
    wb = _weights_of(b_dir, mb)
    if wa.is_file() and wb.is_file():
        na = ThinLM.load(wa)
        nb = ThinLM.load(wb)
        per_param: dict[str, float] = {}
        max_abs = 0.0
        for name in sorted(set(na.params) & set(nb.params)):
            if na.params[name].shape != nb.params[name].shape:
                continue
            delta = na.params[name] - nb.params[name]
            per_param[name] = float(np.linalg.norm(delta))
            if delta.size:
                max_abs = max(max_abs, float(np.abs(delta).max()))
        result["param_l2"] = float(
            np.sqrt(sum(value * value for value in per_param.values()))
        )
        result["param_max_abs"] = max_abs
        result["top_moves"] = sorted(
            per_param.items(), key=lambda item: item[1], reverse=True
        )[:5]

    return result


def list_snapshots(root: str | Path) -> list[dict]:
    hatchery = Hatchery(Path(root))
    if not hatchery.sleep.is_dir():
        return []
    manifests = []
    for entry in sorted(hatchery.sleep.iterdir()):
        if entry.is_dir() and (entry / "manifest.json").is_file():
            try:
                manifests.append(_manifest(entry))
            except (OSError, json.JSONDecodeError):
                continue
    manifests.sort(key=lambda m: (m.get("created_at", ""), m.get("snapshot", "")))
    return manifests
