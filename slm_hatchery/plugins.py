"""Loading user hooks.

The hatchery is meant to be extended without editing the package. A hook is
just a callable named as ``module:attribute`` or ``path/to/file.py:attribute``.
That is the whole plugin system. There is no registry to learn.
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable
from pathlib import Path

_loaded = 0


def load_callable(spec: str, default_attr: str | None = None) -> Callable:
    """Load ``module:attr`` or ``file.py:attr``.

    If ``spec`` has no colon, ``default_attr`` names the attribute.
    """
    if ":" in spec:
        target, attr = spec.rsplit(":", 1)
    else:
        if default_attr is None:
            raise ValueError(
                f"hook {spec!r} needs an attribute, e.g. {spec}:reward"
            )
        target, attr = spec, default_attr

    if not target or not attr:
        raise ValueError(f"malformed hook {spec!r}")

    if target.endswith(".py") or "/" in target or "\\" in target:
        path = Path(target).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"hook file not found: {path}")
        global _loaded
        _loaded += 1
        module_name = f"_slm_hook_{path.stem}_{_loaded}"
        module_spec = importlib.util.spec_from_file_location(module_name, path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"cannot import hook file: {path}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)

    try:
        hook = getattr(module, attr)
    except AttributeError as exc:
        raise AttributeError(f"{target!r} has no attribute {attr!r}") from exc
    if not callable(hook):
        raise TypeError(f"hook {spec!r} is not callable")
    return hook
