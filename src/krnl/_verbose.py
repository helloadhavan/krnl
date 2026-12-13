"""Central verbosity state for :mod:`krnl`.

The public switch is ``krnl.verbose``.  Assigning to that attribute flips
the value reported by :func:`is_verbose`, and library code should route
optional diagnostics through :func:`vprint` so normal execution stays
quiet.
"""

from __future__ import annotations

from typing import Any

_verbose = False


def set_verbose(enabled: Any) -> bool:
    """Set verbose mode and return the new state.

    Parameters
    ----------
    enabled : Any
        Value to store.  It is coerced with ``bool()`` so that
        ``krnl.verbose = 0`` disables verbose mode.
    """
    global _verbose
    _verbose = bool(enabled)
    return _verbose


def is_verbose() -> bool:
    """Return ``True`` when verbose mode is enabled."""
    return _verbose


def vprint(*args: Any, **kwargs: Any) -> None:
    """Call :func:`print` only when verbose mode is enabled."""
    if _verbose:
        print(*args, **kwargs)
