"""The C++ host core (`forge._core`, built from core/ and core_py/), with a clear error if it is missing.

Build it in the dev container with `python -m forge.dev build` (or `uv pip install --no-build-isolation -e .`).
The Python reference engine never needs it; C++ backends are chosen by flag.
"""

from __future__ import annotations


def load():
    try:
        from forge import _core
    except ImportError as e:
        raise ImportError(
            "forge._core is not built. In the dev container run `python -m forge.dev build --host-only` "
            "(or `uv pip install --no-build-isolation -e .`)."
        ) from e
    return _core


def available() -> bool:
    try:
        load()
    except ImportError:
        return False
    return True
